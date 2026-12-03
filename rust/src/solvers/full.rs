//! The model's own residual and Jacobian over all p parameters, optionally with a Gaussian prior.
//!
//! With a prior N(μ, Σ) the residual gains p rows L (θ − μ), where Lᵀ L = Σ⁻¹, so that
//! Σ r² = Σ (w (f − y))² + (θ − μ)ᵀ Σ⁻¹ (θ − μ): least squares finds the MAP estimate (the
//! data rows are expected to be weighted by 1/σ for this to be a posterior).

use nalgebra::{DMatrix, DVector};

use super::Lsq;
use crate::problem::Problem;
use crate::tracker::{Res, Tracker};

/// A Gaussian prior on the parameters as extra residual rows L (θ − μ), Lᵀ L = Σ⁻¹ (p × p).
#[derive(Debug, Clone)]
pub struct Prior {
    pub mu: DVector<f64>,
    pub l: DMatrix<f64>,
}

pub struct FullLsq<'a> {
    pub prob: &'a mut Problem,
    pub tr: &'a mut Tracker,
    pub prior: Option<&'a Prior>,
    buf: DMatrix<f64>, // the data Jacobian (m × p) when a prior adds rows below it
    d: DVector<f64>,   // scratch for x − μ (length p) when a prior is present
    rows: DVector<f64>, // scratch for L (x − μ) (length p) when a prior is present
}

impl<'a> FullLsq<'a> {
    pub fn new(prob: &'a mut Problem, tr: &'a mut Tracker, prior: Option<&'a Prior>) -> Self {
        let (buf, d, rows) = if prior.is_some() {
            (DMatrix::zeros(prob.m, prob.p), DVector::zeros(prob.p), DVector::zeros(prob.p))
        } else {
            (DMatrix::zeros(0, 0), DVector::zeros(0), DVector::zeros(0))
        };
        FullLsq { prob, tr, prior, buf, d, rows }
    }

    /// Prior rows of the residual (into r[m..]); returns their sum of squares.
    ///
    /// Uses reusable scratch for `x − μ` and `L (x − μ)`. The update and the matrix–vector
    /// product go through the very same nalgebra kernels as `x - &pr.mu` and `&pr.l * d`
    /// (`mul_to` calls `gemm`, exactly the `Mul` implementation), so the result is bit-for-bit
    /// identical, including the multiplication and summation order. With no prior this is a
    /// single early return and the scratch buffers stay empty.
    fn prior_rows(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> f64 {
        let Some(pr) = self.prior else { return 0.0 };
        let m = self.prob.m;
        let d = &mut self.d;
        d.copy_from(x);
        *d -= &pr.mu;
        let rows = &mut self.rows;
        pr.l.mul_to(d, rows);
        r.rows_mut(m, rows.len()).copy_from(rows);
        rows.norm_squared()
    }

    fn eval(&mut self, x: &DVector<f64>, r: &mut DVector<f64>, j: Option<&mut DMatrix<f64>>) -> Res<f64> {
        let m = self.prob.m;
        let prob = &mut *self.prob;
        let buf = &mut self.buf;
        let has_prior = self.prior.is_some();
        let data = &mut r.as_mut_slice()[..m];
        let sse = match j {
            None => self.tr.timed(|| prob.residual(x.as_slice(), data))?,
            Some(j) if !has_prior => self.tr.timed(|| prob.residual_jacobian(x.as_slice(), data, j))?,
            Some(j) => {
                let sse = self.tr.timed(|| prob.residual_jacobian(x.as_slice(), data, buf))?;
                j.rows_mut(0, m).copy_from(buf);
                j.rows_mut(m, self.prob.p).copy_from(&self.prior.unwrap().l);
                sse
            }
        };
        let sse = sse + self.prior_rows(x, r);
        self.tr.record(x.as_slice(), sse);
        Ok(sse)
    }
}

impl Lsq for FullLsq<'_> {
    fn n(&self) -> usize {
        self.prob.p
    }
    fn m(&self) -> usize {
        self.prob.m + if self.prior.is_some() { self.prob.p } else { 0 }
    }
    fn tracker(&mut self) -> &mut Tracker {
        self.tr
    }
    fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
        self.eval(x, r, None)
    }
    fn residual_jacobian(&mut self, x: &DVector<f64>, r: &mut DVector<f64>, j: &mut DMatrix<f64>) -> Res<(f64, bool)> {
        let sse = self.eval(x, r, Some(j))?;
        Ok((sse, sse.is_finite() && j.iter().all(|v| v.is_finite())))
    }
    fn jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        self.fill_jacobian(x, j)?;
        Ok(j.iter().all(|v| v.is_finite()))
    }
    fn jacobian_unchecked(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        // The LM scaling pass checks every column norm, which is non-finite exactly when the
        // column contains a non-finite value; the separate m × p scan is redundant.
        self.fill_jacobian(x, j)?;
        Ok(true)
    }
}

impl FullLsq<'_> {
    fn fill_jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<()> {
        let m = self.prob.m;
        let prob = &mut *self.prob;
        self.tr.check()?;
        match self.prior {
            None => prob.jacobian(x.as_slice(), j),
            Some(pr) => {
                prob.jacobian(x.as_slice(), &mut self.buf);
                j.rows_mut(0, m).copy_from(&self.buf);
                j.rows_mut(m, pr.l.nrows()).copy_from(&pr.l);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;
    use crate::tracker::Tracker;

    /// The pre-scratch prior computation, kept verbatim as a bit-for-bit reference.
    fn original_prior_rows(x: &DVector<f64>, r: &mut DVector<f64>, pr: &Prior, m: usize) -> f64 {
        let d = x - &pr.mu;
        let rows = &pr.l * d;
        r.rows_mut(m, rows.len()).copy_from(&rows);
        rows.norm_squared()
    }

    #[test]
    fn prior_rows_scratch_is_bitwise_identical_to_original() {
        // p > 5 so the dynamic matrix–vector product takes nalgebra's matrixmultiply
        // (dgemm) path, where the summation order is most likely to differ.
        let p = 8;
        let c = compile("a*x + b + c*x^2 + d*x^3 + e*x^4 + f*x^5 + g*x^6 + h*x^7", &["x".into()], None).unwrap();
        assert_eq!(c.params.len(), p);
        let xs: Vec<f64> = (0..3).map(|i| i as f64 * 0.25).collect();
        let m = xs.len();
        let ys: Vec<f64> = xs.iter().map(|t| 1.0 + 0.5 * t).collect();

        // Correlated (dense) prior with extreme-but-finite values. `mu` pairs large finite
        // values with tiny offsets (differences down to ~1e-116); `l` spans ~1e-150 .. ~1e-50.
        // Row 0 additionally sums 1e16 + 1 − 1e16, which rounds to a different result
        // depending on the accumulation order — a bit-for-bit sensitivity probe.
        let mu = DVector::from_iterator(p, [
            0.0, 0.0, 0.0, 1e100 + 1e84, -1e100 + 1e84, 1e-100 + 1e-116,
            3.0000000000000004, -7.000000000000001,
        ]);
        let mut l = DMatrix::zeros(p, p);
        for i in 0..p {
            for j in 0..p {
                let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                l[(i, j)] = sign * 10f64.powi((i as i32 * 3 + j as i32 * 7) % 101 - 150) * (1.0 + 1e-16 * j as f64);
            }
        }
        l[(0, 0)] = 1.0;
        l[(0, 1)] = 1.0;
        l[(0, 2)] = 1.0;
        assert!(mu.iter().chain(l.iter()).all(|v| v.is_finite()));
        let prior = Prior { mu, l };

        let inputs = [
            DVector::from_iterator(p, [1e16, 1.0, -1e16, 1e100, -1e100, 1e-100, 3.0, -7.0]),
            DVector::from_iterator(p, [1e16, -1.0, -1e16, -2.5, 1e99, -1e-99, 4.0, -0.125]),
        ];

        let mut prob = Problem::new(&c, &[xs.clone()], ys.clone(), None).unwrap();
        let mut tr = Tracker::new(1000.0, &[], prob.inv_scale);
        let mut prob_ref = Problem::new(&c, &[xs], ys, None).unwrap();
        let mut tr_ref = Tracker::new(1000.0, &[], prob_ref.inv_scale);
        {
            let mut full = FullLsq::new(&mut prob, &mut tr, Some(&prior));
            let mut full_ref = FullLsq::new(&mut prob_ref, &mut tr_ref, None);
            for (k, x) in inputs.iter().enumerate() {
                // Scratch path: repeated calls, so any stale scratch would be visible.
                let mut r = DVector::zeros(m + p);
                let sse = full.residual(x, &mut r).unwrap();

                // Original path: data rows from the unchanged no-prior residual, then the
                // verbatim pre-scratch prior computation.
                let mut r_ref = DVector::zeros(m + p);
                let data = full_ref.residual(x, &mut r_ref).unwrap();
                let expected_sse = data + original_prior_rows(x, &mut r_ref, &prior, m);

                assert_eq!(r.len(), r_ref.len());
                for i in 0..r.len() {
                    assert_eq!(r[i].to_bits(), r_ref[i].to_bits(), "residual[{k}][{i}] differs");
                }
                assert_eq!(sse.to_bits(), expected_sse.to_bits(), "sse[{k}] differs");
            }
        }
    }
}
