//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::{DMatrix, DVector};

use super::Lsq;
use crate::linalg::factor;
use crate::problem::Problem;
use crate::tracker::{Res, Tracker};

struct Proj {
    alpha: DVector<f64>,
    u: DMatrix<f64>,
}

/// A single nonzero column needs no QR/SVD. Unusable norms or coefficients go to
/// the general routine, including rank-zero and extreme-scale inputs.
fn scalar_projection(phi: &DMatrix<f64>, target: &DVector<f64>) -> Option<Proj> {
    if phi.ncols() != 1 {
        return None;
    }
    let norm = phi.column(0).norm();
    if !norm.is_normal() {
        return None;
    }
    let mut u = phi.clone();
    u.unscale_mut(norm);
    let a = u.column(0).dot(target) / norm;
    a.is_finite().then(|| Proj { alpha: DVector::from_element(1, a), u })
}

pub struct VarPro<'a> {
    pub prob: &'a mut Problem,
    pub tr: &'a mut Tracker,
    theta: Vec<f64>,
    c: DVector<f64>,
    phi: DMatrix<f64>,
    target: DVector<f64>,
    dnl: DMatrix<f64>,
    trial: Option<Proj>,
    current: Option<Proj>,
    reuse: bool,
    scalar: bool,
    utd: Option<DMatrix<f64>>,
}

impl<'a> VarPro<'a> {
    pub fn new(prob: &'a mut Problem, tr: &'a mut Tracker) -> Self {
        let (m, p, k) = (prob.m, prob.p, prob.lin.len());
        VarPro {
            theta: vec![0.0; p],
            c: DVector::zeros(m),
            phi: DMatrix::zeros(m, k),
            target: DVector::zeros(m),
            dnl: DMatrix::zeros(m, p - k),
            trial: None,
            current: None,
            reuse: false,
            scalar: false,
            utd: None,
            prob,
            tr,
        }
    }

    pub(crate) fn with_reuse(prob: &'a mut Problem, tr: &'a mut Tracker) -> Self {
        Self { reuse: true, ..Self::new(prob, tr) }
    }

    pub(crate) fn with_fast_projection(
        prob: &'a mut Problem, tr: &'a mut Tracker, scalar: bool, scratch: bool,
    ) -> Self {
        let mut vp = Self::with_reuse(prob, tr);
        vp.scalar = scalar;
        if scratch {
            vp.utd = Some(DMatrix::zeros(vp.prob.lin.len(), vp.prob.nonlin.len()));
        }
        vp
    }

    pub fn beta_of(&self, theta: &[f64]) -> DVector<f64> {
        DVector::from_iterator(self.prob.nonlin.len(), self.prob.nonlin.iter().map(|&i| theta[i]))
    }

    /// Solve for α at β; residual into r; returns Σ r² (∞ if Φ or c overflowed).
    fn project(&mut self, beta: &DVector<f64>, r: &mut DVector<f64>) -> f64 {
        let prob = &mut *self.prob;
        for (&i, &b) in prob.nonlin.iter().zip(beta.iter()) {
            self.theta[i] = b;
        }
        for &i in &prob.lin {
            self.theta[i] = 0.0;
        }
        prob.separable(&self.theta, self.c.as_mut_slice(), &mut self.phi);
        if !(self.c.iter().all(|v| v.is_finite()) && self.phi.iter().all(|v| v.is_finite())) {
            self.trial = None;
            r.fill(f64::INFINITY);
            return f64::INFINITY;
        }
        for i in 0..prob.m {
            self.target[i] = prob.y_eff[i] - self.c[i];
        }
        if self.scalar {
            if let Some(proj) = scalar_projection(&self.phi, &self.target) {
                r.copy_from(&self.target);
                r.gemv(1.0, &self.phi, &proj.alpha, -1.0);
                self.theta[prob.lin[0]] = proj.alpha[0];
                self.trial = Some(proj);
                return r.norm_squared();
            }
        }
        let Some(fac) = factor(&self.phi, &self.target, true) else {
            self.trial = None;
            r.fill(f64::INFINITY);
            return f64::INFINITY;
        };
        let mut alpha = DVector::zeros(prob.lin.len());
        fac.solve_with_g(&mut alpha);
        // r = Φ α − target
        r.copy_from(&self.target);
        r.gemv(1.0, &self.phi, &alpha, -1.0);
        for (&i, &a) in prob.lin.iter().zip(alpha.iter()) {
            self.theta[i] = a;
        }
        let rank = fac.rank();
        let basis = fac.u.expect("u requested");
        let u = if self.reuse && rank == fac.s.len() {
            // The factor already owns exactly these columns; keep its buffer.
            debug_assert_eq!(basis.ncols(), rank);
            basis
        } else {
            let u = basis.columns(0, fac.s.len()).into_owned();
            // Keep only the numerically independent directions of range(Φ).
            let keep: Vec<usize> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
            if rank == fac.s.len() { u } else { u.select_columns(&keep) }
        };
        self.trial = Some(Proj { alpha, u });
        r.norm_squared()
    }
}

impl Lsq for VarPro<'_> {
    fn n(&self) -> usize {
        self.prob.nonlin.len()
    }
    fn m(&self) -> usize {
        self.prob.m
    }
    fn tracker(&mut self) -> &mut Tracker {
        self.tr
    }
    fn residual(&mut self, beta: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
        self.tr.check()?;
        let t = std::time::Instant::now();
        let sse = self.project(beta, r);
        self.tr.nfev += 1;
        self.tr.fev_ns += t.elapsed().as_nanos() as u64;
        if self.trial.is_some() {
            let theta = std::mem::take(&mut self.theta);
            self.tr.record(&theta, sse);
            self.theta = theta;
        } else {
            self.tr.n_nonfinite += 1;
        }
        Ok(sse)
    }
    fn accept(&mut self) {
        if self.trial.is_some() {
            self.current = self.trial.take();
        }
    }
    fn jacobian(&mut self, beta: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        self.tr.check()?;
        let t = std::time::Instant::now();
        let cur = self.current.as_ref().expect("jacobian before an accepted residual");
        let prob = &mut *self.prob;
        let mut scratch;
        let theta = if self.reuse {
            // The indices partition theta; refill from the accepted beta and alpha below.
            &mut self.theta
        } else {
            scratch = vec![0.0; prob.p];
            &mut scratch
        };
        for (&i, &b) in prob.nonlin.iter().zip(beta.iter()) {
            theta[i] = b;
        }
        for (&i, &a) in prob.lin.iter().zip(cur.alpha.iter()) {
            theta[i] = a;
        }
        prob.jacobian_nonlinear(theta, &mut self.dnl);
        // J = D − U (Uᵀ D)
        if let Some(buf) = &mut self.utd {
            let mut utd = buf.rows_mut(0, cur.u.ncols());
            cur.u.tr_mul_to(&self.dnl, &mut utd);
            j.copy_from(&self.dnl);
            j.gemm(-1.0, &cur.u, &utd, 1.0);
        } else {
            let utd = cur.u.tr_mul(&self.dnl);
            j.copy_from(&self.dnl);
            j.gemm(-1.0, &cur.u, &utd, 1.0);
        }
        self.tr.njev += 1;
        self.tr.jev_ns += t.elapsed().as_nanos() as u64;
        Ok(j.iter().all(|v| v.is_finite()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_projection_matches_general_fit_and_projector() {
        let phi = DMatrix::from_column_slice(3, 1, &[2.0, -1.0, 3.0]);
        let y = DVector::from_column_slice(&[1.0, 4.0, -1.0]);
        let scalar = scalar_projection(&phi, &y).unwrap();
        let general = factor(&phi, &y, true).unwrap();
        let mut alpha = DVector::zeros(1);
        general.solve_with_g(&mut alpha);
        let u = general.u.unwrap();
        assert!((scalar.alpha - alpha).norm() < 1e-14);
        assert!((&scalar.u * scalar.u.transpose() - &u * u.transpose()).norm() < 1e-14);
    }

    #[test]
    fn scalar_projection_defers_zero_nonfinite_and_multiple_columns() {
        let y = DVector::from_element(2, 1.0);
        for phi in [
            DMatrix::zeros(2, 1),
            DMatrix::from_element(2, 1, f64::MAX),
            DMatrix::from_element(2, 1, f64::NAN),
            DMatrix::from_element(2, 2, 1.0),
        ] {
            assert!(scalar_projection(&phi, &y).is_none());
        }
    }
}
