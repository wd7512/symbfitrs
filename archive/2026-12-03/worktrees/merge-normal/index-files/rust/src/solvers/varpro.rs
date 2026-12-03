//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::{DMatrix, DVector};

use super::Lsq;
use crate::linalg::{factor, Factor};
use crate::problem::Problem;
use crate::tracker::{Res, Tracker};

struct Proj {
    alpha: DVector<f64>,
    /// Φ's factorisation, kept so that the projection basis is formed only if a Jacobian is
    /// taken here (most trial points are rejected or end the fit).
    fac: Factor,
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
            prob,
            tr,
        }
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
        for i in 0..prob.m {
            self.target[i] = prob.y_eff[i] - self.c[i];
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
        self.trial = Some(Proj { alpha, fac });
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
        let cur = self.current.as_mut().expect("jacobian before an accepted residual");
        let prob = &mut *self.prob;
        // nonlin and lin indices partition theta, so every entry is overwritten
        let theta = &mut self.theta;
        for (&i, &b) in prob.nonlin.iter().zip(beta.iter()) {
            theta[i] = b;
        }
        for (&i, &a) in prob.lin.iter().zip(cur.alpha.iter()) {
            theta[i] = a;
        }
        prob.jacobian_nonlinear(theta, &mut self.dnl);
        cur.fac.project(&self.dnl, j);
        Ok(j.iter().all(|v| v.is_finite()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::factor;

    fn check_projection(m: usize, k: usize, deficient: bool) {
        let mut phi = DMatrix::zeros(m, k);
        for i in 0..m {
            for j in 0..k {
                // well-separated frequencies: the tall, full-rank case takes the normal path
                let x = (i as f64 + 0.5) / m as f64;
                phi[(i, j)] = ((j + 1) as f64 * std::f64::consts::PI * x).sin();
            }
        }
        if deficient {
            for i in 0..m {
                phi[(i, k - 1)] = phi[(i, 0)];
            }
        }
        let target = DVector::from_iterator(m, (0..m).map(|i| (i as f64 * 0.3).sin()));
        let fac = factor(&phi, &target, true).unwrap();
        eprintln!("created m={m} k={k} def={deficient} normal={} rank={}", fac.is_normal(), fac.rank());
        assert_eq!(fac.is_normal(), m > k && k >= 2 && !deficient);
        let dnl = DMatrix::from_fn(m, 3, |i, j| ((i * 7 + j * 11) % 19) as f64 - 9.0);
        let mut j = DMatrix::zeros(m, 3);
        fac.project(&dnl, &mut j);

        // The same projection from an independent thin SVD of Φ, with the factor's own rank
        // truncation.
        let svd = phi.clone().svd(true, false);
        let s = svd.singular_values;
        // keep the same number of directions the factor kept (near-zero singular values can
        // straddle the truncation tolerance on the two different factorisation routes)
        let mut order: Vec<usize> = (0..s.len()).collect();
        order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap());
        order.truncate(fac.rank());
        order.sort_unstable();
        let u = svd.u.unwrap().select_columns(&order);
        let expected = &dnl - &(&u * &u.tr_mul(&dnl));
        {
            let uf = fac.u().unwrap();
            let keepf: Vec<usize> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
            let uf = uf.select_columns(&keepf);
            let p1 = &uf * &uf.transpose();
            let p2 = &u * &u.transpose();
            eprintln!("subspace diff {}", (&p1 - &p2).norm());
            let jf = &dnl - &(&uf * &uf.tr_mul(&dnl));
            eprintln!("fac.u diff {}", (&jf - &j).norm());
        }
        let err = (&j - &expected).norm();
        eprintln!("m={m} k={k} def={deficient} rank={} keep={} err={err:.3e}", fac.rank(), order.len());
        assert!(err < 1e-10, "m={m}, k={k}, deficient={deficient}");
    }

    #[test]
    fn projected_jacobian_matches_explicit_basis() {
        check_projection(24, 4, false);
        check_projection(24, 8, false);
        check_projection(24, 8, true);
        check_projection(4, 8, false);
    }
}
