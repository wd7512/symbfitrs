//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::{DMatrix, DVector};

use super::Lsq;
use crate::linalg::{factor, Basis, Factor};
use crate::problem::Problem;
use crate::tracker::{Res, Tracker};

struct Proj {
    alpha: DVector<f64>,
    /// Φ's factorisation, kept so that U is formed only if a Jacobian is taken here (most trial
    /// points are rejected or end the fit).
    fac: Factor,
}

/// J = (I − U Uᵀ) D, with U (m × rank) written into the first `rank` columns of `scratch`
/// (the separable basis buffer, free once Φ is factorised) instead of a fresh allocation.
fn project_jacobian(fac: &Factor, dnl: &DMatrix<f64>, j: &mut DMatrix<f64>, scratch: &mut DMatrix<f64>) {
    let rank = fac.rank();
    let mut u = scratch.columns_mut(0, rank);
    // keep only the numerically independent directions of range(Φ), selected on the small
    // factor before U is formed
    let keep = || -> Vec<usize> { (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect() };
    match fac.basis.as_ref().expect("u requested") {
        Basis::Tall(qr, ur) => {
            // U = Q U_r. Forming Q and multiplying beat applying the Householder reflectors to
            // U_r column by column by 1.4–2× for k ≤ 32 (and was within ~20% beyond), and
            // `QR::q()` applies the per-reflector signs of nalgebra's packed QR for us.
            let selected;
            let ur = if rank == ur.ncols() {
                ur
            } else {
                selected = ur.select_columns(&keep());
                &selected
            };
            u.gemm(1.0, &qr.q(), ur, 0.0);
        }
        Basis::Wide(basis) => {
            if rank == basis.ncols() {
                u.copy_from(basis);
            } else {
                u.copy_from(&basis.select_columns(&keep()));
            }
        }
    }
    let utd = u.tr_mul(dnl);
    j.copy_from(dnl);
    j.gemm(-1.0, &u, &utd, 1.0);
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
        project_jacobian(&cur.fac, &self.dnl, j, &mut self.phi);
        Ok(j.iter().all(|v| v.is_finite()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::factor;

    #[derive(Clone, Copy, Debug)]
    enum Defect {
        None,
        /// last column duplicates the first: range(R) stays spanned by leading unit vectors
        DupLast,
        /// a middle column is a combination of others: a near-zero diagonal of R mid-matrix
        DupMiddle,
        /// an all-zero column: a zero Householder axis
        ZeroColumn,
    }

    fn check_projection(m: usize, k: usize, defect: Defect, sign: f64) {
        let mut phi = DMatrix::from_fn(m, k, |i, j| {
            sign * (((i * 17 + j * 13) % 23) as f64 - 11.0 + 0.01 * i as f64 + 0.37 * ((i * j) as f64).sin())
        });
        match defect {
            Defect::None => {}
            Defect::DupLast => {
                let c = phi.column(0).into_owned();
                phi.set_column(k - 1, &c);
            }
            Defect::DupMiddle => {
                let c = phi.column(2) - phi.column(3);
                phi.set_column(1, &c);
            }
            Defect::ZeroColumn => phi.column_mut(2).fill(0.0),
        }
        let target = DVector::from_iterator(m, (0..m).map(|i| (i as f64 * 0.3).sin()));
        let fac = factor(&phi, &target, true).unwrap();
        let dnl = DMatrix::from_fn(m, 3, |i, j| ((i * 7 + j * 11) % 19) as f64 - 9.0);
        let mut j = DMatrix::zeros(m, 3);
        let mut scratch = DMatrix::from_element(m, k, f64::NAN); // stale contents must not leak
        project_jacobian(&fac, &dnl, &mut j, &mut scratch);

        // reference: U from nalgebra's explicit Q, restricted to the numerical range
        let full_u = fac.u().unwrap();
        let keep: Vec<usize> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
        let u = full_u.select_columns(&keep);
        let expected = &dnl - &(&u * &u.tr_mul(&dnl));
        let err = (&j - &expected).norm() / (1.0 + expected.norm());
        assert!(err < 1e-12, "m={m} k={k} {defect:?} sign={sign}: rel err {err:e}");
        // and J must be orthogonal to range(Φ)
        let leak = (phi.tr_mul(&j)).norm() / (1.0 + phi.norm() * j.norm());
        assert!(leak < 1e-12, "m={m} k={k} {defect:?} sign={sign}: Φᵀ J = {leak:e}");
    }

    #[test]
    fn projected_jacobian_matches_explicit_basis() {
        for &(m, k) in &[(24, 4), (24, 7), (24, 8), (40, 12), (64, 20), (4, 8)] {
            for defect in [Defect::None, Defect::DupLast, Defect::DupMiddle, Defect::ZeroColumn] {
                for sign in [1.0, -1.0] {
                    check_projection(m, k, defect, sign);
                }
            }
        }
    }
}
