//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::geometry::Reflection;
use nalgebra::{DMatrix, DVector, Unit};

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

/// Below this basis size, forming Q and using GEMM is faster than applying each reflector.
const DIRECT_Q_THRESHOLD: usize = 8;

/// J = (I − U Uᵀ) D, reusing the separable basis buffer for the m × r matrix U. `j` already
/// holds D on entry (the caller writes the nonlinear Jacobian columns straight into it), so the
/// projection is applied in place and no m × (p − k) copy is needed.
fn project_jacobian(
    fac: &Factor,
    j: &mut DMatrix<f64>,
    scratch: &mut DMatrix<f64>,
    utd: &mut DMatrix<f64>,
    keep: &mut Vec<usize>,
) {
    let rank = fac.rank();
    let mut u = scratch.columns_mut(0, rank);
    match fac.basis.as_ref().expect("u requested") {
        Basis::Tall(qr, ur) => {
            let selected;
            let ur = if rank == ur.ncols() {
                ur
            } else {
                keep.clear();
                keep.extend((0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol));
                selected = ur.select_columns(keep.iter());
                &selected
            };
            if ur.nrows() >= DIRECT_Q_THRESHOLD {
                // For larger bases, apply Q's Householder reflectors directly to U_r. This
                // avoids an m × k temporary Q and the GEMM that would form Q U_r.
                u.fill(0.0);
                u.rows_mut(0, ur.nrows()).copy_from(ur);
                let packed = qr.qr_internal();
                for i in (0..ur.nrows()).rev() {
                    let axis = packed.view_range(i.., i);
                    let reflection = Reflection::new(Unit::new_unchecked(axis), 0.0);
                    reflection.reflect(&mut u.rows_range_mut(i..));
                }
            } else {
                let q = qr.q();
                u.gemm(1.0, &q, ur, 0.0);
            }
        }
        Basis::Wide(basis) => {
            if rank == basis.ncols() {
                u.copy_from(basis);
            } else {
                keep.clear();
                keep.extend((0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol));
                u.copy_from(&basis.select_columns(keep.iter()));
            }
        }
    }
    if utd.shape() != (rank, j.ncols()) {
        *utd = DMatrix::zeros(rank, j.ncols());
    }
    u.tr_mul_to(j, utd);
    j.gemm(-1.0, &u, utd, 1.0);
}

pub struct VarPro<'a> {
    pub prob: &'a mut Problem,
    pub tr: &'a mut Tracker,
    theta: Vec<f64>,
    c: DVector<f64>,
    phi: DMatrix<f64>,
    target: DVector<f64>,
    /// recycled linear coefficients (handed to the next trial, then taken back)
    alpha: DVector<f64>,
    /// recycled Uᵀ D from the projected Jacobian
    utd: DMatrix<f64>,
    /// recycled column selection for a rank-deficient basis
    keep: Vec<usize>,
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
            alpha: DVector::zeros(k),
            utd: DMatrix::zeros(k, p - k),
            keep: Vec::new(),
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
        let mut alpha = std::mem::take(&mut self.alpha);
        if alpha.len() != prob.lin.len() {
            alpha = DVector::zeros(prob.lin.len());
        }
        fac.solve_with_g(&mut alpha);
        // r = Φ α − target
        r.copy_from(&self.target);
        r.gemv(1.0, &self.phi, &alpha, -1.0);
        for (&i, &a) in prob.lin.iter().zip(alpha.iter()) {
            self.theta[i] = a;
        }
        if let Some(old) = self.trial.replace(Proj { alpha, fac }) {
            self.alpha = old.alpha;
        }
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
        prob.jacobian_nonlinear(theta, j);
        project_jacobian(&cur.fac, j, &mut self.phi, &mut self.utd, &mut self.keep);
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
                phi[(i, j)] = ((i * 17 + j * 13) % 23) as f64 - 11.0 + 0.01 * i as f64;
            }
        }
        if deficient {
            for i in 0..m {
                phi[(i, k - 1)] = phi[(i, 0)];
            }
        }
        let target = DVector::from_iterator(m, (0..m).map(|i| (i as f64 * 0.3).sin()));
        let fac = factor(&phi, &target, true).unwrap();
        let dnl = DMatrix::from_fn(m, 3, |i, j| ((i * 7 + j * 11) % 19) as f64 - 9.0);
        let mut j = dnl.clone();
        let mut scratch = DMatrix::zeros(m, k);
        let mut utd = DMatrix::zeros(k, 3);
        let mut keep = Vec::new();
        project_jacobian(&fac, &mut j, &mut scratch, &mut utd, &mut keep);

        let full_u = fac.u().unwrap();
        let keep: Vec<usize> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
        let u = if keep.len() == full_u.ncols() { full_u } else { full_u.select_columns(&keep) };
        let expected = &dnl - &(&u * &u.tr_mul(&dnl));
        assert!((&j - &expected).norm() < 1e-10, "k={k}, deficient={deficient}");
    }

    #[test]
    fn projected_jacobian_matches_explicit_basis() {
        check_projection(24, 4, false);
        check_projection(24, 8, false);
        check_projection(24, 8, true);
        check_projection(4, 8, false);
    }
}
