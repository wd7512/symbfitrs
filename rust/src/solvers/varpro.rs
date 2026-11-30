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

/// The reflector/U_r projection loses accuracy on (near-)deficient bases, which can make LM
/// take more steps on degenerate mixtures. Only use it when the retained basis is well
/// conditioned; otherwise fall back to forming Q explicitly.
const CONDITION_FLOOR: f64 = 1e-8;

/// J = (I − U Uᵀ) D. For a tall basis U = Q U_r, so J = D − Q [U_r (U_rᵀ (Qᵀ D))]: the
/// Householder reflectors of Q are applied to D directly and the projection is done in the
/// small U_r space, avoiding the m × r matrix U (and the GEMMs that form and apply it).
fn project_jacobian(fac: &Factor, dnl: &DMatrix<f64>, j: &mut DMatrix<f64>, scratch: &mut DMatrix<f64>) {
    let rank = fac.rank();
    match fac.basis.as_ref().expect("u requested") {
        Basis::Tall(qr, ur) => {
            let full_rank = rank == ur.ncols();
            let selected;
            let ur = if full_rank {
                ur
            } else {
                let keep: Vec<usize> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
                selected = ur.select_columns(&keep);
                &selected
            };
            let k = ur.nrows();
            let s_min = fac.s.iter().copied().filter(|&s| s > fac.tol).fold(f64::INFINITY, f64::min);
            if k >= DIRECT_Q_THRESHOLD && full_rank && s_min > CONDITION_FLOOR * fac.smax {
                let packed = qr.qr_internal();
                // j ← Qᵀ D (reflectors applied in increasing order)
                j.copy_from(dnl);
                for i in 0..k {
                    let axis = packed.view_range(i.., i);
                    let reflection = Reflection::new(Unit::new_unchecked(axis), 0.0);
                    reflection.reflect(&mut j.rows_range_mut(i..));
                }
                // Small-space projection: W = U_r (U_rᵀ (Qᵀ D)), written into j's first k rows.
                let qtd = j.rows(0, k).into_owned();
                let y = ur.tr_mul(&qtd);
                j.fill(0.0);
                j.rows_mut(0, k).gemm(1.0, ur, &y, 0.0);
                // j ← Q W (reflectors applied in decreasing order); then j ← D − Q W.
                for i in (0..k).rev() {
                    let axis = packed.view_range(i.., i);
                    let reflection = Reflection::new(Unit::new_unchecked(axis), 0.0);
                    reflection.reflect(&mut j.rows_range_mut(i..));
                }
                for (v, &d) in j.as_mut_slice().iter_mut().zip(dnl.as_slice()) {
                    *v = d - *v;
                }
            } else {
                let mut u = scratch.columns_mut(0, rank);
                let q = qr.q();
                u.gemm(1.0, &q, ur, 0.0);
                let utd = u.tr_mul(dnl);
                j.copy_from(dnl);
                j.gemm(-1.0, &u, &utd, 1.0);
            }
        }
        Basis::Wide(basis) => {
            let mut u = scratch.columns_mut(0, rank);
            if rank == basis.ncols() {
                u.copy_from(basis);
            } else {
                let keep: Vec<usize> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
                u.copy_from(&basis.select_columns(&keep));
            }
            let utd = u.tr_mul(dnl);
            j.copy_from(dnl);
            j.gemm(-1.0, &u, &utd, 1.0);
        }
    }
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
        let mut j = DMatrix::zeros(m, 3);
        let mut scratch = DMatrix::zeros(m, k);
        project_jacobian(&fac, &dnl, &mut j, &mut scratch);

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
