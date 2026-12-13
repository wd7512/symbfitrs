//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::linalg::Cholesky;
use nalgebra::{DMatrix, DVector, Dyn};

use super::Lsq;
use crate::linalg::{factor_with, normal_fit, Factor, NormalScratch};
use crate::problem::Problem;
use crate::tracker::{Res, Tracker};

struct Proj {
    alpha: DVector<f64>,
    projection: Projection,
}

pub struct VarPro<'a> {
    pub prob: &'a mut Problem,
    pub tr: &'a mut Tracker,
    theta: Vec<f64>,
    phi: DMatrix<f64>,
    dnl: DMatrix<f64>,
    normal: NormalScratch,
    xtd: DMatrix<f64>,
    trial: Option<Proj>,
    current: Option<Proj>,
}

impl<'a> VarPro<'a> {
    pub fn new(prob: &'a mut Problem, tr: &'a mut Tracker) -> Self {
        let (m, p, k) = (prob.m, prob.p, prob.lin.len());
        VarPro {
            theta: vec![0.0; p],
            phi: DMatrix::zeros(m, k),
            dnl: DMatrix::zeros(m, p - k),
            normal: NormalScratch::default(),
            xtd: DMatrix::zeros(0, 0),
            trial: None,
            current: None,
            prob,
            tr,
        }
    }

    pub fn beta_of(&self, theta: &[f64]) -> DVector<f64> {
        DVector::from_iterator(
            self.prob.nonlin.len(),
            self.prob.nonlin.iter().map(|&i| theta[i]),
        )
    }

    /// The accepted projection had no numerical basis, so the reduced problem carries no
    /// linear information; the caller retries with full LM.
    pub(crate) fn zero_rank(&self) -> bool {
        self.current
            .as_ref()
            .is_some_and(|p| matches!(&p.projection, Projection::Svd(_, keep) if keep.is_empty()))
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
        prob.separable_target(&self.theta, r.as_mut_slice(), &mut self.phi);
        // No finiteness scan here: a non-finite Φ or c fails `projected_fit` below.
        let Some((alpha, projection)) = projected_fit(&self.phi, r, &mut self.normal) else {
            self.trial = None;
            r.fill(f64::INFINITY);
            return f64::INFINITY;
        };
        // r = Φ α − target, in place
        r.gemv(1.0, &self.phi, &alpha, -1.0);
        for (&i, &a) in prob.lin.iter().zip(alpha.iter()) {
            self.theta[i] = a;
        }
        self.trial = Some(Proj { alpha, projection });
        r.norm_squared()
    }
}

/// The projection operator behind a variable-projection factor: the normal equations keep
/// their Cholesky factor, so `J = D − Φ (ΦᵀΦ)⁻¹ Φᵀ D` matches the released fitter exactly.
#[allow(clippy::large_enum_variant)]
enum Projection {
    Normal(Cholesky<f64, Dyn>),
    Svd(Factor, Vec<usize>),
}

type ProjectedFit = (DVector<f64>, Projection);

fn projected_fit(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    scratch: &mut NormalScratch,
) -> Option<ProjectedFit> {
    if let Some((x, chol)) = normal_fit(a, b, scratch) {
        return Some((x, Projection::Normal(chol)));
    }
    let fac = factor_with(a, b, true, false)?;
    let mut x = DVector::zeros(a.ncols());
    fac.solve_with_g(&mut x);
    let keep: Vec<_> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
    Some((x, Projection::Svd(fac, keep)))
}

impl Lsq for VarPro<'_> {
    fn dims(&self) -> (usize, usize) {
        (self.prob.nonlin.len(), self.prob.m)
    }
    fn tracker(&mut self) -> &mut Tracker {
        self.tr
    }
    fn residual(&mut self, beta: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
        self.tr.sampled_check()?;
        let sse = self.project(beta, r);
        self.tr.nfev += 1;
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
        self.tr.sampled_check()?;
        // The normal path reads the stored Φ, so the accepted trial must be the last residual.
        debug_assert!(self.trial.is_none(), "residual evaluated after accept");
        let cur = self
            .current
            .as_ref()
            .expect("jacobian before an accepted residual");
        let prob = &mut *self.prob;
        let theta = &mut self.theta;
        for (&i, &b) in prob.nonlin.iter().zip(beta.iter()) {
            theta[i] = b;
        }
        for (&i, &a) in prob.lin.iter().zip(cur.alpha.iter()) {
            theta[i] = a;
        }
        prob.jacobian_nonlinear(theta, &mut self.dnl);
        // J = D − Φ (ΦᵀΦ)⁻¹Φᵀ D on the normal path, D − U (UᵀD) on the SVD path.
        // The ΦᵀD product is formed in the reusable `xtd` buffer (same operations, same
        // order as the allocating `tr_mul`/`solve` it replaces).
        let mut xtd = std::mem::take(&mut self.xtd);
        match &cur.projection {
            Projection::Normal(chol) => {
                if xtd.shape() != (self.phi.ncols(), self.dnl.ncols()) {
                    xtd = DMatrix::zeros(self.phi.ncols(), self.dnl.ncols());
                }
                self.phi.tr_mul_to(&self.dnl, &mut xtd);
                chol.solve_mut(&mut xtd);
                j.copy_from(&self.dnl);
                j.gemm(-1.0, &self.phi, &xtd, 1.0);
            }
            Projection::Svd(fac, keep) => {
                let Some(u) = fac.u() else {
                    self.xtd = xtd;
                    return Ok(false);
                };
                let u = if keep.len() == u.ncols() {
                    u
                } else {
                    u.select_columns(keep)
                };
                if xtd.shape() != (u.ncols(), self.dnl.ncols()) {
                    xtd = DMatrix::zeros(u.ncols(), self.dnl.ncols());
                }
                u.tr_mul_to(&self.dnl, &mut xtd);
                j.copy_from(&self.dnl);
                j.gemm(-1.0, &u, &xtd, 1.0);
            }
        }
        self.xtd = xtd;
        Ok(true)
    }
}
