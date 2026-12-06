//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::{DMatrix, DVector};

use super::Lsq;
use crate::linalg::{projected_fit, Projection};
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
    c: DVector<f64>,
    phi: DMatrix<f64>,
    target: DVector<f64>,
    dnl: DMatrix<f64>,
    trial: Option<Proj>,
    current: Option<Proj>,
    /// Φ holds the accepted point's basis: the normal-path Jacobian reads it.
    phi_current: bool,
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
            phi_current: false,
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
        self.phi_current = false;
        for (&i, &b) in prob.nonlin.iter().zip(beta.iter()) {
            self.theta[i] = b;
        }
        for &i in &prob.lin {
            self.theta[i] = 0.0;
        }
        prob.separable(&self.theta, self.c.as_mut_slice(), &mut self.phi);
        // No finiteness scan here: a non-finite Φ or c fails `projected_fit` below.
        for i in 0..prob.m {
            self.target[i] = prob.y_eff[i] - self.c[i];
        }
        let Some((alpha, projection)) = projected_fit(&self.phi, &self.target) else {
            self.trial = None;
            r.fill(f64::INFINITY);
            return f64::INFINITY;
        };
        // r = Φ α − target
        r.copy_from(&self.target);
        r.gemv(1.0, &self.phi, &alpha, -1.0);
        for (&i, &a) in prob.lin.iter().zip(alpha.iter()) {
            self.theta[i] = a;
        }
        self.trial = Some(Proj { alpha, projection });
        r.norm_squared()
    }
}

impl Lsq for VarPro<'_> {
    fn dims(&self) -> (usize, usize) {
        (self.prob.nonlin.len(), self.prob.m)
    }
    fn tracker(&mut self) -> &mut Tracker {
        self.tr
    }
    fn residual(&mut self, beta: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
        self.tr.check()?;
        let t = std::time::Instant::now();
        let sse = self.project(beta, r);
        self.tr.nfev += 1;
        self.tr.n_passes += 1;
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
            self.phi_current = true;
        }
    }
    fn jacobian(&mut self, beta: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        self.tr.check()?;
        debug_assert!(self.phi_current, "residual evaluated after accept");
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
        match &cur.projection {
            Projection::Normal(chol) => {
                let xtd = chol.solve(&self.phi.tr_mul(&self.dnl));
                j.copy_from(&self.dnl);
                j.gemm(-1.0, &self.phi, &xtd, 1.0);
            }
            Projection::Svd(fac, keep) => {
                let Some(u) = fac.u() else {
                    return Ok(false);
                };
                let u = if keep.len() == u.ncols() {
                    u
                } else {
                    u.select_columns(keep)
                };
                let utd = u.tr_mul(&self.dnl);
                j.copy_from(&self.dnl);
                j.gemm(-1.0, &u, &utd, 1.0);
            }
        }
        self.tr.n_passes += 1;
        Ok(true)
    }
}
