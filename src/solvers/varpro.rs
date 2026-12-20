//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::{DMatrix, DVector, DVectorView, DVectorViewMut};

use super::{Lsq, Status};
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
    phi: DMatrix<f64>,
    dnl: DMatrix<f64>,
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
        let Some((alpha, projection)) = projected_fit(&self.phi, r) else {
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
        Ok(true)
    }
}

use crate::constants::{LOSS_FLOOR, XTOL};
use crate::tape::{Bound, Op};

// The compiled link already has symbolic partials. Bind each scalar parameter
// to a column of predictions, so we only need one derivative per predictor.
pub(crate) fn fit_predictors(
    model: &crate::Model,
    a: &DMatrix<f64>,
    y: &[f64],
    start: &[f64],
    tr: &mut Tracker,
) -> Result<Status, String> {
    let mut program = (*model.fj).clone();
    for op in &mut program.ops {
        if let Op::Param(j) = *op {
            *op = Op::Var(j);
        }
    }
    let program = std::sync::Arc::new(program);
    let (m, p) = a.shape();
    let mut z = vec![vec![0.; m]; model.params.len()];
    let (mut r, mut d) = (DVector::zeros(m), DVector::zeros(m));
    let mut x = DVector::from_column_slice(start);
    let mut direction = DVector::<f64>::zeros(start.len());
    let mut g = direction.clone();
    let (mut prev, mut step) = (f64::INFINITY, 0.0_f64);
    // (coefficient step, gradient change, reciprocal curvature, scratch scalar)
    let mut memory: Vec<(DVector<f64>, DVector<f64>, f64, f64)> = Vec::new();
    loop {
        if tr.check().is_err() {
            return Ok(Status::Deadline);
        }
        let trial = &x + step * &direction;
        for (col, b) in z.iter_mut().zip(trial.as_slice().chunks_exact(p)) {
            DVectorViewMut::from_slice(col, m).gemv(1., a, &DVectorView::from_slice(b, p), 0.);
        }
        // All inputs are now columns, so binding evaluates the whole link.
        let tape = Bound::new(program.clone(), &z, m, 0)?;
        tape.output_into(0, r.as_mut_slice());
        r -= DVectorView::from_slice(y, m);
        let sse = r.norm_squared();
        tr.nfev += 1;
        tr.record(trial.as_slice(), sse);
        if !sse.is_finite() || sse >= prev {
            if tr.nfev == 1 {
                return Ok(Status::Failure("non-finite start".into()));
            }
            step *= 0.5;
            if step < 1e-14 {
                return Ok(Status::Stalled);
            }
            continue;
        }
        tr.steps += usize::from(tr.nfev > 1);
        if tr.best_loss <= LOSS_FLOOR {
            return Ok(tr.converged("exact"));
        }
        let mut grad = DVector::zeros(start.len());
        for (k, block) in grad.as_mut_slice().chunks_exact_mut(p).enumerate() {
            tape.output_into(k + 1, d.as_mut_slice());
            d.component_mul_assign(&r);
            a.tr_mul_to(&d, &mut DVectorViewMut::from_slice(block, p));
        }
        // Store only positive-curvature secant pairs for the two-loop recursion.
        // For a scaled isometry this initial inverse curvature is exact.
        let mut scale = sse / grad.norm_squared();
        if tr.steps > 0 {
            let s = &trial - &x;
            if s.norm() <= XTOL * (XTOL + x.norm()) {
                return Ok(tr.converged("xtol"));
            }
            let delta = &grad - &g;
            let sy = s.dot(&delta);
            if sy > 0. && sy.is_finite() {
                scale = sy / delta.norm_squared();
                if memory.len() == 10 {
                    memory.remove(0);
                }
                memory.push((s, delta, 1. / sy, 0.));
            }
        }
        (x, prev, g, step) = (trial, sse, grad, 1.);
        if g.iter().all(|&v| v == 0.) {
            return Ok(tr.converged("gtol"));
        }
        direction = -&g;
        for (s, y, rho, alpha) in memory.iter_mut().rev() {
            *alpha = *rho * s.dot(&direction);
            direction.axpy(-*alpha, y, 1.);
        }
        direction *= scale;
        for (s, y, rho, alpha) in &memory {
            direction.axpy(alpha - rho * y.dot(&direction), s, 1.);
        }
        if !direction.iter().all(|v| v.is_finite()) {
            return Ok(tr.nonfinite_abort(tr.steps > 0));
        }
    }
}
