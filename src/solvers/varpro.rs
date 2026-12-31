//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::{DMatrix, DVector};

use super::core::Opts;
use super::full::{solve_maybe, FullLsq};
use super::{Lsq, Status};
use crate::constants::GEMM_COLUMNS;
use crate::linalg::{linear_fit, projected_fit, Projection};
use crate::problem::{zero_tails, Problem};
use crate::tracker::{Res, Stop, Tracker};

/// The algorithm a problem needs, decided once before any solver runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Every parameter is jointly linear: one exact solve, no LM iterations.
    Linear,
    /// Linear and nonlinear parameters: VarPro eliminates the linear block.
    Separable,
    /// No projection: no linear parameters, or an option disables projection.
    Full,
}

pub(crate) fn route(prob: &Problem, linear_constrained: bool) -> Route {
    if prob.lin.is_empty() || prob.sep.is_none() || linear_constrained {
        Route::Full
    } else if prob.nonlin.is_empty() {
        Route::Linear
    } else {
        Route::Separable
    }
}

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
    /// What the last Jacobian solved for, in the first `held` rows: Φ⁺ D, or Uᵀ D after an SVD.
    /// Copied here: keeping each Jacobian's own matrix alive slows small fits.
    solved: DMatrix<f64>,
    held: usize,
}

fn hold(solved: &mut DMatrix<f64>, held: &mut usize, x: &DMatrix<f64>) {
    solved.rows_mut(0, x.nrows()).copy_from(x);
    *held = x.nrows();
}

impl<'a> VarPro<'a> {
    pub fn new(prob: &'a mut Problem, tr: &'a mut Tracker) -> Self {
        let (m, p, k) = (prob.m, prob.p, prob.lin.len());
        VarPro {
            theta: vec![0.0; p],
            phi: crate::room::zeros(m, k),
            dnl: crate::room::zeros(m, p - k),
            trial: None,
            current: None,
            solved: DMatrix::zeros(k, p - k),
            held: 0,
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
        let Some((alpha, projection)) = projected_fit(&self.phi, r, self.dnl.ncols()) else {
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

/// One projected solve with α = Φ⁺(y − c); the left basis is not needed.
pub(crate) fn solve_linear(prob: &mut Problem, tr: &mut Tracker) -> Status {
    if tr.max_nfev.is_some_and(|m| tr.nfev >= m) {
        return Status::Limit("max_nfev");
    }
    let solved = tr.timed(|| {
        let (m, k) = (prob.m, prob.lin.len());
        let theta0 = vec![0.0; prob.p];
        let mut target = DVector::zeros(m);
        let mut phi = crate::room::zeros(m, k);
        prob.separable_target(&theta0, target.as_mut_slice(), &mut phi);
        let mut residual = DVector::zeros(m);
        let alpha = linear_fit(&phi, &target, &mut residual)?;
        let mut theta = theta0;
        for (&i, &a) in prob.lin.iter().zip(alpha.iter()) {
            theta[i] = a;
        }
        Some((theta, residual.norm_squared()))
    });
    match solved {
        Ok(Some((theta, sse))) => {
            tr.record(&theta, sse);
            if sse.is_finite() {
                tr.converged("linear")
            } else {
                Status::Failure("non-finite linear solve".into())
            }
        }
        Ok(None) => {
            tr.n_nonfinite += 1;
            Status::Failure("non-finite linear solve".into())
        }
        Err(Stop::Deadline) => Status::Deadline,
    }
}

/// VarPro on the nonlinear block, handing rank-deficient cases to full LM.
pub(crate) fn solve_separable(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
) -> Status {
    fn pick<T: Copy>(values: &Option<Vec<T>>, indices: &[usize]) -> Option<Vec<T>> {
        values
            .as_ref()
            .map(|v| indices.iter().map(|&i| v[i]).collect())
    }
    let mut vp_opts = opts.clone();
    vp_opts.lower = pick(&opts.lower, &prob.nonlin);
    vp_opts.upper = pick(&opts.upper, &prob.nonlin);
    vp_opts.transforms = pick(&opts.transforms, &prob.nonlin);
    let mut vp = VarPro::new(prob, tr);
    let beta0 = vp.beta_of(theta0);
    let status = solve_maybe(&mut vp, &beta0, &vp_opts);
    if !matches!(status, Status::Converged | Status::Stalled) || !vp.zero_rank() {
        return status;
    }
    let (prob, tr) = (vp.prob, vp.tr);
    solve_maybe(
        &mut FullLsq { prob, tr },
        &DVector::from_column_slice(theta0),
        opts,
    )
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
    #[inline]
    fn accept(&mut self) {
        if self.trial.is_some() {
            self.current = self.trial.take();
        }
    }
    /// The linear parameters follow to first order, by the last Jacobian's projection.
    fn keep(&mut self, _from: &DVector<f64>, beta: &DVector<f64>, sse: f64) -> bool {
        let Some(cur) = &self.current else {
            return false;
        };
        if self.held == 0 {
            return false;
        }
        let by = &self.solved;
        let from = self.prob.checks.3.then(|| self.theta.clone());
        let (theta, lin) = (&mut self.theta, &self.prob.lin);
        for (i, &j) in self.prob.nonlin.iter().enumerate() {
            let delta = beta[i] - theta[j];
            theta[j] = beta[i];
            if let Projection::Svd(fac, kept) = &cur.projection {
                for (row, &c) in kept.iter().enumerate() {
                    let along = by[(row, i)] * delta / fac.s[c];
                    for (a, &l) in lin.iter().enumerate() {
                        theta[l] -= fac.v[(a, c)] * along;
                    }
                }
            } else {
                for (a, &l) in lin.iter().enumerate() {
                    theta[l] -= by[(a, i)] * delta;
                }
            }
        }
        if let Some(from) = from {
            let small = super::full::negligible(&from, theta);
            theta.copy_from_slice(&from);
            return small;
        }
        self.tr.record(theta, sse);
        true
    }
    fn jacobian(&mut self, beta: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        self.held = 0;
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
            Projection::Large(large) => {
                if let Some(xtd) = large.project(&self.phi, &self.dnl, j) {
                    hold(&mut self.solved, &mut self.held, &xtd);
                }
            }
            Projection::Normal(chol) => {
                // Solved where `keep` reads it, so the common path neither allocates nor copies.
                self.phi.tr_mul_to(&self.dnl, &mut self.solved);
                chol.solve_mut(&mut self.solved);
                j.copy_from(&self.dnl);
                j.gemm(-1.0, &self.phi, &self.solved, 1.0);
                self.held = self.solved.nrows();
            }
            Projection::Svd(fac, keep) => {
                let Some(u) = fac.u() else {
                    return Ok(false);
                };
                let u = if keep.len() == u.ncols() {
                    u
                } else {
                    crate::room::require(u.nrows() * keep.len());
                    u.select_columns(keep)
                };
                let utd = u.tr_mul(&self.dnl);
                j.copy_from(&self.dnl);
                j.gemm(-1.0, &u, &utd, 1.0);
                hold(&mut self.solved, &mut self.held, &utd);
            }
        }
        // Only rounding is left of these, which the column scaling would blow up.
        for &i in &prob.absorbed {
            j.column_mut(i).fill(0.0);
        }
        // Projecting makes new tails, on which the matrix multiply is slow.
        if j.ncols() >= GEMM_COLUMNS {
            let m = j.nrows();
            zero_tails(j.as_mut_slice(), m);
        }
        Ok(true)
    }
}
