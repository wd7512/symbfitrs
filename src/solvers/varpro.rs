//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::{DMatrix, DVector};

use super::core::{solve, Opts};
use super::full::{solve_maybe, FullLsq, Transformed};
use super::{Lsq, Status};
use crate::constants::SCALE_GAIN;
use crate::linalg::{linear_fit, projected_fit, rescale, short_column, Projection};
use crate::problem::Problem;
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
    /// β, kept when a short column was dropped.
    dropped_at: Option<DVector<f64>>,
}

pub struct VarPro<'a> {
    pub prob: &'a mut Problem,
    pub tr: &'a mut Tracker,
    theta: Vec<f64>,
    phi: DMatrix<f64>,
    dnl: DMatrix<f64>,
    trial: Option<Proj>,
    current: Option<Proj>,
    scaled: bool,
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
            scaled: false,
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
    #[inline(always)]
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
        let Some(mut fit) = projected_fit(&self.phi, r, self.dnl.ncols()) else {
            self.trial = None;
            r.fill(f64::INFINITY);
            return f64::INFINITY;
        };
        if self.scaled {
            rescale(&self.phi, r, &mut fit);
        }
        let (alpha, projection) = fit;
        // r = Φ α − target, in place
        r.gemv(1.0, &self.phi, &alpha, -1.0);
        for (&i, &a) in prob.lin.iter().zip(alpha.iter()) {
            self.theta[i] = a;
        }
        let dropped_at = matches!(&projection, Projection::Svd(f, keep)
            if keep.len() < alpha.len() && short_column(&self.phi, f.smax))
        .then(|| beta.clone());
        self.trial = Some(Proj {
            alpha,
            projection,
            dropped_at,
        });
        r.norm_squared()
    }
}

impl VarPro<'_> {
    /// The fit again with every column scaled, if the answer rests on a column dropped only for
    /// its size: scaling there fits clearly better, by more than rounding of an exact fit. It
    /// runs through the wrapper for transforms, which leaves the first run's code as it was.
    #[cfg_attr(target_os = "linux", unsafe(link_section = ".text_scaled"))]
    #[inline(never)]
    fn again(&mut self, beta0: &DVector<f64>, o: &Opts) -> Option<Status> {
        let beta = self.current.as_ref()?.dropped_at.clone()?;
        let mut r = DVector::zeros(self.prob.m);
        let before = self.project(&beta, &mut r).sqrt();
        self.scaled = true;
        let after = self.project(&beta, &mut r).sqrt();
        (self.scaled, self.trial) = (false, None);
        let noise = 1e-8 * self.prob.y_eff.iter().map(|y| y * y).sum::<f64>().sqrt();
        let better = after < SCALE_GAIN * before - noise;
        if !better {
            return None;
        }
        let mut vp = VarPro::new(self.prob, self.tr);
        vp.scaled = true;
        Some(match o.transforms.as_deref() {
            None => solve(&mut vp, beta0, o),
            Some(cols) => solve(
                &mut Transformed {
                    inner: &mut vp,
                    cols,
                },
                beta0,
                o,
            ),
        })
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
        let mut phi = DMatrix::zeros(m, k);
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
    if matches!(status, Status::Converged | Status::Stalled) {
        if let Some(status) = vp.again(&beta0, &vp_opts) {
            return status;
        }
    }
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
            Projection::Large(large) => large.project(&self.phi, &self.dnl, j),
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
        // Only rounding is left of these, which the column scaling would blow up.
        for &i in &prob.absorbed {
            j.column_mut(i).fill(0.0);
        }
        Ok(true)
    }
}
