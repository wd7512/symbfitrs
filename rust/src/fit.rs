//! The fit: variable projection + Levenberg–Marquardt, or Adam when asked for.
//!
//! Structural degenerate cases: no eligible linear parameters → ordinary LM; all parameters
//! linear → one linear solve. Variable projection that stops at a rank-deficient basis hands
//! over to ordinary LM, whose stopping test is valid there.

use nalgebra::DVector;

use crate::problem::Problem;
use crate::solvers::adam;
use crate::solvers::core::{solve, Method, Opts};
use crate::solvers::full::FullLsq;
use crate::solvers::varpro::VarPro;
use crate::solvers::{Lsq, Status};
use crate::tracker::{Stop, Tracker};

/// Wall-clock budget for the full-LM continuation after a rank-deficient restart.
const RESTART_BUDGET_MS: f64 = 5.0;

/// Which route `fit` took.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Path {
    /// Variable projection + LM: the normal route.
    VarPro,
    /// LM on all parameters: no eligible linear parameters, or variable projection ended
    /// at a rank-deficient basis and the full problem continued from there.
    Full,
    /// Every parameter linear: one linear solve.
    Linear,
    /// Adam on all parameters (`Method::Adam`).
    Adam,
}

impl Path {
    /// Suffix shown after the fitter's name in reports; `None` for the normal route.
    pub fn label(self) -> Option<&'static str> {
        match self {
            Path::VarPro => None,
            Path::Full => Some("LM fallback"),
            Path::Linear => Some("linear solve"),
            Path::Adam => Some("Adam"),
        }
    }
}

/// Fit `prob` from `theta0` under `tr`'s deadline. Returns the status and the route taken.
pub fn fit(prob: &mut Problem, theta0: &[f64], tr: &mut Tracker) -> (Status, Path) {
    fit_with(prob, theta0, tr, &Opts::default())
}

/// `fit` with solver options. `base.lower`/`upper` are per parameter (length p). Bounds on a
/// linear parameter turn variable projection off (all parameters are then ordinary variables);
/// otherwise the bounds of the nonlinear parameters are passed to the projected problem.
pub fn fit_with(prob: &mut Problem, theta0: &[f64], tr: &mut Tracker, base: &Opts) -> (Status, Path) {
    if base.method == Method::Adam {
        let mut full = FullLsq::new(prob, tr, base.prior.as_ref());
        let x0 = DVector::from_column_slice(theta0);
        return (adam::solve(&mut full, &x0, base, &base.adam), Path::Adam);
    }
    let mut opts = base.clone();
    let finite = |v: &Option<Vec<f64>>, i: usize, inf: f64| v.as_ref().is_some_and(|b| b[i] != inf);
    let lin_bounded = prob.lin.iter().any(|&i| finite(&base.lower, i, f64::NEG_INFINITY) || finite(&base.upper, i, f64::INFINITY));
    // a prior couples every parameter, so it is fitted on the full problem
    if !prob.lin.is_empty() && prob.sep.is_some() && !lin_bounded && base.prior.is_none() {
        let pick = |v: &Option<Vec<f64>>| v.as_ref().map(|b| prob.nonlin.iter().map(|&i| b[i]).collect::<Vec<f64>>());
        opts.lower = pick(&base.lower);
        opts.upper = pick(&base.upper);
        let mut vp = VarPro::new(prob, tr);
        let beta0 = vp.beta_of(theta0);
        if beta0.is_empty() {
            // fully linear: the single projected solve is the exact answer
            let mut r = DVector::zeros(vp.m());
            return match vp.residual(&beta0, &mut r) {
                Ok(sse) if sse.is_finite() => {
                    vp.tracker().accept_step(true);
                    (Status::Converged, Path::Linear)
                }
                Ok(_) => (Status::Failure("non-finite linear solve".into()), Path::Linear),
                Err(Stop::Deadline) => (Status::Deadline, Path::Linear),
            };
        }
        let status = solve(&mut vp, &beta0, &opts);
        if !matches!(status, Status::Converged | Status::Stalled) {
            return (status, Path::VarPro);
        }
        // Ended at a rank-deficient basis: the projected problem's stopping test does not
        // hold there (see `VarPro::rank_deficient_restart`), so the full problem decides.
        let Some(theta) = vp.rank_deficient_restart(theta0) else {
            return (status, Path::VarPro);
        };
        // The restart point has the iterate's loss; it replaces the iterate as the last
        // trace entry instead of adding a step.
        if let Some(t) = &mut tr.trace {
            t.pop();
        }
        // Cap the continuation: rank-deficient starts can otherwise spend the whole budget
        // polishing a better minimum, dominating a suite's runtime.
        tr.cap_deadline_ms(RESTART_BUDGET_MS);
        let mut full = FullLsq::new(prob, tr, None);
        (solve(&mut full, &DVector::from_vec(theta), base), Path::Full)
    } else {
        let mut full = FullLsq::new(prob, tr, base.prior.as_ref());
        let x0 = DVector::from_column_slice(theta0);
        (solve(&mut full, &x0, &opts), Path::Full)
    }
}
