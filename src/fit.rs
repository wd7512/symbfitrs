//! The fit: variable projection + Levenberg–Marquardt.
//!
//! Structural degenerate cases: no eligible linear parameters → ordinary LM; all parameters
//! linear → one linear solve.

use nalgebra::DVector;

use crate::problem::Problem;
use crate::solvers::core::{solve, Opts};
use crate::solvers::full::FullLsq;
use crate::solvers::varpro::VarPro;
use crate::solvers::{Lsq, Status};
use crate::tracker::{Stop, Tracker};

/// Fit `prob` from `theta0` under `tr`'s deadline.
pub fn fit(prob: &mut Problem, theta0: &[f64], tr: &mut Tracker) -> Status {
    let opts = Opts::default();
    let start = if !prob.lin.is_empty() && prob.sep.is_some() {
        let mut vp = VarPro::new(prob, tr);
        let beta0 = vp.beta_of(theta0);
        if beta0.is_empty() {
            // fully linear: the single projected solve is the exact answer
            let mut r = DVector::zeros(vp.dims().1);
            return match vp.residual(&beta0, &mut r) {
                Ok(sse) if sse.is_finite() => Status::Converged,
                Ok(_) => Status::Failure("non-finite linear solve".into()),
                Err(Stop::Deadline) => Status::Deadline,
            };
        }
        let status = solve(&mut vp, &beta0, &opts);
        if !matches!(status, Status::Converged | Status::Stalled) {
            return status;
        }
        let Some(restart) = vp.restart_full(theta0) else {
            return status;
        };
        restart
    } else {
        DVector::from_column_slice(theta0)
    };
    solve(&mut FullLsq { prob, tr }, &start, &opts)
}
