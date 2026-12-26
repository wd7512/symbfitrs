//! A first step can throw a parameter far out, to where the model is flat and the fit stops
//! there as `converged`. Such an answer is far from its start and explains little of the data,
//! so the fit is run again from the same start with every step capped, and the lower one kept.

use crate::bends::{refit, scatter};
use crate::constants::{LEAP, LEAP_CAP, LEAP_WORK, POOR_FIT};
use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::solvers::Status;
use crate::tracker::Tracker;

pub(crate) fn retry_leap(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
    status: Status,
) -> Status {
    let solved = matches!(tr.reason, "exact" | "linear");
    if status != Status::Converged || solved || opts.step_limit.is_some() {
        return status;
    }
    let Some(best) = &tr.best_theta else {
        return status;
    };
    let far = |(&end, &start): (&f64, &f64)| (end - start).abs() > LEAP * (1.0 + start.abs());
    if !best.iter().zip(theta0).any(far) {
        return status;
    }
    let y = &prob.y_eff;
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let spread = y.iter().map(|y| (y - mean).powi(2)).sum::<f64>() * prob.inv_scale;
    if tr.best_loss <= POOR_FIT * spread {
        return status;
    }
    // Residuals that are only scatter leave a new start nothing to explain.
    let mut residual = vec![0.0; prob.m];
    prob.residual(best, &mut residual);
    if scatter(&prob.x, &residual) {
        return status;
    }
    let mut capped = opts.clone();
    capped.step_limit = Some(LEAP_CAP);
    let work = (4 * tr.nfev).max(LEAP_WORK);
    refit(prob, tr, &capped, theta0, work).unwrap_or(status)
}
