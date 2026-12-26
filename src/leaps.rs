//! A first step can throw a parameter far out, to where the model is flat and the fit stops
//! there as `converged`. Such an answer is far from its start and explains little of the data,
//! so the fit is run again from the same start with every step capped, and the lower one kept.

use crate::bends::{refit, scatter};
use crate::constants::{LEAP, LEAP_CAP, LEAP_MOST, LEAP_WORK, POOR_FIT};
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
    if tr.best_loss <= POOR_FIT * spread(prob) {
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
    // A run that does not converge is dropped, and it can't go on for ever.
    let (limit, most) = (tr.max_nfev, tr.nfev + LEAP_MOST);
    tr.max_nfev = Some(limit.map_or(most, |limit| limit.min(most)));
    let work = (4 * tr.nfev).max(LEAP_WORK);
    let again = refit(prob, tr, &capped, theta0, (work, true));
    tr.max_nfev = limit;
    again.unwrap_or(status)
}

/// The loss of the best constant: the weighted spread of the data.
fn spread(prob: &Problem) -> f64 {
    let y = &prob.y_eff;
    let weight = |i: usize| prob.w.as_ref().map_or(1.0, |w| w[i]);
    let (mut top, mut bottom) = (0.0, 0.0);
    for (i, y) in y.iter().enumerate() {
        top += weight(i) * y;
        bottom += weight(i) * weight(i);
    }
    let mean = top / bottom;
    let about = y
        .iter()
        .enumerate()
        .map(|(i, y)| (y - weight(i) * mean).powi(2));
    about.sum::<f64>() * prob.inv_scale
}
