//! The linear solve reads a model in parts, which round unlike the whole when a parameter is
//! huge. Then the model's own loss is reported, and if that is far off, the model itself is fitted.
//!
//! Both functions are kept out of `.text`, so that they move nothing there: moved hot functions
//! alone have made large fits slower.

use crate::constants::{CLOSE, HUGE, NEAR, PARTS_NFEV, SAME_FIT, Y_ROUNDING};
use crate::finish::{better, fit_checked, flat, forget};
use crate::fit::fit_with;
use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::solvers::Status;
use crate::tracker::Tracker;

/// `fit_checked`, then on to check the loss of a model that was solved in parts.
#[inline(never)]
#[cfg_attr(target_os = "linux", unsafe(link_section = ".text_parts"))]
pub(crate) fn fit_true(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
) -> Status {
    let status = fit_checked(prob, theta0, tr, opts);
    if prob.lin.is_empty() {
        status
    } else {
        check_parts(prob, theta0, tr, opts, status)
    }
}

#[inline(never)]
#[cfg_attr(target_os = "linux", unsafe(link_section = ".text_parts"))]
fn check_parts(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
    status: Status,
) -> Status {
    let Some(best) = &tr.best_theta else {
        return status;
    };
    let largest = best.iter().fold(0.0_f64, |m, p| m.max(p.abs()));
    if largest <= HUGE {
        return status;
    }
    // Parameters are on the scale of y, whatever the weights.
    let y = prob.raw_y.as_ref().unwrap_or(&prob.y_eff);
    let size = size_about(prob, y, 0.0);
    if largest <= HUGE * (1.0 + size.sqrt()) {
        return status;
    }
    let best = best.clone();
    let mut buffer = vec![0.0; prob.m];
    let sse = prob.residual(&best, &mut buffer);
    let loss = sse * prob.inv_scale;
    let off = (loss.sqrt() - tr.best_loss.sqrt()).abs();
    // As for jumps: a difference that is nothing next to the spread of y, or rounding.
    let y = &prob.y_eff;
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let right = off
        <= SAME_FIT * size_about(prob, y, mean).sqrt()
            + Y_ROUNDING * size_about(prob, y, 0.0).sqrt();
    if right || off <= CLOSE * loss.sqrt() {
        tr.best_loss = loss;
        return status;
    }
    // A step limit fits every parameter by the model's own derivatives. Parts that cancel can
    // crawl for ever, so these fits get bounded work.
    let mut whole = opts.clone();
    whole.step_limit.get_or_insert(f64::INFINITY);
    let (user, reason) = (tr.max_nfev, tr.reason);
    let cap = tr.nfev + PARTS_NFEV * (prob.p + 1);
    tr.max_nfev = Some(user.map_or(cap, |n| n.min(cap)));
    forget(tr, &best, sse);
    let mut again = fit_with(prob, theta0, tr, &whole);
    if tr.best_theta.as_ref() == Some(&best) {
        again = fit_with(prob, &best, tr, &whole);
    }
    tr.max_nfev = user;
    // A fit whose number was only a little off keeps its status, unless the new one is better.
    let improved = better(prob, tr, loss, reason);
    if !(improved || off > NEAR * loss.sqrt()) {
        return status;
    }
    match again {
        Status::Limit("max_nfev") if user.is_none_or(|n| tr.nfev < n) => Status::Stalled,
        // The refit ends with the same question as any fit of a square root.
        Status::Converged
            if prob.checks.1
                && !matches!(tr.reason, "exact" | "linear")
                && flat(prob, tr, &whole) =>
        {
            Status::Stalled
        }
        again => again,
    }
}

/// Mean squared distance of the weighted data from `about`.
#[inline(always)]
fn size_about(prob: &Problem, y: &[f64], about: f64) -> f64 {
    y.iter().map(|y| (y - about).powi(2)).sum::<f64>() * prob.inv_scale
}
