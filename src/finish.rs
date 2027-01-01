//! What happens after a fit: the solver's answer is checked for the few ways it can stop short,
//! and the fit carries on when it did. The solver itself does not know about any of this, so
//! ordinary fits pay next to nothing for it.

use std::borrow::Cow;

use nalgebra::DMatrix;

use crate::bends::use_bends;
use crate::constants::{GOOD_FIT, NUDGE, REAL_GAIN, SAME_FIT, SMALL_Y, Y_ROUNDING};
use crate::fit::{clamp_start, fit_with};
use crate::jumps::search_jumps;
use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::solvers::Status;
use crate::tape::Bin::{self, Le, Lt, Max, Min};
use crate::tape::{Bin::Pow, Op, Program, Un};
use crate::tracker::Tracker;

/// Whether any of `params` is inside an operation that `jump` picks out.
fn inside(model: &Program, params: &[usize], jump: fn(&Op) -> bool) -> bool {
    let mut depends = Vec::with_capacity(model.ops.len());
    model.ops.iter().any(|op| {
        let mut on = matches!(*op, Op::Param(j) if params.contains(&(j as usize)));
        op.visit_args(|r| on |= depends[r as usize]);
        depends.push(on);
        on && jump(op)
    })
}

/// What a fit of `model` must know: whether a `linear` parameter is inside a jump, whether there
/// is a square root, whether there is a bend, and whether some operation has no value for some
/// arguments, so that no point may be returned without evaluating it.
pub(crate) fn checks(model: &Program, linear: &[usize]) -> (bool, bool, bool, bool) {
    let root = |op: &Op| matches!(op, Op::Un(Un::Sqrt, _));
    let jump = |op: &Op| matches!(op, Op::Un(Un::Step | Un::Sign | Un::Wrap, _));
    let bend = |op: &Op| matches!(op, Op::Un(Un::Abs, _) | Op::Bin(Max | Min | Lt | Le, ..));
    let edge = |op: &Op| {
        matches!(
            op,
            Op::Un(Un::Sqrt | Un::Log | Un::Asin | Un::Acos, _) | Op::Bin(Pow, ..)
        )
    };
    let any = |is: fn(&Op) -> bool| model.ops.iter().any(is);
    (inside(model, linear, jump), any(root), any(bend), any(edge))
}

/// `fit_with`, then on with a fit that stopped too soon: at a wrong answer for a jump, or on
/// small data.
#[inline(never)]
pub(crate) fn fit_checked(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
) -> Status {
    let mut status = fit_with(prob, theta0, tr, opts);
    let mut opts = Cow::Borrowed(opts);
    let tiny = prob.y_eff.iter().all(|y| y.abs() < SMALL_Y);
    if prob.checks.0 {
        // The solve below is poor at tiny data, so finish this one first.
        if tiny && status == Status::Converged {
            status = finish_small(prob, tr, &opts);
        }
        // From here on every parameter is fitted by the model's own derivatives, which is what
        // any step limit does.
        opts.to_mut().step_limit.get_or_insert(f64::INFINITY);
        status = check_jumps(prob, theta0, tr, &opts).unwrap_or(status);
        status = search_jumps(prob, tr, &opts, status);
    }
    if tiny && status == Status::Converged {
        status = finish_small(prob, tr, &opts);
    }
    if prob.checks.2 {
        status = use_bends(prob, tr, &opts, status);
    }
    if prob.checks.1 {
        // A bend can hold a fit anywhere, so a small model that has one is tried everywhere.
        let all = prob.checks.2 && prob.nonlin.len() <= 2;
        // Carry on from a lower loss beside the answer, a few times at most.
        for round in 0..4 {
            let stuck = status == Status::Converged && tr.reason != "exact";
            if !(stuck && beside(prob, tr, &opts, all)) {
                break;
            }
            status = match tr.best_theta.clone().filter(|_| round < 3) {
                Some(from) => fit_with(prob, &from, tr, &opts),
                None => Status::Stalled,
            };
            if matches!(status, Status::Failure(_)) {
                status = Status::Stalled;
            }
        }
    }
    let solved = matches!(tr.reason, "exact" | "linear");
    if prob.checks.1 && status == Status::Converged && !solved && flat(prob, tr, &opts) {
        status = Status::Stalled;
    }
    status
}

/// Whether the loss is lower right beside a converged answer, as it can be where a square root
/// is 0 and the slope is infinite or has a kink. A parameter at 0 is tried, or `all` of them. A
/// move counts as a step, so a trace keeps one row per step.
#[cold]
fn beside(prob: &mut Problem, tr: &mut Tracker, opts: &Opts, all: bool) -> bool {
    let Some(best) = tr.best_theta.clone() else {
        return false;
    };
    if tr.max_iterations.is_some_and(|m| tr.steps >= m) {
        return false;
    }
    let (reason, before, limit, trace) = (tr.reason, tr.best_loss, tr.max_nfev, tr.trace.take());
    let tried = |&i: &usize| all || best[i].abs() < NUDGE * NUDGE;
    for i in prob.nonlin.clone().into_iter().filter(tried) {
        for step in [NUDGE, -NUDGE] {
            let mut near = best.clone();
            near[i] += (best[i].abs() + 0.1) * step;
            clamp_start(&mut near, Some(opts));
            // A bound can put the move back on the answer.
            if near != best {
                // One evaluation, within the caller's limit.
                tr.max_nfev = Some(limit.map_or(tr.nfev + 1, |l| l.min(tr.nfev + 1)));
                fit_with(prob, &near, tr, opts);
            }
        }
    }
    (tr.max_nfev, tr.trace) = (limit, trace);
    if tr.best_loss < before {
        tr.steps += 1;
        if let (Some(rows), Some(moved)) = (tr.trace.as_mut(), &tr.best_theta) {
            rows.push(moved.clone());
        }
    }
    better(prob, tr, before, reason)
}

/// Whether some parameter changes no prediction: 1% either way, the loss stays the same. Such a
/// fit can't tell that it is at a minimum.
#[cold]
pub(crate) fn flat(prob: &mut Problem, tr: &Tracker, opts: &Opts) -> bool {
    let Some(best) = &tr.best_theta else {
        return false;
    };
    let mut buffer = vec![0.0; prob.m];
    let sse = prob.residual(best, &mut buffer);
    // An exact answer is right whatever its parts do.
    if sse <= 1e-20 * prob.y_eff.iter().map(|y| y * y).sum::<f64>() {
        return false;
    }
    let fixed = |i: usize| {
        (opts.lower.as_ref().zip(opts.upper.as_ref())).is_some_and(|(l, u)| l[i] == u[i])
    };
    // Only a parameter whose slope is next to nothing can be one.
    let mut slopes = DMatrix::zeros(prob.m, prob.p);
    prob.jacobian(best, &mut slopes);
    let small = 1e-6 * (sse / prob.m as f64).sqrt();
    // A parameter inside a step or a condition need not change one: it can move between two points.
    let step = |op: &Op| {
        let compares = matches!(op, Op::Bin(Bin::Lt | Bin::Le, ..));
        compares || matches!(op, Op::Un(Un::Step | Un::Sign, _))
    };
    (0..best.len()).any(|i| {
        !fixed(i)
            && slopes.column(i).amax() * (best[i].abs() + 0.1) * NUDGE <= small
            && !inside(&prob.f.0, &[i], step)
            && [NUDGE, -NUDGE].iter().all(|step| {
                let mut near = best.clone();
                near[i] += (best[i].abs() + 0.1) * step;
                (prob.residual(&near, &mut buffer) - sse).abs() <= 1e-12 * sse
            })
    })
}

/// Carry on from tiny data's answer: the solver's limits and its scale for a flat column are partly
/// fixed, so it can stop too soon. The limits become what they would be if the largest value
/// were 1. Each fit measures the columns again, so repeat while that helps.
#[cold]
fn finish_small(prob: &mut Problem, tr: &mut Tracker, opts: &Opts) -> Status {
    let mut status = Status::Converged;
    let size = prob.y_eff.iter().fold(0.0, |big: f64, y| big.max(y.abs()));
    let exact = (SMALL_Y * size).powi(2);
    if size * size == 0.0 || tr.reason == "exact" && tr.best_loss <= exact {
        return status;
    }
    let mut opts = opts.clone();
    opts.loss_floor *= size * size;
    opts.xtol *= size.sqrt();
    while let Some(start) = tr.best_theta.clone() {
        let before = tr.best_loss;
        let again = fit_with(prob, &start, tr, &opts);
        let better = tr.best_loss < 0.5 * before;
        if tr.best_loss <= exact {
            // Right, whatever stopped the last fit.
            status = Status::Converged;
        } else if better || matches!(again, Status::Failure(_)) {
            status = again;
        }
        if !better {
            break;
        }
    }
    status
}

/// Whether the answer beats the one before by more than rounding. If not, that one's reason stays.
pub(crate) fn better(prob: &Problem, tr: &mut Tracker, before: f64, reason: &'static str) -> bool {
    let size = prob.y_eff.iter().map(|y| y * y).sum::<f64>() * prob.inv_scale;
    let better = before - tr.best_loss > REAL_GAIN * before + f64::EPSILON * size;
    if !better {
        tr.reason = reason;
    }
    better
}

/// Make `guess`, with its true `sse`, the only answer so far.
#[inline(always)]
pub(crate) fn forget(tr: &mut Tracker, guess: &[f64], sse: f64) {
    tr.best_theta = None;
    tr.best_loss = f64::INFINITY;
    tr.hist_t_ms.clear();
    tr.hist_loss.clear();
    tr.trace.iter_mut().for_each(Vec::clear);
    tr.record(guess, sse);
}

/// A parameter inside step, sign or wrap is solved as linear: fast and exact when the data
/// cross no jump, but with the wrong loss when they do. Unless that answer is right and good,
/// it and `theta0` both start a fit of the real model.
fn check_jumps(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
) -> Option<Status> {
    let guess = tr.best_theta.clone().unwrap_or_else(|| theta0.to_vec());
    let mut buffer = vec![0.0; prob.m];
    let sse = prob.residual(&guess, &mut buffer);
    let y = &prob.y_eff;
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let size = |about: f64| y.iter().map(|y| (y - about).powi(2)).sum::<f64>() * prob.inv_scale;
    let (spread, rounding) = (size(mean), Y_ROUNDING * size(0.0).sqrt());
    let loss = sse * prob.inv_scale;
    let off = (loss.sqrt() - tr.best_loss.sqrt()).abs();
    let right = off <= SAME_FIT * spread.sqrt() + rounding;
    let good = loss <= GOOD_FIT * spread + rounding * rounding;
    if right && good && prob.residual(theta0, &mut buffer) >= sse {
        return None;
    }
    if !right {
        forget(tr, &guess, sse);
    }
    let (reason, before) = (tr.reason, tr.best_loss);
    let mut again = fit_with(prob, theta0, tr, opts);
    // A right answer is already the best around it, so only a wrong one is worth starting from.
    if !right && tr.best_theta.as_ref() == Some(&guess) {
        again = fit_with(prob, &guess, tr, opts);
    }
    (better(prob, tr, before, reason) || !right).then_some(again)
}
