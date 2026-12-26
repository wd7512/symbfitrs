//! A bend (abs, max, min, where) that no data point crosses is never used, and nothing pulls its
//! parameters back to where it would be. So move it into the data and fit again.

use std::sync::Arc;

use crate::finish::better;
use crate::fit::{clamp_start, fit_with};
use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::solvers::Status;
use crate::tape::{Bin, Bound, Op, Program, Un};
use crate::tracker::{valid_trial, Tracker};

/// Fit again from each place that brings an unused bend into the data, and keep what is lower.
pub(crate) fn use_bends(
    prob: &mut Problem,
    tr: &mut Tracker,
    opts: &Opts,
    mut status: Status,
) -> Status {
    if status != Status::Converged || matches!(tr.reason, "exact" | "linear") {
        return status;
    }
    let Some(theta) = tr.best_theta.clone() else {
        return status;
    };
    let spent = |used: usize, most: Option<usize>| most.is_some_and(|most| used >= most);
    let (mut values, mut residual) = (vec![0.0; prob.m], vec![0.0; prob.m]);
    // A fit from here gets as many evaluations as the fit it follows had, or 10, to get lower.
    let work = tr.nfev.max(10);
    let found = bends(prob);
    if found.is_empty() {
        return status;
    }
    // Residuals that are only scatter leave a new start nothing to explain.
    prob.residual(&theta, &mut residual);
    if scatter(&prob.x, &residual) {
        return status;
    }
    'bends: for (mut args, moves) in found {
        args.eval(&theta);
        args.output_into(0, &mut values);
        if mixed(&values) {
            continue;
        }
        for j in moves {
            if tr.check().is_err()
                || spent(tr.nfev, tr.max_nfev)
                || spent(tr.steps, tr.max_iterations)
            {
                break 'bends;
            }
            let Some(mut start) = place(&mut args, &theta, j, &mut values) else {
                continue;
            };
            clamp_start(&mut start, Some(opts));
            if !(opts.transforms.as_deref()).is_none_or(|t| valid_trial(t, &start)) {
                continue;
            }
            let before = tr.best_loss;
            status = refit(prob, tr, opts, &start, (work, false)).unwrap_or(status);
            // A fit from here that gains little is the last, so a right answer pays for one.
            if tr.best_loss > 0.99 * before {
                break 'bends;
            }
        }
    }
    status
}

/// Fit from `start`, for at most `work` evaluations unless it gets lower, and keep it if it is
/// better. Returns the label of the answer it brought. With `whole`, only an answer that
/// converged is kept.
pub(crate) fn refit(
    prob: &mut Problem,
    tr: &mut Tracker,
    opts: &Opts,
    start: &[f64],
    (work, whole): (usize, bool),
) -> Option<Status> {
    let (limit, reason, before, steps) = (tr.max_nfev, tr.reason, tr.best_loss, tr.steps);
    let rows = tr.trace.as_ref().map_or(0, Vec::len);
    let (held, history) = (tr.best_theta.clone(), tr.hist_loss.len());
    let cap = tr.nfev + work;
    tr.max_nfev = Some(limit.map_or(cap, |limit| limit.min(cap)));
    let mut again = fit_with(prob, start, tr, opts);
    tr.max_nfev = limit;
    // Cut off but lower: it goes on under the caller's limits, to be labelled as usual.
    if matches!(again, Status::Limit("max_nfev")) && better(prob, tr, before, reason) {
        if let Some(from) = tr.best_theta.clone() {
            again = fit_with(prob, &from, tr, opts);
        }
    }
    // Cut off or stuck with next to nothing gained: the fit's own answer and label stay.
    if again != Status::Converged && (whole || tr.best_loss > 0.99 * before) {
        (tr.best_theta, tr.best_loss, tr.reason) = (held, before, reason);
        tr.hist_t_ms.truncate(history);
        tr.hist_loss.truncate(history);
    }
    // A trace keeps one row per step, so a fit from here that got lower counts as one.
    let lower = tr.best_loss < before;
    tr.steps = steps + usize::from(lower);
    let moved = tr.best_theta.clone().filter(|_| lower);
    if let Some(trace) = tr.trace.as_mut() {
        trace.truncate(rows);
        trace.extend(moved);
    }
    let status = match again {
        Status::Failure(_) => Status::Stalled,
        again => again,
    };
    better(prob, tr, before, reason).then_some(status)
}

/// For each bend, a tape of what changes sign there (the argument of an abs, the difference of
/// the two sides of a max, a min or a condition) and the parameters that could move it. A bend
/// without data or without parameters is left out.
fn bends(prob: &Problem) -> Vec<(Bound, Vec<usize>)> {
    let mut ops = prob.f.0.ops.clone();
    let mut bends = Vec::new();
    for i in 0..prob.f.0.ops.len() {
        let end = match ops[i] {
            Op::Un(Un::Abs, a) => a,
            Op::Bin(Bin::Max | Bin::Min | Bin::Lt | Bin::Le, a, b) => {
                ops.push(Op::Bin(Bin::Sub, a, b));
                ops.len() as u32 - 1
            }
            _ => continue,
        };
        let needed = only(&ops, end);
        let by = |&j: &usize| needed.contains(&Op::Param(j as u32));
        let params: Vec<_> = prob.nonlin.iter().copied().filter(by).collect();
        let data = needed.iter().any(|op| matches!(op, Op::Var(_)));
        if !data || params.is_empty() {
            continue;
        }
        let program = Arc::new(Program {
            ops: needed,
            outputs: vec![vec![end]],
        });
        if let Ok(tape) = Bound::new(program, &prob.x, prob.m, prob.p) {
            bends.push((tape, params));
        }
    }
    bends
}

/// `ops` up to `end`, with all that it doesn't need blanked, so that it costs nothing.
fn only(ops: &[Op], end: u32) -> Vec<Op> {
    let mut ops = ops[..=end as usize].to_vec();
    let mut used = vec![false; ops.len()];
    used[end as usize] = true;
    for i in (0..ops.len()).rev() {
        if used[i] {
            ops[i].visit_args(|r| used[r as usize] = true);
        } else {
            ops[i] = Op::Const(0.0);
        }
    }
    ops
}

/// `theta` with parameter `j` moved so that the bend falls on the middle data point, if moving it
/// can put points on both sides.
fn place(args: &mut Bound, theta: &[f64], j: usize, values: &mut [f64]) -> Option<Vec<f64>> {
    let mut middle = |theta: &[f64], values: &mut [f64]| {
        args.eval(theta);
        args.output_into(0, values);
        let mut sorted = values.to_vec();
        let middle = sorted.len() / 2;
        *sorted.select_nth_unstable_by(middle, f64::total_cmp).1
    };
    let mut start = theta.to_vec();
    let mut here = middle(&start, values);
    // Secant steps: one is enough where the argument is linear in the parameter.
    let mut step = 1.0;
    for _ in 0..3 {
        let mut moved = start.clone();
        moved[j] += step;
        let slope = (middle(&moved, values) - here) / step;
        step = -here / slope;
        if !step.is_finite() || step == 0.0 {
            break;
        }
        start[j] += step;
        here = middle(&start, values);
    }
    middle(&start, values);
    mixed(values).then_some(start)
}

/// Whether the residuals show nothing along any variable: averaged over eight stretches of it,
/// they are no further from 0 than scatter alone would put them. Then no new start is tried.
pub(crate) fn scatter(variables: &[Vec<f64>], residual: &[f64]) -> bool {
    const STRETCHES: usize = 8;
    let total: f64 = residual.iter().map(|r| r * r).sum();
    variables.iter().all(|along| {
        let least = |a: f64, &b: &f64| a.min(b);
        let low = along.iter().fold(f64::INFINITY, least);
        let width = along.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)) - low;
        let mut bins = [(0.0, 0.0); STRETCHES];
        for (&a, &r) in along.iter().zip(residual) {
            let bin = ((a - low) / width * STRETCHES as f64) as usize;
            let bin = &mut bins[bin.min(STRETCHES - 1)];
            *bin = (bin.0 + r, bin.1 + 1.0);
        }
        let filled = bins.iter().filter(|bin| bin.1 > 0.0);
        let used = filled.clone().count() as f64;
        let between: f64 = filled.map(|bin| bin.0 * bin.0 / bin.1).sum();
        let spare = along.len() as f64 - used;
        spare >= 3.0 * used && between * spare < 2.0 * used * (total - between)
    })
}

fn mixed(values: &[f64]) -> bool {
    values.iter().any(|&v| v > 0.0) && values.iter().any(|&v| v < 0.0)
}

#[cfg(test)]
mod tests {
    use crate::driver::{compile, Data, FitOptions};

    #[test]
    fn a_right_answer_with_an_unused_bend_is_not_fitted_again() {
        let x: Vec<f64> = (0..200).map(|i| f64::from(i) / 40.0).collect();
        let noisy = |(i, x): (usize, &f64)| 2.0 * x + 1.0 + [0.05, -0.02, -0.04, 0.01][i % 4];
        let data = Data {
            y: x.iter().enumerate().map(noisy).collect(),
            x: vec![x],
            w: None,
            starts: Vec::new(),
            p0: Some(vec![2.1, 8.4, 1.1]),
        };
        let model = compile("a*min(x, c) + b", &["x".into()], None).unwrap();
        let fit = model.fit(data, &FitOptions::default()).unwrap();
        assert!(fit.converged() && fit.nfev <= 3, "{fit:?}");
    }

    #[test]
    fn a_bend_left_outside_the_data_is_brought_back() {
        let x: Vec<f64> = (0..50).map(|i| 1.0 + f64::from(i) / 4.9).collect();
        for (expr, y, p0) in [
            (
                "a*abs(x - b) + c",
                x.iter().map(|x| (x - 4.3).abs() + 2.0).collect::<Vec<_>>(),
                vec![1.1, -1.5, 5.9],
            ),
            (
                "a*max(x - c*x*x, 0) + b",
                x.iter().map(|x| (x - 0.2 * x * x).max(0.0) + 2.0).collect(),
                vec![1.0, 2.0, 0.0],
            ),
        ] {
            let data = Data {
                x: vec![x.clone()],
                y,
                w: None,
                starts: Vec::new(),
                p0: Some(p0),
            };
            let options = FitOptions {
                budget_ms: 1000.0,
                ..Default::default()
            };
            let model = compile(expr, &["x".into()], None).unwrap();
            let fit = model.fit(data, &options).unwrap();
            assert!(fit.converged() && fit.loss < 1e-18, "{expr} {fit:?}");
        }
    }
}
