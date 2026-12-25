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
    let mut values = vec![0.0; prob.m];
    // A fit from here gets as many evaluations as the fit it follows had, or 10, to get lower.
    let (limit, work) = (tr.max_nfev, tr.nfev.max(10));
    'bends: for (mut args, moves) in bends(prob) {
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
            let (reason, before, steps) = (tr.reason, tr.best_loss, tr.steps);
            let rows = tr.trace.as_ref().map_or(0, Vec::len);
            let cap = tr.nfev + work;
            tr.max_nfev = Some(limit.map_or(cap, |limit| limit.min(cap)));
            let mut again = fit_with(prob, &start, tr, opts);
            tr.max_nfev = limit;
            // Cut off but lower: it goes on under the caller's limits, to be labelled as usual.
            if matches!(again, Status::Limit("max_nfev")) && better(prob, tr, before, reason) {
                if let Some(from) = tr.best_theta.clone() {
                    again = fit_with(prob, &from, tr, opts);
                }
            }
            // A trace keeps one row per step, so a fit from here that got lower counts as one.
            let lower = tr.best_loss < before;
            tr.steps = steps + usize::from(lower);
            let moved = tr.best_theta.clone().filter(|_| lower);
            if let Some(trace) = tr.trace.as_mut() {
                trace.truncate(rows);
                trace.extend(moved);
            }
            if better(prob, tr, before, reason) {
                status = match again {
                    Status::Failure(_) => Status::Stalled,
                    again => again,
                };
            }
            // A fit from here that gains little is the last, so a right answer pays for one.
            if tr.best_loss > 0.99 * before {
                break 'bends;
            }
        }
    }
    status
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

fn mixed(values: &[f64]) -> bool {
    values.iter().any(|&v| v > 0.0) && values.iter().any(|&v| v < 0.0)
}

#[cfg(test)]
mod tests {
    use crate::driver::{compile, Data, FitOptions};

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
