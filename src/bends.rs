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
    let (Some(mut args), Some(theta)) = (arguments(prob), tr.best_theta.clone()) else {
        return status;
    };
    let mut values = vec![0.0; prob.m];
    for k in 0..args.n_outputs() {
        args.eval(&theta);
        args.output_into(k, &mut values);
        if mixed(&values) {
            continue;
        }
        for j in prob.nonlin.clone() {
            if tr.max_nfev.is_some_and(|most| tr.nfev >= most) {
                return status;
            }
            let Some(mut start) = place(&mut args, k, &theta, j, &mut values) else {
                continue;
            };
            clamp_start(&mut start, Some(opts));
            if !(opts.transforms.as_deref()).is_none_or(|t| valid_trial(t, &start)) {
                continue;
            }
            let (reason, before) = (tr.reason, tr.best_loss);
            let again = fit_with(prob, &start, tr, opts);
            if better(prob, tr, before, reason) {
                status = match again {
                    Status::Failure(_) => Status::Stalled,
                    again => again,
                };
            }
        }
    }
    status
}

/// The model's tape, giving what changes sign at each bend instead of its value: the argument of
/// an abs, and the difference of the two sides of a max, a min or a condition.
fn arguments(prob: &Problem) -> Option<Bound> {
    let mut ops = prob.f.0.ops.clone();
    let mut outputs = Vec::new();
    for i in 0..ops.len() {
        let (a, b) = match ops[i] {
            Op::Un(Un::Abs, a) => {
                outputs.push(vec![a]);
                continue;
            }
            Op::Bin(Bin::Max | Bin::Min | Bin::Lt | Bin::Le, a, b) => (a, b),
            _ => continue,
        };
        outputs.push(vec![ops.len() as u32]);
        ops.push(Op::Bin(Bin::Sub, a, b));
    }
    if outputs.is_empty() {
        return None;
    }
    Bound::new(Arc::new(Program { ops, outputs }), &prob.x, prob.m, prob.p).ok()
}

/// `theta` with parameter `j` moved so that bend `k` falls on the middle data point, if moving it
/// can put points on both sides.
fn place(
    args: &mut Bound,
    k: usize,
    theta: &[f64],
    j: usize,
    values: &mut [f64],
) -> Option<Vec<f64>> {
    let mut middle = |theta: &[f64], values: &mut [f64]| {
        args.eval(theta);
        args.output_into(k, values);
        let mut sorted = values.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        sorted[sorted.len() / 2]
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
