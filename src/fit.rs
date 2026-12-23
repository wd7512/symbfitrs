//! Routing-first solver dispatch: classify the problem once, then run the one algorithm its
//! bin selects.
//!
//! Bins: [`Route::Linear`] (one exact linear solve, no left basis or VarPro scaffolding),
//! [`Route::Separable`] (VarPro eliminates the linear block and LM fits the rest), and
//! [`Route::Full`] (LM over every parameter). A bin exists only when it selects a materially
//! different algorithm; add future bins at [`route`], never as one-off branches in a solver.
//!
//! Extension points:
//! * a bound on a linear parameter, a step limit, and a future prior, classify as `Full`;
//! * `profile` fixes parameters before classification;
//! * `diagnose` reuses the selected route's factorisation instead of adding a route.

use nalgebra::DVector;
use std::sync::Arc;

use crate::constants::{NUDGE, REAL_GAIN};
use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::solvers::full::{solve_maybe, z_space, FullLsq};
use crate::solvers::varpro::{solve_linear, solve_separable};
use crate::solvers::Status;
use crate::tape::{Bound, Op, Program, Un};
use crate::tracker::Tracker;

/// The algorithm a problem needs, decided once before any solver runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    /// Every parameter is jointly linear: one exact solve, no LM iterations.
    Linear,
    /// Linear and nonlinear parameters: VarPro eliminates the linear block.
    Separable,
    /// No projection: no linear parameters, or an option disables projection.
    Full,
}

fn route(prob: &Problem, linear_constrained: bool) -> Route {
    if prob.lin.is_empty() || prob.sep.is_none() || linear_constrained {
        Route::Full
    } else if prob.nonlin.is_empty() {
        Route::Linear
    } else {
        Route::Separable
    }
}

/// Fit `prob` from `theta0` under `tr`'s deadline.
pub fn fit(prob: &mut Problem, theta0: &[f64], tr: &mut Tracker) -> Status {
    fit_checked(prob, theta0, tr, &Opts::default())
}

/// `fit_with`, then once more from close by if the fit ended at a square root of 0. The slope
/// there is infinite or has a kink, so the solver can stop short of a minimum.
pub(crate) fn fit_checked(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
) -> Status {
    let status = fit_with(prob, theta0, tr, opts);
    let has_root = |op: &Op| matches!(op, Op::Un(Un::Sqrt, _));
    if status != Status::Converged || tr.reason == "exact" || !prob.f.0.ops.iter().any(has_root) {
        return status;
    }
    leave_root(prob, tr, opts).unwrap_or(status)
}

/// The restart, if the best answer so far is at a root and the restart beats it.
#[cold]
fn leave_root(prob: &mut Problem, tr: &mut Tracker, opts: &Opts) -> Option<Status> {
    let mut start = tr.best_theta.clone().filter(|best| at_root(prob, best))?;
    let (reason, before) = (tr.reason, tr.best_loss);
    for (i, v) in start.iter_mut().enumerate() {
        *v += (v.abs() + 0.1) * if i % 2 == 0 { NUDGE } else { -NUDGE };
    }
    clamp_start(&mut start, &Some(opts.clone()));
    let again = fit_with(prob, &start, tr, opts);
    // A gain this small, or within rounding of the data, doesn't change the status.
    let size = prob.y_eff.iter().map(|y| y * y).sum::<f64>() * prob.inv_scale;
    if before - tr.best_loss > REAL_GAIN * before + f64::EPSILON * size {
        return Some(again);
    }
    tr.reason = reason;
    None
}

/// Whether a square root with a parameter inside is 0 at some data point.
fn at_root(prob: &Problem, theta: &[f64]) -> bool {
    let ops = &prob.f.0.ops;
    let (mut moves, mut outputs) = (Vec::with_capacity(ops.len()), Vec::new());
    for (i, op) in ops.iter().enumerate() {
        let mut varies = matches!(op, Op::Param(_));
        op.visit_args(|r| varies |= moves[r as usize]);
        moves.push(varies);
        if varies && matches!(op, Op::Un(Un::Sqrt, _)) {
            outputs.push(vec![i as u32]);
        }
    }
    let ops = ops.clone();
    let roots = Bound::new(Arc::new(Program { ops, outputs }), &prob.x, prob.m, prob.p);
    let mut value = vec![0.0; prob.m];
    roots.is_ok_and(|mut roots| {
        roots.eval(theta);
        (0..roots.n_outputs()).any(|k| {
            roots.output_into(k, &mut value);
            value.contains(&0.0)
        })
    })
}

/// One solve with options. A bound on a linear parameter turns variable projection off;
/// otherwise the nonlinear parameters' bounds pass through to the projected problem.
/// Transforms are mapped once here (start and bounds into optimised space); a transform on
/// a linear parameter also turns projection off, since θ(z) is then nonlinear. A step
/// limit also turns projection (and the one-solve linear route) off, so it caps every
/// parameter, linear ones included, as an ordinary LM variable.
pub(crate) fn fit_with(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
) -> Status {
    tr.size_check_every(prob.m, prob.p);
    let xf = opts.transforms.as_deref();
    // A bound on a linear parameter, or a transform on one (which makes it
    // nonlinear in the optimised variable), turns variable projection off. A step
    // limit does too, so linear parameters are capped as ordinary LM variables.
    let linear_constrained = xf.is_some_and(|t| prob.lin.iter().any(|&i| t[i].is_some()))
        || prob.lin.iter().any(|&i| {
            opts.lower
                .as_ref()
                .is_some_and(|b| b[i] != f64::NEG_INFINITY)
                || opts.upper.as_ref().is_some_and(|b| b[i] != f64::INFINITY)
        })
        || opts.step_limit.is_some();
    let Some((theta0, opts_z)) = z_space(opts, theta0) else {
        return Status::Failure("start outside a transformed parameter's domain".into());
    };
    match route(prob, linear_constrained) {
        Route::Linear => solve_linear(prob, tr),
        Route::Separable => solve_separable(prob, &theta0, tr, &opts_z),
        Route::Full => solve_maybe(
            &mut FullLsq { prob, tr },
            &DVector::from_column_slice(&theta0),
            &opts_z,
        ),
    }
}

/// A bounded fit starts inside the box: the solvers begin here and an unrecorded fit
/// returns it. Unbounded fits skip the pass.
pub(crate) fn clamp_start(theta0: &mut [f64], opts: &Option<Opts>) {
    if let Some(o) = opts {
        for (i, v) in theta0.iter_mut().enumerate() {
            let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
            *v = v.clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;

    fn problem(expr: &str, x: Vec<f64>, y: Vec<f64>) -> Problem {
        let c = compile(expr, &["x".into()], None).unwrap();
        Problem::new(&c, vec![x], y, None).unwrap()
    }

    fn run(expr: &str, x: Vec<f64>, y: Vec<f64>, p0: &[f64]) -> (Problem, Tracker, Status) {
        let mut prob = problem(expr, x, y);
        let mut tr = Tracker::new(1000.0, prob.inv_scale);
        let status = fit(&mut prob, p0, &mut tr);
        (prob, tr, status)
    }

    fn run_pinned(
        expr: &str,
        x: Vec<f64>,
        y: Vec<f64>,
        p0: &[f64],
        every: u32,
    ) -> (Tracker, Status) {
        let mut prob = problem(expr, x, y);
        let mut tr = Tracker::new(1000.0, prob.inv_scale);
        tr.pin_check_every(every);
        let status = fit(&mut prob, p0, &mut tr);
        (tr, status)
    }

    #[test]
    fn classification_separates_the_three_bins() {
        let data = || ((0..8).map(|i| i as f64).collect(), vec![1.0; 8]);
        for (expr, want) in [
            ("a*x + b", Route::Linear),
            ("a*exp(-b*x) + c", Route::Separable),
            ("exp(-b*x)*sin(c*x)", Route::Full),
        ] {
            let (x, y) = data();
            assert_eq!(route(&problem(expr, x, y), false), want, "{expr}");
        }
    }

    #[test]
    fn bounds_on_linear_parameters_disable_projection() {
        let data = || ((0..8).map(|i| i as f64).collect(), vec![1.0; 8]);
        let (x, y) = data();
        assert_eq!(route(&problem("a*x + b", x, y), true), Route::Full);
    }

    #[test]
    fn bounds_on_nonlinear_parameters_keep_projection() {
        let data = || ((0..8).map(|i| i as f64).collect(), vec![1.0; 8]);
        let (x, y) = data();
        assert_eq!(
            route(&problem("a*exp(-b*x) + c", x, y), false),
            Route::Separable
        );
    }

    #[test]
    fn pure_linear_takes_one_exact_solve() {
        let x: Vec<f64> = (0..40).map(|i| i as f64 / 39.0).collect();
        let y: Vec<f64> = x.iter().map(|t| 2.0 * t - 1.5 * t * t + 0.75).collect();
        let (_prob, tr, status) = run("a*x + b*x^2 + c", x, y, &[9.0, -9.0, 9.0]);
        assert_eq!(status, Status::Converged);
        assert_eq!(tr.nfev, 1);
        let theta = tr.best_theta.unwrap();
        for (got, want) in theta.iter().zip([2.0, -1.5, 0.75]) {
            assert!((got - want).abs() < 1e-12, "{theta:?}");
        }
        assert!(tr.best_loss < 1e-28, "{}", tr.best_loss);
    }

    /// Amortising the deadline clock must not move a fit that converges well inside
    /// its budget: checking every call, every 8th call, and the auto-sized interval
    /// all give exactly the same trajectory on both the separable and full routes.
    #[test]
    fn amortised_clock_checks_keep_the_trajectory() {
        let sep: Vec<f64> = (0..20).map(|i| i as f64 * 0.1).collect();
        let sep_y: Vec<f64> = sep.iter().map(|t| 2.0 * (-0.7 * t).exp() + 0.3).collect();
        let full: Vec<f64> = (0..30).map(|i| i as f64 * 0.1).collect();
        let full_y: Vec<f64> = full
            .iter()
            .map(|t| (-0.8 * t).exp() * (2.3 * t).sin() + 0.4)
            .collect();
        for (expr, x, y, p0) in [
            (
                "a*exp(-b*x)+c",
                sep.clone(),
                sep_y.clone(),
                vec![1.0, 0.5, 0.0],
            ),
            (
                "exp(-a*x)*sin(b*x)+c",
                full.clone(),
                full_y.clone(),
                vec![0.5, 1.5, 0.0],
            ),
        ] {
            let (base_tr, base_status) = run_pinned(expr, x.clone(), y.clone(), &p0, 1);
            assert_eq!(base_status, Status::Converged, "{expr}");
            assert!(base_tr.steps > 0, "{expr}");
            for (label, (tr, status)) in [
                ("every-8th", run_pinned(expr, x.clone(), y.clone(), &p0, 8)),
                ("auto", {
                    let (_prob, tr, status) = run(expr, x.clone(), y.clone(), &p0);
                    (tr, status)
                }),
            ] {
                assert_eq!(status, base_status, "{expr} {label}");
                assert_eq!(tr.steps, base_tr.steps, "{expr} {label}");
                assert_eq!(tr.nfev, base_tr.nfev, "{expr} {label}");
                assert_eq!(tr.best_loss, base_tr.best_loss, "{expr} {label}");
                assert_eq!(tr.best_theta, base_tr.best_theta, "{expr} {label}");
            }
        }
    }

    #[test]
    fn rank_deficient_linear_keeps_the_minimum_norm_solution() {
        let k = 10;
        let x: Vec<f64> = (1..=20).map(f64::from).collect();
        let terms: Vec<String> = (1..=k).map(|j| format!("{j}*p{j}")).collect();
        let expr = format!("x*({})", terms.join(" + "));
        let (_prob, tr, status) = run(&expr, x.clone(), vec![1.0; 20], &vec![1.0; k]);
        assert_eq!(status, Status::Converged);
        assert_eq!(tr.nfev, 1);
        let (ss, sum) = (x.iter().map(|v| v * v).sum::<f64>(), x.iter().sum::<f64>());
        let js: f64 = (1..=k).map(|j| (j * j) as f64).sum();
        let theta = tr.best_theta.unwrap();
        for (j, got) in theta.iter().enumerate() {
            let want = (j as f64 + 1.0) * sum / ss / js;
            assert!((got - want).abs() < 1e-12, "{theta:?}");
        }
        let want = (20.0 - sum * sum / ss) / 20.0;
        assert!((tr.best_loss - want).abs() < 1e-12);
    }

    #[test]
    fn a_square_root_of_zero_does_not_end_the_fit() {
        let x: Vec<f64> = (0..50).map(|i| f64::from(i) * 0.2).collect();
        let y = |truth: fn(f64) -> f64| x.iter().map(|&x| truth(x)).collect::<Vec<_>>();
        for (expr, y, p0) in [
            (
                "a*sqrt(b*x) + c",
                y(|x| 2.0 * (1.5 * x).sqrt() + 0.7),
                [1.0; 3],
            ),
            (
                "a*sqrt(max(x - c, 0)) + b",
                y(|x| 2.0 * (x - 3.05).max(0.0).sqrt() + 0.1),
                [1.5, 2.9, 0.0],
            ),
            (
                "a*sqrt(b*x*x + c*x)",
                y(|x| 2.0 * (0.5 * x * x + 1.5 * x).sqrt()),
                [1.0; 3],
            ),
        ] {
            let (_, tr, status) = run(expr, x.clone(), y, &p0);
            assert_eq!(status, Status::Converged, "{expr}");
            assert!(tr.best_loss < 1e-20, "{expr}: {}", tr.best_loss);
        }
    }

    #[test]
    fn a_fit_stuck_at_a_square_root_of_zero_starts_again_nearby() {
        let x: Vec<f64> = (0..=50).map(|i| f64::from(i) * 0.1).collect();
        let y = |truth: fn(f64) -> f64| x.iter().map(|&x| truth(x)).collect::<Vec<_>>();
        let line = |x: f64| 3.0 * x.sqrt() + 0.7;
        let curve = |x: f64| x * (2.25 + 0.16 * x * x).sqrt() + 0.2;
        for (expr, y, p0, solved) in [
            // Zero is a kink, not a minimum.
            ("a*sqrt(b*b*x) + c", y(line), [1.0, 0.0, 0.0], true),
            ("sqrt((a*x)^2 + (b*x*x)^2) + c", y(curve), [0.0; 3], true),
            // Right at the first solve: stays converged.
            ("a*sqrt(b*x) + c", y(line), [1.0; 3], true),
            // A real minimum short of the best answer: also stays converged.
            (
                "a*sqrt(max(x - c, 0)) + b",
                y(line),
                [1.0, 4.95, 0.0],
                false,
            ),
        ] {
            let (_, tr, status) = run(expr, x.clone(), y, &p0);
            assert_eq!(status, Status::Converged, "{expr}");
            assert_eq!(tr.best_loss < 1e-20, solved, "{expr}: {}", tr.best_loss);
        }
        // Running out of evaluations in the restart doesn't undo a right answer.
        for limit in 1..40 {
            let end = |solve: fn(&mut Problem, &[f64], &mut Tracker, &Opts) -> Status| {
                let mut prob = problem("a*sqrt(b*x) + c", x.clone(), y(line));
                let mut tr = Tracker::new(1000.0, prob.inv_scale);
                tr.max_nfev = Some(limit);
                solve(&mut prob, &[1.0; 3], &mut tr, &Opts::default())
            };
            assert_eq!(end(fit_checked), end(fit_with), "{limit}");
        }
    }
}
