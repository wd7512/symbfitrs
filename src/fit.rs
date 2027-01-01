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

use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::solvers::full::{solve_maybe, z_space, FullLsq};
use crate::solvers::varpro::{route, solve_linear, solve_separable, Route};
use crate::solvers::Status;
use crate::tracker::Tracker;

/// Fit `prob` from `theta0` under `tr`'s deadline.
pub fn fit(prob: &mut Problem, theta0: &[f64], tr: &mut Tracker) -> Status {
    crate::parts::fit_true(prob, theta0, tr, &Opts::default())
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
    // The size test comes first: a smaller fit runs none of the sparse code.
    if prob.p >= crate::sparse::MIN_P {
        if let Some(status) = crate::sparse::fit(prob, &theta0, tr, &opts_z) {
            return status;
        }
    }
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
pub(crate) fn clamp_start(theta0: &mut [f64], opts: Option<&Opts>) {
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
    use crate::finish::fit_checked;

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
    fn a_lower_loss_beside_a_square_root_answer_is_not_converged() {
        let x: Vec<f64> = (0..=50).map(|i| f64::from(i) * 0.1).collect();
        let y = |truth: fn(f64) -> f64| x.iter().map(|&x| truth(x)).collect::<Vec<_>>();
        let line = |x: f64| 3.0 * x.sqrt() + 0.7;
        let late = |x: f64| 3.0 * (x - 2.05).max(0.0).sqrt() + 0.7;
        let noisy = |x: f64| 3.0 * (x - 2.05).max(0.0).sqrt() + 0.7 + 0.02 * (37.0 * x).sin();
        let flat = |x: f64| 3.0 * (x * x).sqrt() + 0.7;
        for (expr, y, p0, want) in [
            // Zero is a kink, not a minimum: carries on to the answer.
            (
                "a*sqrt(b*b*x) + c",
                y(line),
                [1.0, 0.0, 0.0],
                Status::Converged,
            ),
            // Stuck at a bend, with no parameter at 0: carries on.
            (
                "a*sqrt(max(x - c, 0)) + b",
                y(late),
                [3.0, 1.2, 0.0],
                Status::Converged,
            ),
            // Right answers stay converged: exact, noisy, and with a parameter that is truly 0.
            ("a*sqrt(b*x) + c", y(line), [1.0; 3], Status::Converged),
            (
                "a*sqrt(max(x - c, 0)) + b",
                y(noisy),
                [3.0, 1.83, 0.7],
                Status::Converged,
            ),
            (
                "a*sqrt(x*x + c*c) + b",
                y(flat),
                [1.0, 1.0, 0.0],
                Status::Converged,
            ),
        ] {
            let (_, tr, status) = run(expr, x.clone(), y, &p0);
            assert_eq!(status, want, "{expr} {p0:?}");
            assert!(tr.best_loss < 1e-3, "{expr}: {}", tr.best_loss);
        }
        // Still beside a lower loss after carrying on: an honest "stalled".
        let two = |x: f64| (2.0 * x).sqrt() + 1.5 * (x - 3.0).max(0.0).sqrt();
        let model = "a*sqrt(b*x) + c*sqrt(max(x - d, 0))";
        let p0 = [1.0, 2.6, 1.4, 2.3];
        assert_eq!(run(model, x.clone(), y(two), &p0).2, Status::Stalled);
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
    fn small_linear_terms_are_kept_and_dependent_ones_are_not() {
        let fit = |expr: &str, x: &[f64], y: &dyn Fn(f64) -> f64| {
            let y = x.iter().map(|&x| y(x)).collect();
            let (_, tr, status) = run(expr, x.to_vec(), y, &[1.0; 2]);
            assert_eq!(status, Status::Converged, "{expr}");
            tr.best_theta.unwrap()
        };
        // Unix timestamps: the intercept is 1e9 times smaller than the slope's term.
        let seconds: Vec<f64> = (0..100).map(|i| 1.7e9 + 60.0 * f64::from(i)).collect();
        let theta = fit("a*x + b", &seconds, &|x| 0.002 * x - 3.4e6);
        assert!((theta[0] / 0.002 - 1.0).abs() < 1e-6, "{theta:?}");
        assert!((theta[1] / -3.4e6 - 1.0).abs() < 1e-6, "{theta:?}");
        // Zero everywhere on the data: nothing to scale.
        let far: Vec<f64> = (0..5).map(|i| 100.0 + 25.0 * f64::from(i)).collect();
        let theta = fit("a*exp(-(x - 40)^2) + b", &far, &|_| 1.0);
        assert_eq!(theta[0], 0.0);
        // Dependent at any scale and already exact: keep the smallest parameters.
        let x: Vec<f64> = (0..50).map(f64::from).collect();
        let theta = fit("a*x + b*(1e5*x)", &x, &|x| 5e5 * x);
        assert!(
            (theta[1] - 5.0).abs() < 1e-6 && theta[0].abs() < 1e-3,
            "{theta:?}"
        );
    }

    #[test]
    fn small_valued_data_is_fitted_to_the_same_relative_accuracy() {
        let x: Vec<f64> = (0..50).map(|i| f64::from(i) * 0.1).collect();
        for scale in [1e-150, 1e-28, 1e-17, 1.0, 1e17, 1e150] {
            let y = x.iter().map(|t| scale * (2.0 * (-0.7 * t).exp() + 0.3));
            let p0 = [scale, 0.1, 0.0];
            let (_, tr, status) = run("a*exp(-b*x) + c", x.clone(), y.collect(), &p0);
            let theta = tr.best_theta.unwrap();
            assert_eq!(status, Status::Converged, "{scale}");
            assert!((theta[1] - 0.7).abs() < 1e-9, "{scale}: {theta:?}");
        }
        // From a bound where the model is flat, or from far larger parameters.
        let model = "a/(1 + b*x) + c";
        for scale in [1e-9, 1e-12, 1e-20] {
            let y = x.iter().map(|t| scale * (3.0 / (1.0 + 2.0 * t) + 0.5));
            for p0 in [[0.0, 1.0, 0.0], [0.0; 3], [2.0, 4.0, 3.0]] {
                let mut prob = problem(model, x.clone(), y.clone().collect());
                let mut tr = Tracker::new(1000.0, prob.inv_scale);
                let (lower, upper) = (Some(vec![0.0; 3]), Some(vec![50.0; 3]));
                let opts = Opts {
                    lower,
                    upper,
                    ..Opts::default()
                };
                let status = fit_checked(&mut prob, &p0, &mut tr, &opts);
                assert_eq!(status, Status::Converged, "{scale} {p0:?}");
                let loss = tr.best_loss / (scale * scale);
                assert!(loss < 1e-16, "{scale} {p0:?}: {loss}");
            }
        }
        // The right answer, where the square root has no slope to carry on with.
        let model = "a*sqrt(max(r*r - (x - c)^2, 0)) + b";
        let y = |t: &f64| 1e-9 * (0.2 + (4.0 - (t - 0.5).powi(2)).max(0.0).sqrt());
        let p0 = [1e-9, 1.9, 0.5, 0.0];
        let (_, tr, status) = run(model, x.clone(), x.iter().map(y).collect(), &p0);
        assert_eq!(status, Status::Converged);
        assert!(tr.best_loss < 1e-40, "{}", tr.best_loss);
        // All zeros has no size to scale by, so it stops where other data would.
        let (_, tr, _) = run("exp(-b*x)", x.clone(), vec![0.0; 50], &[1.0]);
        assert!(tr.nfev < 200, "{}", tr.nfev);
    }

    #[test]
    fn jumps_keep_the_linear_answer_when_it_is_right_and_the_start_when_it_is_not() {
        let x: Vec<f64> = (0..81).map(|i| f64::from(i) * 0.1 - 4.0).collect();
        for (expr, truth, p0) in [
            // No data point crosses a jump, or the position is 0: the linear reading solves these.
            ("wrap(c*x)", vec![0.5], vec![1.0]),
            ("wrap(c*x + d)", vec![0.4, 0.6], vec![1.0, 1.0]),
            ("a*sign(x - c) + b", vec![1.5, 0.0, 0.2], vec![1.0; 3]),
            ("a*step(x - c) + b", vec![2.0, 0.0, 1.0], vec![1.0; 3]),
            ("a*step(c) + b*x", vec![2.0, 0.5, 0.5], vec![1.0, -2.0, 1.0]),
            (
                "a*exp(-k*x) + wrap(c*x)",
                vec![0.1, 0.3, 0.5],
                vec![1.0, 0.2, 1.0],
            ),
            // The data cross the jumps: only the real model solves these.
            ("wrap(c*x)", vec![2.3], vec![2.3]),
            // Small data, whose fit carries on after the jumps are checked.
            ("wrap(c*x)*1e-14", vec![2.3], vec![2.25]),
            (
                "a*step(x - c) + b",
                vec![2.0, 0.7, 1.0],
                vec![1.0, 0.7, 1.0],
            ),
            ("a*sign(c*x) + b*x", vec![-2.0, 2.0, 1.0], vec![1.0; 3]),
        ] {
            let mut y = vec![0.0; 81];
            let y2 = problem(expr, x.clone(), y.clone()).residual(&truth, &mut y) / 81.0;
            let (mut prob, tr, status) = run(expr, x.clone(), y, &p0);
            assert_eq!(status, Status::Converged, "{expr}");
            let sse = prob.residual(&tr.best_theta.unwrap(), &mut [0.0; 81]);
            assert!(prob.loss(sse) < 1e-20 * y2, "{expr}: {}", prob.loss(sse));
            assert!((prob.loss(sse) - tr.best_loss).abs() < 1e-20 * y2, "{expr}");
        }
    }

    #[test]
    fn tiny_data_is_finished_before_its_jumps_are_checked() {
        let x: Vec<f64> = (0..51).map(|i| f64::from(i) * 0.1).collect();
        let y = |x: &f64| 1e-20 * (2.0 * (x - 2.05).abs().sqrt() + (x - 3.05).signum());
        let y = x.iter().map(y).collect();
        let model = "a*sqrt(abs(x - c)) + b*sign(x - d)";
        let (_, tr, _) = run(model, x, y, &[2.2, 0.5, 2.1, 0.3]);
        assert!(tr.best_loss < 0.6e-40, "{}", tr.best_loss);
    }

    #[test]
    fn a_large_baseline_does_not_hide_a_wrong_jump_and_a_limit_keeps_a_right_answer() {
        let x: Vec<f64> = (0..81).map(|i| f64::from(i) * 0.1 - 4.0).collect();
        for baseline in [0.0, 10.0, 1e6] {
            let y: Vec<f64> = x
                .iter()
                .map(|x| crate::special::wrap(2.3 * x) + baseline)
                .collect();
            let (_, tr, _) = run("wrap(c*x) + b", x.clone(), y, &[2.2, 1.0]);
            assert!((tr.best_theta.unwrap()[0] - 2.3).abs() < 1e-9, "{baseline}");
        }
        // The first answer is as good as any here, so a limit reached later is not its status.
        let x: Vec<f64> = x.iter().map(|x| x + 0.05).collect();
        let y: Vec<f64> = (0..81).map(|i| f64::from(i * 37 % 17)).collect();
        for max_nfev in [2, 5, 1000] {
            let mut prob = problem("a*step(x - c) + b", x.clone(), y.clone());
            let mut tr = Tracker::new(1000.0, prob.inv_scale);
            tr.max_nfev = Some(max_nfev);
            let status = fit(&mut prob, &[1.0, 0.0, 1.0], &mut tr);
            assert_eq!(status, Status::Converged, "{max_nfev}");
        }
    }

    fn run_checked(expr: &str, x: Vec<f64>, y: Vec<f64>, p0: &[f64]) -> Status {
        let mut prob = problem(expr, x, y);
        let mut tr = Tracker::new(1000.0, prob.inv_scale);
        fit_checked(&mut prob, p0, &mut tr, &Opts::default())
    }

    #[test]
    fn a_parameter_that_changes_nothing_beside_a_square_root_is_not_converged() {
        let x: Vec<f64> = (0..51).map(|i| i as f64 / 10.0).collect();
        let y: Vec<f64> = x.iter().map(|x| 3.0 * x.sqrt() + 0.7).collect();
        // At b = 0 neither a nor a small move of b changes a prediction, but 1% either side does:
        // the fit carries on from there to the right answer.
        let status = run_checked("a*sqrt(b*b*x) + c", x, y, &[1.0, 0.0, 0.0]);
        assert_eq!(status, Status::Converged);
    }

    #[test]
    fn an_exact_answer_with_an_unused_part_stays_converged() {
        let x: Vec<f64> = (0..60).map(|i| i as f64 / 7.375).collect();
        // c is past the data, so it changes no prediction, but the answer is right.
        let y: Vec<f64> = x.iter().map(|x| 2.0 * x.sqrt() + 1.0).collect();
        let status = run_checked("a*sqrt(min(x, c)) + b", x, y, &[1.0, 20.0, 0.0]);
        assert_eq!(status, Status::Converged);
    }

    #[test]
    fn a_step_position_between_two_points_stays_converged() {
        let x: Vec<f64> = (0..21).map(|i| i as f64 / 2.0).collect();
        // Moving c by 1% crosses no point, as it can't in a right fit of a step.
        let y: Vec<f64> = (x.iter().enumerate())
            .map(|(i, x)| {
                2.0 * x.sqrt() + if *x > 4.23 { 3.0 } else { 0.0 } + 0.05 * (i as f64).sin()
            })
            .collect();
        let status = run_checked(
            "a*sqrt(x) + b*step(x - c) + d",
            x,
            y,
            &[2.0, 3.0, 4.23, 0.0],
        );
        assert_eq!(status, Status::Converged);
    }
}
