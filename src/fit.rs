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

use nalgebra::{DMatrix, DVector, DVectorView};

use crate::linalg::linear_fit;
use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::solvers::full::{solve_maybe, z_space, FullLsq};
use crate::solvers::varpro::VarPro;
use crate::solvers::Status;
use crate::tracker::{Stop, Tracker};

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
    fit_with(prob, theta0, tr, &Opts::default())
}

/// `fit` with solver options. A bound on a linear parameter turns variable projection off;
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
    let target_sse = DVectorView::from_slice(&prob.y_eff, prob.m).norm_squared();
    if target_sse > 0.0 {
        tr.target_sse = target_sse.min(f64::MAX);
    }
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

/// One projected solve with α = Φ⁺(y − c); the left basis is not needed.
fn solve_linear(prob: &mut Problem, tr: &mut Tracker) -> Status {
    if tr.max_nfev.is_some_and(|m| tr.nfev >= m) {
        return Status::Limit("max_nfev");
    }
    let solved = tr.timed(|| {
        let (m, k) = (prob.m, prob.lin.len());
        let mut theta = vec![0.0; prob.p];
        let mut target = DVector::zeros(m);
        let mut phi = DMatrix::zeros(m, k);
        prob.separable_target(&theta, target.as_mut_slice(), &mut phi);
        let mut residual = DVector::zeros(m);
        let alpha = linear_fit(&phi, &target, &mut residual)?;
        for (&i, &a) in prob.lin.iter().zip(alpha.iter()) {
            theta[i] = a;
        }
        let sse = residual.norm_squared();
        sse.is_finite().then_some((theta, sse))
    });
    match solved {
        Ok(Some((theta, sse))) => {
            tr.record(&theta, sse);
            tr.converged("linear")
        }
        Ok(None) => {
            tr.n_nonfinite += 1;
            Status::Failure("non-finite linear solve".into())
        }
        Err(Stop::Deadline) => Status::Deadline,
    }
}

/// VarPro on the nonlinear block, handing rank-deficient cases to full LM.
fn solve_separable(prob: &mut Problem, theta0: &[f64], tr: &mut Tracker, opts: &Opts) -> Status {
    fn pick<T: Copy>(values: &Option<Vec<T>>, indices: &[usize]) -> Option<Vec<T>> {
        values
            .as_ref()
            .map(|v| indices.iter().map(|&i| v[i]).collect())
    }
    let mut vp_opts = opts.clone();
    vp_opts.lower = pick(&opts.lower, &prob.nonlin);
    vp_opts.upper = pick(&opts.upper, &prob.nonlin);
    vp_opts.transforms = pick(&opts.transforms, &prob.nonlin);
    let mut vp = VarPro::new(prob, tr);
    let beta0 = vp.beta_of(theta0);
    let status = solve_maybe(&mut vp, &beta0, &vp_opts);
    if !matches!(status, Status::Converged | Status::Stalled) || !vp.zero_rank() {
        return status;
    }
    let (prob, tr) = (vp.prob, vp.tr);
    solve_maybe(
        &mut FullLsq { prob, tr },
        &DVector::from_column_slice(theta0),
        opts,
    )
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
    }

    #[test]
    fn stuck_and_flat_stops_are_stalled_not_converged() {
        let x: Vec<f64> = (0..=120).map(|i| 1.0 + f64::from(i) / 12.0).collect();
        let fit = |expr, truth: fn(f64) -> f64, p0: &[f64]| {
            let y = x.iter().map(|&t| truth(t)).collect();
            run(expr, x.clone(), y, p0).2
        };
        // The kink at b stops every step, far from the exact answer.
        let kink = |t: f64| (t - 4.3).abs() + 2.0;
        assert_eq!(
            fit("a*abs(x-b) + c", kink, &[1.1, -1.5, 5.9]),
            Status::Stalled
        );
        assert_eq!(
            fit("a*abs(x-b) + c", kink, &[1.0, 4.3, 2.0]),
            Status::Converged
        );
        // Every derivative underflows to zero.
        let decay = |t: f64| 2.0 * (-0.7 * t).exp();
        assert_eq!(fit("a*exp(-b*x)", decay, &[1.0, 1000.0]), Status::Stalled);
    }

    #[test]
    fn a_fixed_parameter_without_effect_still_converges() {
        let x: Vec<f64> = (0..20).map(f64::from).collect();
        let y = x.iter().map(|&t| if t >= 5.0 { t } else { 1.0 }).collect();
        let mut prob = problem("a*step(x-c) + b", x, y);
        let mut tr = Tracker::new(1000.0, prob.inv_scale);
        let opts = Opts {
            lower: Some(vec![f64::NEG_INFINITY, 4.0, f64::NEG_INFINITY]),
            upper: Some(vec![f64::INFINITY, 4.0, f64::INFINITY]),
            ..Opts::default()
        };
        let status = fit_with(&mut prob, &[1.0, 4.0, 1.0], &mut tr, &opts);
        assert_eq!(status, Status::Converged);
    }
}
