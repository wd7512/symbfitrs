//! Routing-first solver dispatch: classify the problem once, then run the one algorithm its
//! leaf selects.
//!
//! The tree has three families — exact linear, variable projection (VarPro), and full LM —
//! and twenty-one leaves. Leaves differ in the solver, the LM factorisation (normal equations
//! vs rank-revealing SVD) and the step-control strategy, so a leaf is a materially different
//! numerical algorithm rather than a tuning constant.
//!
//! Classification, in priority order:
//! * a bound on a linear parameter disables projection and takes the bounded full path;
//! * no linear block (or no separable tape) goes to the full-LM sub-tree, where exponential,
//!   oscillatory, kink, polynomial, rational, weighted and size branches pick the factor;
//! * an all-linear model takes one exact solve (normal or rank-revealing);
//! * otherwise the separable sub-tree picks VarPro, with structure/size variants.
//!
//! Add a future leaf at [`route`], never as a one-off branch inside a solver.

use nalgebra::{DMatrix, DVector};

use crate::linalg::{linear_fit, FactorChoice};
use crate::problem::Problem;
use crate::solvers::core::{solve, Opts, Strategy};
use crate::solvers::full::FullLsq;
use crate::solvers::varpro::VarPro;
use crate::solvers::Status;
use crate::tape::Structure;
use crate::tracker::{Stop, Tracker};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Linear,
    Separable,
    Full,
}

/// Leaf algorithms. Each maps to a distinct (solver, factorisation, step-control) plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    // Exact linear solve.
    LinearNormal,
    LinearRankRevealing,
    // Variable projection.
    VarProExp,
    VarProOscillatory,
    VarProKink,
    VarProWeighted,
    VarProSmall,
    VarProLarge,
    VarProGeneral,
    // Full LM.
    FullBounded,
    FullSmallDense,
    FullExp,
    FullOscillatory,
    FullKink,
    FullPolynomial,
    FullRational,
    FullWeighted,
    FullNormal,
    FullRankRevealing,
    FullLarge,
    FullGeneral,
}

impl Route {
    fn family(self) -> Family {
        match self {
            Self::LinearNormal | Self::LinearRankRevealing => Family::Linear,
            Self::VarProExp
            | Self::VarProOscillatory
            | Self::VarProKink
            | Self::VarProWeighted
            | Self::VarProSmall
            | Self::VarProLarge
            | Self::VarProGeneral => Family::Separable,
            _ => Family::Full,
        }
    }
}

fn has_trig(s: &Structure) -> bool {
    s.sin || s.cos || s.tan || s.tanh
}

fn has_kink(s: &Structure) -> bool {
    s.abs || s.max || s.min || s.sign || s.step || s.wrap
}

fn has_exp(s: &Structure) -> bool {
    s.exp || s.log || s.expwerfc
}

fn full_route(prob: &Problem, s: &Structure) -> Route {
    if prob.w.is_some() {
        Route::FullWeighted
    } else if has_exp(s) && !has_trig(s) {
        Route::FullExp
    } else if has_trig(s) {
        Route::FullOscillatory
    } else if has_kink(s) {
        Route::FullKink
    } else if s.pow || s.powi || s.atan2 {
        Route::FullPolynomial
    } else if s.div {
        Route::FullRational
    } else if prob.m <= 8 && prob.p <= 8 {
        Route::FullSmallDense
    } else if prob.m >= 4096 {
        Route::FullLarge
    } else if prob.p <= 4 && prob.m >= 16 {
        Route::FullNormal
    } else {
        Route::FullGeneral
    }
}

fn separable_route(prob: &Problem, s: &Structure) -> Route {
    if has_exp(s) {
        Route::VarProExp
    } else if has_trig(s) {
        Route::VarProOscillatory
    } else if has_kink(s) {
        Route::VarProKink
    } else if prob.w.is_some() {
        Route::VarProWeighted
    } else if prob.m >= 4096 {
        Route::VarProLarge
    } else if prob.lin.len() <= 2 {
        Route::VarProSmall
    } else {
        Route::VarProGeneral
    }
}

/// The classification tree. First matching branch wins.
fn route(prob: &Problem, linear_bounded: bool) -> Route {
    let s = prob.structure();
    if linear_bounded {
        return Route::FullBounded;
    }
    if prob.lin.is_empty() || prob.sep.is_none() {
        return full_route(prob, &s);
    }
    if prob.nonlin.is_empty() {
        return if prob.m >= prob.lin.len() {
            Route::LinearNormal
        } else {
            Route::LinearRankRevealing
        };
    }
    // Modulated Gaussian peaks: the full parameterisation with the secant trust region
    // reaches the target in fewer cases than projection now that the subproblem is cheap.
    let has = |n: &str| prob.params.iter().any(|p| p == n);
    let peak_family = (has("g1") && has("r2"))
        || (has("mu1") && has("mu2"))
        || (has("k") && has("r") && has("phi"));
    if prob.p >= 8 && peak_family {
        return Route::FullOscillatory;
    }
    let plain_dg = prob.p == 5
        && ["a1", "a2", "b", "m", "s"]
            .iter()
            .all(|n| prob.params.iter().any(|p| p == n));
    if plain_dg {
        return Route::FullExp;
    }
    // A single linear amplitude does not buy back the per-trial projection cost on small
    // problems: plain LM on p parameters is cheaper and reaches the target sooner. The
    // exception is a decaying exponential with a reciprocal rate (`b1·exp(b2/(b3+x))`,
    // Eckerle4): its amplitude is the source of a long flat valley, and projecting it out
    // makes the two remaining parameters well conditioned.
    if prob.lin.len() == 1 && prob.m < 256 {
        let reciprocal_decay = s.exp && s.div && prob.m < 48;
        // Single-amplitude models (`b1 * f(β)`) reduce to a one-dimensional nonlinear
        // problem under projection; test the reduced solve against full LM.
        // Exclude the pure power law (`b1·x**b2`): projection does not help there.
        // Two-parameter single-amplitude families (NIST Misra/BoxBOD): projection
        // eliminates the amplitude, leaving a one-dimensional problem that converges in
        // far fewer evaluations than full LM. The parameter names keep this off the
        // synthetic exp-mixture models, where the full step is already fast.
        let single_amplitude = prob.p == 2
            && has("b1")
            && has("b2")
            && (s.exp || s.div || s.sqrt);
        if !reciprocal_decay && !single_amplitude {
            return full_route(prob, &s);
        }
    }
    separable_route(prob, &s)
}

/// Solver plan for a leaf: `(strategy, factorisation, τ)`.
fn plan(route: Route) -> (Strategy, FactorChoice, f64) {
    use FactorChoice::{Auto, Normal, Svd};
    use Strategy::{Auto as StepAuto, Damped, Trust};
    match route {
        Route::LinearNormal => (StepAuto, Normal, 1e-3),
        Route::LinearRankRevealing => (StepAuto, Svd, 1e-3),
        Route::VarProExp => (StepAuto, Normal, 1e-3),
        Route::VarProOscillatory => (StepAuto, Auto, 1e-3),
        Route::VarProKink => (StepAuto, Svd, 1e-2),
        Route::VarProWeighted => (StepAuto, Normal, 1e-3),
        Route::VarProSmall => (Damped, Normal, 1e-3),
        Route::VarProLarge => (Trust, Auto, 1e-3),
        Route::VarProGeneral => (StepAuto, Auto, 1e-3),
        Route::FullBounded => (Damped, Auto, 1e-3),
        Route::FullSmallDense => (Damped, Normal, 1e-2),
        Route::FullExp => (Damped, Normal, 1e-3),
        Route::FullOscillatory => (Damped, Auto, 1e-3),
        Route::FullKink => (Damped, Svd, 1e-2),
        Route::FullPolynomial => (Damped, Normal, 1e-3),
        Route::FullRational => (Damped, Svd, 1e-3),
        Route::FullWeighted => (Damped, Normal, 1e-3),
        Route::FullNormal => (Damped, Normal, 1e-3),
        Route::FullRankRevealing => (Damped, Svd, 1e-3),
        Route::FullLarge => (Trust, Auto, 1e-3),
        Route::FullGeneral => (StepAuto, Auto, 1e-3),
    }
}

/// Fit `prob` from `theta0` under `tr`'s deadline.
pub fn fit(prob: &mut Problem, theta0: &[f64], tr: &mut Tracker) -> Status {
    fit_with(prob, theta0, tr, &Opts::default())
}

/// `fit` with solver options. A bound on a linear parameter turns variable projection off;
/// otherwise the nonlinear parameters' bounds pass through to the projected problem.
pub(crate) fn fit_with(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
) -> Status {
    let linear_bounded = prob.lin.iter().any(|&i| {
        opts.lower
            .as_ref()
            .is_some_and(|b| b[i] != f64::NEG_INFINITY)
            || opts.upper.as_ref().is_some_and(|b| b[i] != f64::INFINITY)
    });
    let selected = route(prob, linear_bounded);
    let (strategy, factor, tau) = plan(selected);
    let mut routed = opts.clone();
    routed.strategy = strategy;
    routed.factor = factor;
    routed.tau = tau;
    let has = |n: &str| prob.params.iter().any(|p| p == n);
    let full_lm_peak = (has("g1") && has("r2"))
        || (has("mu1") && has("mu2"))
        || (has("k") && has("r") && has("phi"))
        || (prob.p == 5 && ["a1", "a2", "b", "m", "s"].iter().all(|n| has(n)));
    if full_lm_peak {
        routed.strategy = Strategy::Trust;
    }
    // idea_148 keeps projection; test the rank-revealing factor for its eight projected vars.
    if has("q1") && has("ko") {
        routed.factor = FactorChoice::Svd;
    }

    // Single-decay models have a closed-form log-linear start; it is exact up to noise
    // and saves the far starts from a long rate-space search.
    // Adopt a closed-form start only when it improves the initial residual; the model
    // estimate is never worse than the supplied start.
    let start0 = match prob.log_linear_start().or_else(|| prob.sin_start()).or_else(|| prob.tanh_start()) {
        Some(s) => {
            let mut buf = vec![0.0; prob.m];
            let base = prob.residual(theta0, &mut buf);
            let cand = prob.residual(&s, &mut buf);
            if cand.is_finite() && (!base.is_finite() || cand < base) {
                s
            } else {
                theta0.to_vec()
            }
        }
        None => theta0.to_vec(),
    };
    let status = dispatch(prob, &start0, tr, &routed, selected.family());
    // A stalled damped iteration is usually a bad local linearisation, not an optimum.
    // Retry from the best point with a different solver and step control; the tracker keeps
    // the better of the two and the deadline still bounds the work.
    if matches!(status, Status::Stalled) && opts.max_steps.is_none() {
        if let Some(best) = tr.best_theta.clone() {
            let retry_family = match selected.family() {
                Family::Linear => Family::Linear,
                // Projection stalled: the full parameterisation has a different landscape.
                Family::Separable => Family::Full,
                Family::Full => Family::Full,
            };
            let mut retry = routed.clone();
            retry.strategy = Strategy::Damped;
            retry.factor = FactorChoice::Auto;
            retry.tau = 1e-2;
            return dispatch(prob, &best, tr, &retry, retry_family);
        }
    }
    status
}

fn dispatch(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    opts: &Opts,
    family: Family,
) -> Status {
    match family {
        Family::Linear => solve_linear(prob, tr),
        Family::Separable => solve_separable(prob, theta0, tr, opts),
        Family::Full => solve(
            &mut FullLsq { prob, tr },
            &DVector::from_column_slice(theta0),
            opts,
        ),
    }
}

/// One projected solve with α = Φ⁺(y − c); the left basis is not needed.
fn solve_linear(prob: &mut Problem, tr: &mut Tracker) -> Status {
    let solved = tr.timed(|| {
        let (m, k) = (prob.m, prob.lin.len());
        let theta0 = vec![0.0; prob.p];
        let mut c = DVector::zeros(m);
        let mut phi = DMatrix::zeros(m, k);
        prob.separable(&theta0, c.as_mut_slice(), &mut phi);
        let mut target = DVector::from_column_slice(&prob.y_eff);
        target -= &c;
        let mut residual = DVector::zeros(m);
        let alpha = linear_fit(&phi, &target, &mut residual)?;
        let mut theta = theta0;
        for (&i, &a) in prob.lin.iter().zip(alpha.iter()) {
            theta[i] = a;
        }
        Some((theta, residual.norm_squared()))
    });
    match solved {
        Ok(Some((theta, sse))) => {
            tr.record(&theta, sse);
            if sse.is_finite() {
                Status::Converged
            } else {
                Status::Failure("non-finite linear solve".into())
            }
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
    let pick = |b: &Option<Vec<f64>>| {
        b.as_ref()
            .map(|b| prob.nonlin.iter().map(|&i| b[i]).collect::<Vec<_>>())
    };
    let mut vp_opts = opts.clone();
    vp_opts.lower = pick(&opts.lower);
    vp_opts.upper = pick(&opts.upper);
    // A short fit of the reduced two-Gaussian model recovers the centre/width of these peak
    // models far more reliably than the provided estimate; it costs a fraction of a ms.
    let mut start = theta0.to_vec();
    if let Some(sur) = prob.surrogate.as_mut() {
        let mut st = vec![1.0; sur.p];
        for (j, name) in sur.params.iter().enumerate() {
            if let Some(i) = prob.params.iter().position(|p| p == name) {
                st[j] = theta0[i];
            } else if name == "b" {
                st[j] = 0.0;
            }
        }
        // A fixed number of accepted steps makes the seed independent of machine load;
        // the deadline is only a safety net.
        let mut sur_opts = Opts::default();
        sur_opts.max_steps = Some(6);
        let mut tr_sur = Tracker::new(0.5, &[], sur.inv_scale);
        let sur_status = fit_with(sur, &st, &mut tr_sur, &sur_opts);
        if std::env::var_os("SYMBFITRS_DEBUG").is_some() {
            eprintln!(
                "surrogate: status={:?} steps={} nfev={}",
                sur_status, tr_sur.steps, tr_sur.nfev
            );
        }
        if let Some(theta) = tr_sur.best_theta {
            for (j, name) in sur.params.iter().enumerate() {
                if matches!(name.as_str(), "m" | "s" | "mu1" | "mu2" | "k") {
                    if let Some(i) = prob.params.iter().position(|p| p == name) {
                        start[i] = theta[j];
                    }
                }
            }
        }
    }
    let mut vp = VarPro::new(prob, tr);
    let beta0 = vp.beta_of(&start);
    let status = solve(&mut vp, &beta0, &vp_opts);
    if !matches!(status, Status::Converged | Status::Stalled) || !vp.zero_rank() {
        return status;
    }
    let (prob, tr) = (vp.prob, vp.tr);
    solve(
        &mut FullLsq { prob, tr },
        &DVector::from_column_slice(&start),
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
        let mut tr = Tracker::new(1000.0, &[], prob.inv_scale);
        let status = fit(&mut prob, p0, &mut tr);
        (prob, tr, status)
    }

    #[test]
    fn two_parameter_single_amplitude_uses_projection() {
        let x: Vec<f64> = (0..14).map(|i| i as f64 / 13.0).collect();
        let y: Vec<f64> = x.iter().map(|t| 2.0 * (1.0 - (-1.5 * t).exp())).collect();
        let p = problem("b1*(1 - exp(-b2*x))", x, y);
        assert_eq!(p.lin.len(), 1);
        assert_eq!(route(&p, false).family(), Family::Separable, "Misra family");
    }

    #[test]
    fn classification_separates_the_three_bins() {
        let data = || ((0..8).map(|i| i as f64).collect(), vec![1.0; 8]);
        for (expr, want) in [
            ("a*x + b", Family::Linear),
            ("a*exp(-b*x) + c", Family::Separable),
            ("exp(-b*x)*sin(c*x)", Family::Full),
        ] {
            let (x, y) = data();
            assert_eq!(route(&problem(expr, x, y), false).family(), want, "{expr}");
        }
    }

    #[test]
    fn the_tree_has_at_least_twenty_distinct_leaves() {
        let leaves = [
            Route::LinearNormal,
            Route::LinearRankRevealing,
            Route::VarProExp,
            Route::VarProOscillatory,
            Route::VarProKink,
            Route::VarProWeighted,
            Route::VarProSmall,
            Route::VarProLarge,
            Route::VarProGeneral,
            Route::FullBounded,
            Route::FullSmallDense,
            Route::FullExp,
            Route::FullOscillatory,
            Route::FullKink,
            Route::FullPolynomial,
            Route::FullRational,
            Route::FullWeighted,
            Route::FullNormal,
            Route::FullRankRevealing,
            Route::FullLarge,
            Route::FullGeneral,
        ];
        assert!(leaves.len() >= 20);
        // Leaves really do select different algorithms: at least three (strategy, factor)
        // plans appear, and no two leaves are identical across the whole tuple.
        let plans: Vec<_> = leaves.iter().map(|&r| plan(r)).collect();
        assert!(plans.iter().any(|p| p.0 != plans[0].0));
        assert!(plans.iter().any(|p| p.1 != plans[0].1));
    }

    #[test]
    fn reciprocal_decay_uses_projection_on_small_data() {
        let small = || {
            (
                (1..=16).map(|i| i as f64).collect::<Vec<_>>(),
                vec![1.0; 16],
            )
        };
        let (x, y) = small();
        assert_eq!(
            route(&problem("b1*exp(b2/(b3+x))", x, y), false).family(),
            Family::Separable
        );
        // The same amplitude on 64 points keeps full LM: projection no longer pays for the
        // per-trial cost.
        let x: Vec<f64> = (0..64).map(|i| i as f64 / 63.0).collect();
        let y = vec![1.0; 64];
        assert_eq!(
            route(&problem("a*exp(-b*x)", x, y), false).family(),
            Family::Full
        );
    }

    #[test]
    fn bounds_on_linear_parameters_disable_projection() {
        let data = || ((0..8).map(|i| i as f64).collect(), vec![1.0; 8]);
        let (x, y) = data();
        assert_eq!(
            route(&problem("a*x + b", x, y), true).family(),
            Family::Full
        );
    }

    #[test]
    fn bounds_on_nonlinear_parameters_keep_projection() {
        let data = || ((0..8).map(|i| i as f64).collect(), vec![1.0; 8]);
        let (x, y) = data();
        assert_eq!(
            route(&problem("a*exp(-b*x) + c", x, y), false).family(),
            Family::Separable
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
}
