//! The installable fitter's entry points: one fit of a compiled model, and a threaded batch of
//! (expression, data) jobs that compiles each distinct expression once.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use crate::expr::{compile, Compiled as CompiledModel};
use crate::fit::{fit, fit_with};
use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::solvers::Status;
use crate::tracker::Tracker;

/// Data for one fit: one column per variable, targets, optional weights and start.
#[derive(Clone, Debug, Default)]
pub struct Data {
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    pub w: Option<Vec<f64>>,
    pub p0: Option<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    /// Wall-clock budget in ms; infinite means no deadline, so the work limits bound the fit.
    pub budget_ms: f64,
    /// Caps on accepted LM steps and residual evaluations (`None` = uncapped); see `Tracker`.
    pub max_iterations: Option<usize>,
    pub max_nfev: Option<usize>,
    pub record_history: bool,
    /// Box constraints per parameter (±∞ = free), used by the bounded LM.
    pub lower: Option<Vec<f64>>,
    pub upper: Option<Vec<f64>>,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self::new(5.0, false)
    }
}

impl FitOptions {
    pub(crate) fn new(budget_ms: f64, record_history: bool) -> Self {
        Self {
            budget_ms,
            record_history,
            max_iterations: None,
            max_nfev: None,
            lower: None,
            upper: None,
        }
    }
}

/// Validate the bounds once per fit and hand them to the solver (`None` when unbounded).
fn solver_opts(p: usize, o: &FitOptions) -> Result<Option<Opts>, String> {
    if o.lower.is_none() && o.upper.is_none() {
        return Ok(None);
    }
    for (side, b) in [("lower", &o.lower), ("upper", &o.upper)] {
        if b.as_ref().is_some_and(|b| b.len() != p) {
            return Err(format!(
                "{side} bounds must have {p} values, one per parameter"
            ));
        }
    }
    let (lo, hi) = (o.lower.as_deref(), o.upper.as_deref());
    if let (Some(lo), Some(hi)) = (lo, hi) {
        if let Some((i, (lo, hi))) = lo.iter().zip(hi).enumerate().find(|(_, (lo, hi))| {
            lo.is_nan() || hi.is_nan() || lo > hi || (lo == hi && !lo.is_finite())
        }) {
            return Err(format!("invalid bounds for parameter {i}: {lo}..{hi}"));
        }
    } else if let Some((i, _)) = lo
        .or(hi)
        .and_then(|b| b.iter().enumerate().find(|(_, v)| v.is_nan()))
    {
        return Err(format!("bounds for parameter {i} are NaN"));
    }
    Ok(Some(Opts {
        lower: o.lower.clone(),
        upper: o.upper.clone(),
        ..Opts::default()
    }))
}

#[derive(Clone, Debug)]
pub struct FitResult {
    /// Parameter names, in the order of `params`.
    pub names: Vec<String>,
    /// Best parameters found (the start if no evaluation was finite).
    pub params: Vec<f64>,
    /// Mean of the squared (weighted) residuals at `params`.
    pub loss: f64,
    /// converged | stalled | deadline | max_iterations | max_nfev | failure
    pub status: &'static str,
    pub message: String,
    pub nfev: usize,
    pub time_ms: f64,
    pub steps: usize,
    pub n_nonfinite: usize,
    pub history_ms: Vec<f64>,
    pub history_loss: Vec<f64>,
}

impl FitResult {
    pub fn converged(&self) -> bool {
        self.status == "converged"
    }
}

impl CompiledModel {
    /// Fit the model to `data` with a deadline measured from this call.
    pub fn fit(&self, data: Data, options: &FitOptions) -> Result<FitResult, String> {
        fit_one(self, data, options)
    }
}

/// Absolute deadline for the spectral estimator, so it cannot overrun
/// the budget the Tracker (created in `fit_one`) will enforce. NaN or
/// negative budgets are already expired, matching `Tracker::new`'s
/// `(ms * 1e6) as u64` saturation to zero; +inf/huge budgets overflow
/// to `None` (unbounded) instead of panicking, matching that same
/// saturation to `u64::MAX`. Fractional milliseconds are kept, via
/// `Duration::try_from_secs_f64`, not truncated to whole milliseconds.
fn fit_deadline(t0: Instant, budget_ms: f64) -> Option<Instant> {
    if budget_ms.is_nan() || budget_ms < 0.0 {
        return Some(t0);
    }
    Duration::try_from_secs_f64(budget_ms / 1e3)
        .ok()
        .and_then(|d| t0.checked_add(d))
}

/// A bounded fit starts inside the box: the solvers begin here and
/// an unrecorded fit returns it. Unbounded fits skip the pass.
fn clamp_start(theta0: &mut [f64], opts: &Option<Opts>) {
    let Some(o) = opts else { return };
    for (i, v) in theta0.iter_mut().enumerate() {
        let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
        *v = v.clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
    }
}

// Structural start for recognised shapes, gated inside `staged`; the work
// floor keeps it off small fits where its overhead cannot pay. The candidate
// is clamped FIRST and accepted only if the actual problem loss of the
// clamped candidate still beats the (already clamped) start, so the loss
// guarantee `staged` checked pre-clamp is never voided by the box.
fn staged_start(
    c: &CompiledModel,
    prob: &mut Problem,
    theta0: &mut Vec<f64>,
    opts: &Option<Opts>,
    dl: Option<Instant>,
) {
    if let Some(shape) = &c.shape {
        if prob.m.saturating_mul(theta0.len()) >= crate::shape_start::MIN_WORK {
            if let Some(mut cand) = crate::shape_start::staged(shape, prob, theta0, dl) {
                // The pre-clamp guard inside `staged` stands unless the box
                // changes the candidate: only then is the actual-model pair
                // (clamped candidate, clamped start) evaluated, so an
                // unbounded fit pays no extra residual pass.
                let mut clamped = cand.clone();
                clamp_start(&mut clamped, opts);
                if clamped != cand {
                    cand = clamped;
                    let mut buf = vec![0.0; prob.m];
                    let (sc, s0) = (
                        prob.residual(&cand, &mut buf),
                        prob.residual(theta0, &mut buf),
                    );
                    if !(prob.loss(sc).is_finite() && prob.loss(sc) < prob.loss(s0)) {
                        return;
                    }
                }
                *theta0 = cand;
            }
        }
    }
}

type TanhGate = Option<(f64, Vec<f64>, Option<Vec<f64>>)>;

// Tanh start for structurally `s * tanh(affine)` models, guarded by the
// actual-model loss before it can replace the caller's start.
fn try_tanh_start(
    prob: &mut Problem,
    theta0: &mut Vec<f64>,
    opts: &Option<Opts>,
    gate: &TanhGate,
    dl: Option<Instant>,
) {
    let Some((sign, y, w)) = gate else { return };
    let Some(mut cand) = crate::tanh_init::start(prob, y, w.as_deref(), *sign, dl) else {
        return;
    };
    clamp_start(&mut cand, opts);
    let mut buf = vec![0.0; prob.m];
    let sc = prob.residual(&cand, &mut buf);
    let s0 = prob.residual(theta0, &mut buf);
    let (lc, l0) = (prob.loss(sc), prob.loss(s0));
    if cand.iter().all(|v| v.is_finite())
        && lc.is_finite()
        && lc < l0
        && lc <= crate::tanh_init::ACCEPT_RATIO * l0
    {
        *theta0 = cand;
    }
}

fn panic_failure(e: Box<dyn std::any::Any + Send>) -> Status {
    let msg = e.downcast_ref::<String>().map_or_else(
        || e.downcast_ref::<&str>().copied().unwrap_or_default(),
        String::as_str,
    );
    Status::Failure(format!("panicked: {msg}"))
}

fn fit_one(c: &CompiledModel, data: Data, options: &FitOptions) -> Result<FitResult, String> {
    let t0 = Instant::now();
    let p = c.params.len();
    let mut theta0 = data.p0.unwrap_or_else(|| vec![1.0; p]);
    if theta0.len() != p {
        let got = theta0.len();
        return Err(format!("p0 has {got} values, the model has {p} parameters"));
    }
    let opts = solver_opts(p, options)?;
    clamp_start(&mut theta0, &opts);
    // Work-limited fits count every evaluation, so the uncounted estimator
    // starts below must not run for them: their spectral/tanh gates stay off
    // and the staged deadline is already expired. Deadline-only fits keep them.
    let budgeted = options.max_iterations.is_some() || options.max_nfev.is_some();
    // Spectral start data (detected mixtures only, small models):
    // cloned before the problem consumes them; estimator time comes
    // out of the same budget via the tracker deadline below.
    let spec_data =
        ((2..=10).contains(&p) && data.x.len() == 1 && c.spectral.is_some() && !budgeted)
            .then(|| (data.x[0].clone(), data.y.clone()));
    // Tanh start gate: enough parameters, not purely linear, and the output
    // structurally `±tanh(affine)` before any clone or probe happens.
    let tanh_gate = (p >= crate::tanh_init::MIN_P && c.linear.len() < p && !budgeted)
        .then(|| crate::tanh_init::root_sign(&c.f))
        .flatten()
        .map(|sign| (sign, data.y.clone(), data.w.clone()));
    let mut prob = Problem::new(c, data.x, data.y, data.w)?;
    // The estimators share this budget via the fit deadline; a work-limited
    // fit passes a zero budget, which fit_deadline treats as already expired,
    // so staging gives up immediately.
    let deadline = fit_deadline(t0, if budgeted { 0.0 } else { options.budget_ms });
    if let (Some((sx, sy)), Some(det)) = (&spec_data, &c.spectral) {
        let start = crate::spectral::Start {
            opts: &opts,
            det,
            xy: (sx, sy),
            deadline,
        };
        crate::spectral::apply(&mut prob, &mut theta0, start);
    }
    try_tanh_start(&mut prob, &mut theta0, &opts, &tanh_gate, deadline);
    staged_start(c, &mut prob, &mut theta0, &opts, deadline);
    let left = options.budget_ms - t0.elapsed().as_secs_f64() * 1e3;
    let mut tr = Tracker::new(left, prob.inv_scale);
    tr.record_history = options.record_history;
    tr.set_limits(options.max_iterations, options.max_nfev);
    let status = catch_unwind(AssertUnwindSafe(|| match &opts {
        Some(opts) => fit_with(&mut prob, &theta0, &mut tr, opts),
        None => fit(&mut prob, &theta0, &mut tr),
    }))
    .unwrap_or_else(panic_failure);
    let message = match &status {
        Status::Failure(m) => m.clone(),
        _ => String::new(),
    };
    Ok(FitResult {
        names: c.params.clone(),
        loss: tr.best_theta.as_ref().map_or(f64::NAN, |_| tr.best_loss),
        params: tr.best_theta.unwrap_or(theta0),
        status: status.kind(),
        message,
        nfev: tr.nfev,
        time_ms: t0.elapsed().as_secs_f64() * 1e3,
        steps: tr.steps,
        n_nonfinite: tr.n_nonfinite,
        history_ms: tr.hist_t_ms,
        history_loss: tr.hist_loss,
    })
}

#[derive(Clone, Debug)]
pub enum FitModel {
    Expression(String, Vec<String>),
    Compiled(Arc<CompiledModel>),
}

#[derive(Clone, Debug)]
pub struct FitJob {
    pub model: FitModel,
    pub data: Data,
    pub options: FitOptions,
}

/// Run `jobs` on `threads` threads, results in job order. Each job's budget starts when a thread
/// picks it up. `done` counts finished jobs; setting `cancel` stops picking up new ones (their
/// results are `Err("cancelled")`).
pub fn fit_many(
    jobs: Vec<FitJob>,
    threads: usize,
    done: &AtomicUsize,
    cancel: &AtomicBool,
) -> Vec<Result<FitResult, String>> {
    let mut models = HashMap::new();
    let slots: Vec<_> = jobs
        .into_iter()
        .map(|job| {
            let FitJob {
                model,
                data,
                options,
            } = job;
            let model = match model {
                FitModel::Expression(e, v) => models
                    .entry((e, v))
                    .or_insert_with_key(|(e, v)| compile(e, v, None).map(Arc::new))
                    .clone(),
                FitModel::Compiled(c) => Ok(c),
            };
            Mutex::new(Some((model, data, options)))
        })
        .collect();
    let results: Vec<_> = slots
        .iter()
        .map(|_| Mutex::new(Err("cancelled".into())))
        .collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, slots.len().max(1)) {
            s.spawn(|| loop {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { return };
                let (model, data, options) = slot.lock().unwrap().take().expect("job picked once");
                let r = model.and_then(|c| c.fit(data, &options));
                *results[i].lock().unwrap() = r;
                done.fetch_add(1, Ordering::Relaxed);
            });
        }
    });
    results
        .into_iter()
        .map(|r| r.into_inner().unwrap())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exp_data(a: f64, b: f64, c: f64) -> Data {
        let x: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
        let y = x.iter().map(|t| a * (-b * t).exp() + c).collect();
        Data {
            x: vec![x],
            y,
            ..Default::default()
        }
    }

    #[test]
    fn fits_an_exponential() {
        let c = compile("a*exp(-b*x) + c", &["x".into()], None).unwrap();
        let o = c
            .fit(
                exp_data(2.0, 0.7, 0.3),
                &FitOptions {
                    budget_ms: 100.0,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        for (got, want) in o.params.iter().zip([2.0, 0.7, 0.3]) {
            assert!((got - want).abs() < 1e-8, "{o:?}");
        }
        assert!(o.loss < 1e-20);
    }

    #[test]
    fn fit_deadline_keeps_fractional_ms_and_edge_budgets() {
        let t0 = Instant::now();
        // Fractional budgets keep sub-millisecond precision: 0.9ms is
        // still live 0.5ms in, where whole-millisecond truncation
        // expired it immediately.
        for (budget_ms, lo_us, hi_us) in [(0.9, 850u128, 950u128), (1.5, 1450, 1550)] {
            let d = fit_deadline(t0, budget_ms).unwrap();
            let us = d.duration_since(t0).as_micros();
            assert!((lo_us..=hi_us).contains(&us), "{budget_ms}ms -> {us}us");
        }
        assert!(fit_deadline(t0, 0.9).unwrap() > t0 + Duration::from_micros(500));
        // Already-expired budgets mirror Tracker::new's zero saturation.
        for budget_ms in [0.0, -1.0, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(fit_deadline(t0, budget_ms), Some(t0), "{budget_ms}");
        }
        // Unbounded budgets: +inf and finite-but-overflowing durations.
        for budget_ms in [f64::INFINITY, 1e300] {
            assert_eq!(fit_deadline(t0, budget_ms), None, "{budget_ms}");
        }
    }

    fn options(lower: Option<Vec<f64>>, upper: Option<Vec<f64>>) -> FitOptions {
        FitOptions {
            budget_ms: 200.0,
            record_history: false,
            lower,
            upper,
            ..Default::default()
        }
    }

    #[test]
    fn bounds_hold_the_optimum_and_inactive_bounds_change_nothing() {
        let c = compile("a*exp(-b*x) + c", &["x".into()], None).unwrap();
        let free = c
            .fit(exp_data(2.0, 0.7, 0.3), &options(None, None))
            .unwrap();
        let mut d = exp_data(2.0, 0.7, 0.3);
        d.p0 = Some(vec![1.0, 0.2, 0.0]);
        let bounded = c
            .fit(
                d,
                &options(
                    Some(vec![f64::NEG_INFINITY; 3]),
                    Some(vec![f64::INFINITY, 0.5, f64::INFINITY]),
                ),
            )
            .unwrap();
        assert!((bounded.params[1] - 0.5).abs() < 1e-12, "{bounded:?}");
        let wide = c
            .fit(
                exp_data(2.0, 0.7, 0.3),
                &options(
                    Some(vec![f64::NEG_INFINITY, -1e6, f64::NEG_INFINITY]),
                    Some(vec![f64::INFINITY, 1e6, f64::INFINITY]),
                ),
            )
            .unwrap();
        assert_eq!((wide.status, wide.nfev), (free.status, free.nfev));
        assert_eq!(wide.params, free.params);
    }

    #[test]
    fn a_bounded_linear_parameter_is_held_at_its_bound() {
        let c = compile("a*exp(-b*x) + c", &["x".into()], None).unwrap();
        let o = c
            .fit(
                exp_data(-2.0, 0.7, 0.3),
                &options(
                    Some(vec![0.0, f64::NEG_INFINITY, f64::NEG_INFINITY]),
                    Some(vec![f64::INFINITY; 3]),
                ),
            )
            .unwrap();
        assert!(o.params[0] >= 0.0 && o.params[0].abs() < 1e-12, "{o:?}");
    }

    #[test]
    fn bad_bounds_are_rejected() {
        let c = compile("a*exp(-b*x) + c", &["x".into()], None).unwrap();
        let bad = [
            (Some(vec![0.0; 2]), None),
            (Some(vec![1.0; 3]), Some(vec![0.0; 3])),
            (Some(vec![f64::NAN; 3]), None),
            (Some(vec![f64::INFINITY; 3]), Some(vec![f64::INFINITY; 3])),
        ];
        for (lower, upper) in bad {
            assert!(c
                .fit(exp_data(2.0, 0.7, 0.3), &options(lower, upper))
                .is_err());
        }
    }

    #[test]
    fn batch_keeps_order_and_reports_bad_jobs() {
        let vars = vec!["x".to_string()];
        let job = |expr: &str, d: Data| FitJob {
            model: FitModel::Expression(expr.into(), vars.clone()),
            data: d,
            options: FitOptions {
                budget_ms: 100.0,
                ..Default::default()
            },
        };
        let jobs = vec![
            job("a*exp(-b*x) + c", exp_data(2.0, 0.7, 0.3)),
            job("a*exp(-b*x) +", exp_data(1.0, 1.0, 1.0)),
            job("a*exp(-b*x) + c", exp_data(-1.0, 0.2, 5.0)),
            job(
                "a*x + c",
                Data {
                    x: vec![vec![1.0, 2.0]],
                    y: vec![1.0],
                    ..Default::default()
                },
            ),
        ];
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
        let r = fit_many(jobs, 3, &done, &cancel);
        assert_eq!(done.load(Ordering::Relaxed), 4);
        assert!((r[0].as_ref().unwrap().params[0] - 2.0).abs() < 1e-8);
        assert!(r[1].is_err() && r[3].is_err());
        assert!((r[2].as_ref().unwrap().params[2] - 5.0).abs() < 1e-8);
    }

    fn work_options(max_iterations: Option<usize>, max_nfev: Option<usize>) -> FitOptions {
        FitOptions {
            budget_ms: f64::INFINITY,
            max_iterations,
            max_nfev,
            ..Default::default()
        }
    }

    fn log_data() -> Data {
        let x: Vec<f64> = (0..60).map(|i| 0.1 + (4.9 / 59.0) * i as f64).collect();
        let y = x.iter().map(|t| 2.0 * (1.5 * t).ln() + 1.0).collect();
        Data {
            x: vec![x],
            y,
            p0: Some(vec![1.0, 0.2, 0.0]),
            ..Default::default()
        }
    }

    #[test]
    fn eval_budget_counts_initial_rejected_and_nonfinite_trials() {
        let c = compile("a*exp(-b*x) + c", &["x".into()], None).unwrap();
        let mut d = exp_data(2.0, 0.7, 0.3);
        d.p0 = Some(vec![1.0, 1.0, 0.0]);
        let zero = c.fit(d.clone(), &work_options(None, Some(0))).unwrap();
        assert_eq!(
            (zero.status, zero.nfev, zero.steps),
            ("max_nfev", 0, 0),
            "{zero:?}"
        );
        assert!(zero.loss.is_nan(), "{zero:?}");
        let one = c.fit(d, &work_options(None, Some(1))).unwrap();
        assert_eq!(
            (one.status, one.nfev, one.steps),
            ("max_nfev", 1, 0),
            "{one:?}"
        );
        assert!(one.loss.is_finite(), "{one:?}");
        // The log fit's uncapped trajectory spends most evaluations on rejected,
        // non-finite trials: far more evaluations than accepted steps, some non-finite.
        let log = compile("a*log(b*x) + c", &["x".into()], None).unwrap();
        let reference = log
            .fit(log_data(), &work_options(None, Some(10000)))
            .unwrap();
        assert_eq!(reference.status, "converged", "{reference:?}");
        assert!(reference.nfev > reference.steps + 1, "{reference:?}");
        assert!(reference.n_nonfinite > 0, "{reference:?}");
        let capped = log.fit(log_data(), &work_options(None, Some(7))).unwrap();
        assert_eq!((capped.status, capped.nfev), ("max_nfev", 7), "{capped:?}");
        assert!(capped.steps < reference.steps, "{capped:?}");
        assert!(
            capped.n_nonfinite > 0 && capped.n_nonfinite <= capped.nfev,
            "{capped:?}"
        );
        assert!(capped.loss.is_finite(), "{capped:?}");
    }

    #[test]
    fn iteration_budget_counts_accepted_steps_only() {
        let c = compile("a*exp(-b*x) + c", &["x".into()], None).unwrap();
        let mut d = exp_data(2.0, 0.7, 0.3);
        d.p0 = Some(vec![1.0, 1.0, 0.0]);
        let zero = c.fit(d.clone(), &work_options(Some(0), None)).unwrap();
        assert_eq!(
            (zero.status, zero.steps, zero.nfev),
            ("max_iterations", 0, 1),
            "{zero:?}"
        );
        let two = c.fit(d.clone(), &work_options(Some(2), None)).unwrap();
        assert_eq!((two.status, two.steps), ("max_iterations", 2), "{two:?}");
        assert!(two.loss < zero.loss, "{two:?}");
        let log = compile("a*log(b*x) + c", &["x".into()], None).unwrap();
        let rejected = log.fit(log_data(), &work_options(Some(2), None)).unwrap();
        assert_eq!(
            (rejected.status, rejected.steps),
            ("max_iterations", 2),
            "{rejected:?}"
        );
        assert!(rejected.nfev > rejected.steps + 1, "{rejected:?}");
        assert!(rejected.n_nonfinite > 0, "{rejected:?}");
        // A cap beyond convergence changes nothing, and dropping the deadline
        // keeps the trajectory of a generous deadline fit exactly.
        let capped = c.fit(d.clone(), &work_options(Some(10000), None)).unwrap();
        let timed = c
            .fit(
                d,
                &FitOptions {
                    budget_ms: 10000.0,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(capped.status, timed.status, "{capped:?}");
        assert_eq!((capped.nfev, capped.steps), (timed.nfev, timed.steps));
        assert_eq!(capped.params, timed.params);
    }

    #[test]
    fn linear_route_counts_its_single_evaluation() {
        let c = compile("a*x + c", &["x".into()], None).unwrap();
        let x: Vec<f64> = (0..60).map(|i| 5.0 * i as f64 / 59.0).collect();
        let y: Vec<f64> = x.iter().map(|t| 3.0 * t + 1.0).collect();
        let data = || Data {
            x: vec![x.clone()],
            y: y.clone(),
            ..Default::default()
        };
        let zero = c.fit(data(), &work_options(None, Some(0))).unwrap();
        assert_eq!(
            (zero.status, zero.nfev, zero.steps),
            ("max_nfev", 0, 0),
            "{zero:?}"
        );
        assert!(zero.loss.is_nan(), "{zero:?}");
        let one = c.fit(data(), &work_options(None, Some(1))).unwrap();
        assert_eq!(
            (one.status, one.nfev, one.steps),
            ("converged", 1, 0),
            "{one:?}"
        );
        assert!(one.loss < 1e-25, "{one:?}");
        // The exact linear solve accepts no LM steps, so an iteration cap of 0 does not block it.
        let free = c.fit(data(), &work_options(Some(0), None)).unwrap();
        assert_eq!((free.status, free.steps), ("converged", 0), "{free:?}");
    }

    #[test]
    fn bounded_and_deadline_fits_respect_work_limits() {
        let c = compile("a*exp(-b*x) + c", &["x".into()], None).unwrap();
        let mut d = exp_data(2.0, 0.7, 0.3);
        d.p0 = Some(vec![1.0, 0.2, 0.0]);
        let bounds = |extra: FitOptions| FitOptions {
            lower: Some(vec![f64::NEG_INFINITY; 3]),
            upper: Some(vec![f64::INFINITY, 0.5, f64::INFINITY]),
            ..extra
        };
        let capped = c
            .fit(d.clone(), &bounds(work_options(Some(0), None)))
            .unwrap();
        assert_eq!(
            (capped.status, capped.steps),
            ("max_iterations", 0),
            "{capped:?}"
        );
        assert!(capped.params[1] <= 0.5, "{capped:?}");
        let held = c
            .fit(d.clone(), &bounds(work_options(None, Some(10000))))
            .unwrap();
        assert_eq!(held.status, "converged", "{held:?}");
        assert!((held.params[1] - 0.5).abs() < 1e-12, "{held:?}");
        let by_eval = c.fit(d.clone(), &work_options(Some(100), Some(2))).unwrap();
        assert_eq!(
            (by_eval.status, by_eval.nfev),
            ("max_nfev", 2),
            "{by_eval:?}"
        );
        let by_step = c.fit(d.clone(), &work_options(Some(1), Some(100))).unwrap();
        assert_eq!(
            (by_step.status, by_step.steps),
            ("max_iterations", 1),
            "{by_step:?}"
        );
        let timed = c
            .fit(
                d,
                &FitOptions {
                    budget_ms: 10000.0,
                    max_nfev: Some(2),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!((timed.status, timed.nfev), ("max_nfev", 2), "{timed:?}");
    }

    #[test]
    fn pooled_work_limits_are_reproducible_across_worker_counts() {
        let vars = vec!["x".to_string()];
        let mut exp = exp_data(2.0, 0.7, 0.3);
        exp.p0 = Some(vec![1.0, 1.0, 0.0]);
        let fx: Vec<f64> = (0..60).map(|i| 5.0 * i as f64 / 59.0).collect();
        let fy = fx
            .iter()
            .map(|t| (-0.8 * t).exp() * (2.3 * t).sin() + 0.4)
            .collect();
        let full = Data {
            x: vec![fx],
            y: fy,
            p0: Some(vec![0.5, 1.5, 0.0]),
            ..Default::default()
        };
        let jobs = || {
            vec![
                ("a*exp(-b*x) + c", exp.clone()),
                ("a*log(b*x) + c", log_data()),
                ("exp(-a*x)*sin(b*x) + c", full.clone()),
            ]
            .into_iter()
            .map(|(expr, data)| FitJob {
                model: FitModel::Expression(expr.into(), vars.clone()),
                data,
                options: work_options(None, Some(7)),
            })
            .collect::<Vec<_>>()
        };
        let run = |threads: usize| {
            let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
            fit_many(jobs(), threads, &done, &cancel)
                .into_iter()
                .map(Result::unwrap)
                .collect::<Vec<_>>()
        };
        let (one, four) = (run(1), run(4));
        for (a, b) in one.iter().zip(&four) {
            assert_eq!(
                (a.status, a.nfev, a.steps, a.n_nonfinite),
                (b.status, b.nfev, b.steps, b.n_nonfinite),
                "{a:?} vs {b:?}"
            );
            assert_eq!(a.loss, b.loss, "{a:?} vs {b:?}");
            assert_eq!(a.params, b.params, "{a:?} vs {b:?}");
        }
        // The rejection-heavy log job really stopped on the evaluation limit.
        assert_eq!(one[1].status, "max_nfev", "{:?}", one[1]);
        assert!(one[1].n_nonfinite > 0, "{:?}", one[1]);
    }

    #[test]
    fn work_limits_skip_the_uncounted_start_estimators() {
        let c = compile("a/(1 + (-b + x)**2/c**2) + d", &["x".into()], None).unwrap();
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|t| 2.0 / (1.0 + (-0.5 + t).powi(2) / 0.01) + 0.3)
            .collect();
        let data = || Data {
            x: vec![x.clone()],
            y: y.clone(),
            p0: Some(vec![9.0; 4]),
            ..Default::default()
        };
        // The staged estimator would otherwise move the start to near the
        // truth (about [2.01, 0.50, 0.096, 0.32]) without spending any budget.
        let zero = c.fit(data(), &work_options(None, Some(0))).unwrap();
        assert_eq!(
            (zero.status, zero.nfev, zero.steps),
            ("max_nfev", 0, 0),
            "{zero:?}"
        );
        assert_eq!(zero.params, vec![9.0; 4], "{zero:?}");
        assert!(zero.loss.is_nan(), "{zero:?}");
        let one = c.fit(data(), &work_options(None, Some(1))).unwrap();
        assert_eq!(
            (one.status, one.nfev, one.steps),
            ("max_nfev", 1, 0),
            "{one:?}"
        );
        // The one evaluation is VarPro's initial projection at the caller's
        // nonlinear start, not at the estimator's (b, c) near (0.5, 0.1).
        assert_eq!(&one.params[1..3], &[9.0, 9.0], "{one:?}");
        assert!(one.loss.is_finite(), "{one:?}");
        let held = c.fit(data(), &work_options(Some(0), None)).unwrap();
        assert_eq!(
            (held.status, held.steps, held.nfev),
            ("max_iterations", 0, 1),
            "{held:?}"
        );
        assert_eq!(&held.params[1..3], &[9.0, 9.0], "{held:?}");
        // Deadline-only (uncapped) fits keep the estimators and still converge.
        let free = c.fit(data(), &work_options(None, None)).unwrap();
        assert_eq!(free.status, "converged", "{free:?}");
        for (got, want) in free.params.iter().zip([2.0, 0.5, 0.1, 0.3]) {
            assert!((got - want).abs() < 1e-6, "{free:?}");
        }
    }
}
