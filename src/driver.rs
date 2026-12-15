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
use crate::tracker::{Observer, Tracker};

/// Data for one fit: one column per variable, targets, optional weights and start.
#[derive(Clone, Debug, Default)]
pub struct Data {
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    pub w: Option<Vec<f64>>,
    pub p0: Option<Vec<f64>>,
    /// Further starts, fitted after `p0`; with neither, one all-ones start. Each start gets an
    /// equal share of the budget left when it begins, and the lowest loss is kept.
    pub starts: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    pub budget_ms: f64,
    pub record_history: bool,
    /// Box constraints per parameter (±∞ = free), used by the bounded LM.
    pub lower: Option<Vec<f64>>,
    pub upper: Option<Vec<f64>>,
    /// Record the start and every accepted iterate; stop after this many accepted steps.
    pub trace: bool,
    pub max_steps: Option<usize>,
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
            lower: None,
            upper: None,
            trace: false,
            max_steps: None,
        }
    }
}

/// Validate the bounds once per fit and hand them to the solver.
fn solver_opts(p: usize, o: &FitOptions) -> Result<Opts, String> {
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
    Ok(Opts {
        lower: o.lower.clone(),
        upper: o.upper.clone(),
        ..Opts::default()
    })
}

#[derive(Clone, Debug)]
pub struct FitResult {
    /// Parameter names, in the order of `params`.
    pub names: Vec<String>,
    /// Best parameters found (the start if no evaluation was finite).
    pub params: Vec<f64>,
    /// Mean of the squared (weighted) residuals at `params`.
    pub loss: f64,
    /// converged | stalled | deadline | failure
    pub status: &'static str,
    pub message: String,
    pub nfev: usize,
    pub time_ms: f64,
    pub steps: usize,
    pub n_nonfinite: usize,
    pub history_ms: Vec<f64>,
    pub history_loss: Vec<f64>,
    /// Accepted iterates in `names` order, start first (`None` unless traced).
    pub trace: Option<Vec<Vec<f64>>>,
    /// Final loss and parameters of every start, in order; empty for one start (the result).
    pub start_losses: Vec<f64>,
    pub start_params: Vec<Vec<f64>>,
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
    if let Some(o) = opts {
        for (i, v) in theta0.iter_mut().enumerate() {
            let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
            *v = v.clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
        }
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

fn p0_error(got: usize, p: usize) -> String {
    format!("p0 has {got} values, the model has {p} parameters")
}

fn new_tracker(options: &FitOptions, deadline: Option<Instant>, inv_scale: f64) -> Tracker {
    let left = deadline.map_or(f64::INFINITY, |d| {
        d.saturating_duration_since(Instant::now()).as_secs_f64() * 1e3
    });
    let mut tr = Tracker::new(left, inv_scale);
    tr.record_history = options.record_history;
    tr.observer = Observer::new(options.trace, options.max_steps);
    tr
}

/// One fit's shared state; `run` fits one start through the structural estimators and solver.
struct StartCtx<'a> {
    c: &'a CompiledModel,
    options: &'a FitOptions,
    opts: &'a Option<Opts>,
    spec: &'a Option<(Vec<f64>, Vec<f64>)>,
    tanh: &'a TanhGate,
}

impl StartCtx<'_> {
    fn run(
        &self,
        prob: &mut Problem,
        mut theta0: Vec<f64>,
        deadline: Option<Instant>,
    ) -> FitResult {
        clamp_start(&mut theta0, self.opts);
        if let (Some((sx, sy)), Some(det)) = (self.spec.as_ref(), &self.c.spectral) {
            let start = crate::spectral::Start {
                opts: self.opts,
                det,
                xy: (sx.as_slice(), sy.as_slice()),
                deadline,
            };
            crate::spectral::apply(prob, &mut theta0, start);
        }
        try_tanh_start(prob, &mut theta0, self.opts, self.tanh, deadline);
        staged_start(self.c, prob, &mut theta0, self.opts, deadline);
        let mut tr = new_tracker(self.options, deadline, prob.inv_scale);
        let status = catch_unwind(AssertUnwindSafe(|| match self.opts {
            Some(opts) => fit_with(prob, &theta0, &mut tr, opts),
            None => fit(prob, &theta0, &mut tr),
        }))
        .unwrap_or_else(|e| {
            let msg = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            Status::Failure(format!("panicked: {msg}"))
        });
        let message = match &status {
            Status::Failure(m) => m.clone(),
            _ => String::new(),
        };
        let loss = tr.best_theta.as_ref().map_or(f64::NAN, |_| tr.best_loss);
        FitResult {
            names: Vec::new(),
            params: tr.best_theta.unwrap_or(theta0),
            loss,
            status: status.kind(),
            message,
            nfev: tr.nfev,
            time_ms: 0.0,
            steps: tr.steps,
            n_nonfinite: tr.n_nonfinite,
            history_ms: tr.hist_t_ms,
            history_loss: tr.hist_loss,
            trace: tr.observer.and_then(|o| o.trace),
            start_losses: Vec::new(),
            start_params: Vec::new(),
        }
    }
}

fn fit_one(c: &CompiledModel, data: Data, options: &FitOptions) -> Result<FitResult, String> {
    let t0 = Instant::now();
    let p = c.params.len();
    // The first start is p0, else the first of `starts`, else all ones; one start allocates
    // nothing beyond it.
    let mut rest = data.starts.into_iter();
    let first = data
        .p0
        .or_else(|| rest.next())
        .unwrap_or_else(|| vec![1.0; p]);
    if let Some(s) = std::iter::once(&first)
        .chain(rest.as_slice())
        .find(|s| s.len() != p)
    {
        return Err(p0_error(s.len(), p));
    }
    let opts = (options.lower.is_some() || options.upper.is_some())
        .then(|| solver_opts(p, options))
        .transpose()?;
    // Spectral start data (detected mixtures only, small models):
    // cloned before the problem consumes them; estimator time comes
    // out of the same budget via the tracker deadline below.
    let spec_data = ((2..=10).contains(&p) && data.x.len() == 1 && c.spectral.is_some())
        .then(|| (data.x[0].clone(), data.y.clone()));
    // Tanh start gate: enough parameters, not purely linear, and the output
    // structurally `±tanh(affine)` before any clone or probe happens.
    let tanh_gate = (p >= crate::tanh_init::MIN_P && c.linear.len() < p)
        .then(|| crate::tanh_init::root_sign(&c.f))
        .flatten()
        .map(|sign| (sign, data.y.clone(), data.w.clone()));
    let mut prob = Problem::new(c, data.x, data.y, data.w)?;
    let ctx = StartCtx {
        c,
        options,
        opts: &opts,
        spec: &spec_data,
        tanh: &tanh_gate,
    };
    let r = if rest.as_slice().is_empty() {
        let deadline = fit_deadline(t0, options.budget_ms);
        ctx.run(&mut prob, first, deadline)
    } else {
        let starts = std::iter::once(first).chain(rest).collect();
        best_of(&ctx, &mut prob, starts, t0)
    };
    Ok(FitResult {
        names: c.params.clone(),
        time_ms: t0.elapsed().as_secs_f64() * 1e3,
        ..r
    })
}

/// Fit every start, each with an equal share of the budget left when it begins. Keep the lowest
/// loss (a NaN loss never wins) and every start's final loss and parameters.
fn best_of(
    ctx: &StartCtx<'_>,
    prob: &mut Problem,
    starts: Vec<Vec<f64>>,
    t0: Instant,
) -> FitResult {
    let k = starts.len();
    let (mut best, mut start_losses, mut start_params) = (
        None::<FitResult>,
        Vec::with_capacity(k),
        Vec::with_capacity(k),
    );
    let (mut nfev, mut n_nonfinite) = (0, 0);
    for (i, theta0) in starts.into_iter().enumerate() {
        let now = Instant::now();
        let left = ctx.options.budget_ms - now.duration_since(t0).as_secs_f64() * 1e3;
        let deadline = fit_deadline(now, left / (k - i) as f64);
        let r = ctx.run(prob, theta0, deadline);
        (nfev, n_nonfinite) = (nfev + r.nfev, n_nonfinite + r.n_nonfinite);
        start_losses.push(r.loss);
        start_params.push(r.params.clone());
        if best
            .as_ref()
            .is_none_or(|b| r.loss < b.loss || b.loss.is_nan())
        {
            best = Some(r);
        }
    }
    let mut r = best.expect("at least one start");
    r.nfev = nfev;
    r.n_nonfinite = n_nonfinite;
    r.start_losses = start_losses;
    r.start_params = start_params;
    r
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
            lower,
            upper,
            ..FitOptions::new(200.0, false)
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
}
