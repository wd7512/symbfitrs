//! The installable fitter's entry points: one fit of a compiled model, and a threaded batch of
//! (expression, data) jobs that compiles each distinct expression once.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use crate::expr::{compile, Compiled as CompiledModel};
use crate::fit::{clamp_start, fit, fit_with};
use crate::problem::{Problem, Transform};
use crate::solvers::core::Opts;
use crate::solvers::Status;
use crate::tracker::{valid_trial, Tracker};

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
    /// Wall-clock budget in ms; infinite means no deadline, so the work limits bound the fit.
    pub budget_ms: f64,
    /// Caps on accepted LM steps and residual evaluations (`None` = uncapped); see `Tracker`.
    pub max_iterations: Option<usize>,
    pub max_nfev: Option<usize>,
    pub record_history: bool,
    /// Box constraints per parameter (±∞ = free), used by the bounded LM.
    pub lower: Option<Vec<f64>>,
    pub upper: Option<Vec<f64>>,
    /// Per-parameter reparameterisation in physical units (start and bounds
    /// are physical; the solver maps them into optimised space once per fit).
    pub transforms: Option<Vec<Option<Transform>>>,
    /// Optional stopping tolerances; `None` keeps the defaults in `crate::constants`
    /// (`FTOL`/`XTOL`/`GTOL`). Each must be finite and non-negative when set:
    ///
    /// * `ftol` stops after an accepted step whose actual and predicted SSE reductions
    ///   are both at most `ftol * sse` — purely relative, so near an exact fit the
    ///   threshold shrinks with `sse` (and the loss floor reports `exact` first);
    /// * `xtol` stops when the scaled step norm is at most `xtol * (xtol + ‖x∘d‖)`,
    ///   tending to an `xtol²` floor as `x` approaches zero rather than to `xtol`;
    /// * `gtol` stops when the largest gradient cosine `|J_jᵀr| / (‖J_j‖·‖r‖)` over the
    ///   free variables is at most `gtol`; variables held at an active bound with the
    ///   gradient pointing out of the box are excluded, so a bound-held optimum can
    ///   still converge on `gtol`.
    pub ftol: Option<f64>,
    pub xtol: Option<f64>,
    pub gtol: Option<f64>,
    /// Relative LM step cap r: |Δθᵢ| ≤ r · (1 + |θᵢ|) (`None` = uncapped, the default);
    /// with transforms the cap applies to the optimised variable z
    /// (|Δzᵢ| ≤ r(1 + |zᵢ|)), not θ. The cap limits LM steps only;
    /// starting-point estimation/structural initialisation before LM is not capped.
    /// Logit coordinates always use at most r = 1 to avoid jumping into the opposite flat tail.
    pub step_limit: Option<f64>,
    /// Record the start and every accepted iterate of the winning start (`FitResult.trace`).
    pub trace: bool,
    /// Enable phase-level timing breakdown (`FitResult.timing`). Zero overhead when `false`.
    pub profile: bool,
}

/// Phase-level timing breakdown, populated when `FitOptions.profile` is `true`.
#[derive(Clone, Debug, Default)]
pub struct TimingBreakdown {
    /// Time to bind data to tapes (`Problem::new`).
    pub bind_ms: f64,
    /// Time for routing classification.
    pub route_ms: f64,
    /// Time for structural estimators (spectral, tanh, shape starts).
    pub estimators_ms: f64,
    /// Time in the solver (LM iterations, linear solves).
    pub solve_ms: f64,
    /// Total fit time (same as `FitResult.time_ms`).
    pub total_ms: f64,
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
            max_iterations: None,
            max_nfev: None,
            record_history,
            lower: None,
            upper: None,
            transforms: None,
            ftol: None,
            xtol: None,
            gtol: None,
            step_limit: None,
            trace: false,
            profile: false,
        }
    }
}

/// Validate the bounds, transforms and tolerances once per fit and hand them to the solver.
fn solver_opts(p: usize, o: &FitOptions, has_xf: bool) -> Result<Opts, String> {
    for (side, b) in [("lower", &o.lower), ("upper", &o.upper)] {
        if b.as_ref().is_some_and(|b| b.len() != p) {
            return Err(format!("{side} bounds must have {p} values"));
        }
    }
    if o.transforms.as_ref().is_some_and(|t| t.len() != p) {
        return Err(format!("transforms must have {p} values"));
    }
    if o.step_limit.is_some_and(|r| !r.is_finite() || r <= 0.0) {
        return Err("step_limit must be finite and positive".into());
    }
    for i in 0..p {
        let l = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
        let h = o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]);
        if l.is_nan() || h.is_nan() || l > h || (l == h && !l.is_finite()) {
            return Err(format!("invalid bounds for parameter {i}: {l}..{h}"));
        }
        if let Some(Some(t)) = o.transforms.as_deref().map(|s| s[i]) {
            t.z_bounds(l, h)
                .map_err(|e| format!("parameter {i}: {e}"))?;
        }
    }
    let mut opts = Opts {
        lower: o.lower.clone(),
        upper: o.upper.clone(),
        transforms: if has_xf { o.transforms.clone() } else { None },
        step_limit: o.step_limit,
        ..Opts::default()
    };
    let slots = [&mut opts.ftol, &mut opts.xtol, &mut opts.gtol];
    let tols = [o.ftol, o.xtol, o.gtol];
    for ((name, slot), val) in ["ftol", "xtol", "gtol"].into_iter().zip(slots).zip(tols) {
        if let Some(v) = val {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{name} must be finite and non-negative, got {v}"));
            }
            *slot = v;
        }
    }
    Ok(opts)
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
    /// Stopping criterion when `status` is converged: `ftol`, `xtol`, `gtol`, `exact`
    /// (loss at the floor) or `linear` (one exact solve); empty otherwise.
    pub reason: &'static str,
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
    /// Phase-level timing breakdown (`Some` only when `FitOptions.profile` is `true`).
    pub timing: Option<TimingBreakdown>,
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
    Duration::try_from_secs_f64(budget_ms.max(0.0) / 1e3)
        .ok()
        .and_then(|d| t0.checked_add(d))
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
    (tr.max_iterations, tr.max_nfev) = (options.max_iterations, options.max_nfev);
    tr.trace = options.trace.then(Vec::new);
    tr
}

/// One fit's shared state; `run` fits one start through the structural estimators and solver.
struct StartCtx<'a> {
    c: &'a CompiledModel,
    options: &'a FitOptions,
    opts: &'a Option<Opts>,
    spec: &'a Option<(Vec<f64>, Vec<f64>)>,
    tanh: &'a TanhGate,
    /// Estimator deadline of a work-limited fit: already expired, so staging gives up
    /// without spending any of the counted work.
    expired: Option<Instant>,
    /// The estimators work in physical space and may propose a start outside a transform's
    /// domain, so a transformed fit uses the caller's (validated) start as its start.
    physical: bool,
}

impl StartCtx<'_> {
    /// Fit one start under `deadline`: structural estimators first, then the solver.
    fn run(&self, prob: &mut Problem, theta0: Vec<f64>, deadline: Option<Instant>) -> FitResult {
        let mut theta0 = theta0;
        let profile = self.options.profile;
        let mut timing = profile.then(TimingBreakdown::default);

        let estimators_start = profile.then(Instant::now);
        if self.physical {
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
            crate::shape_start::staged_start(
                self.c,
                prob,
                &mut theta0,
                self.opts,
                self.expired.or(deadline),
            );
        }
        if let (Some(t), Some(start)) = (&mut timing, estimators_start) {
            t.estimators_ms = start.elapsed().as_secs_f64() * 1e3;
        }

        let mut tr = new_tracker(self.options, deadline, prob.inv_scale);
        let solve_start = profile.then(Instant::now);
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
        if let (Some(t), Some(start)) = (&mut timing, solve_start) {
            t.solve_ms = start.elapsed().as_secs_f64() * 1e3;
        }
        let (message, reason) = match &status {
            Status::Failure(m) => (m.clone(), ""),
            Status::Converged => (String::new(), tr.reason),
            _ => (String::new(), ""),
        };
        let loss = tr.best_theta.as_ref().map_or(f64::NAN, |_| tr.best_loss);
        FitResult {
            names: Vec::new(),
            params: tr.best_theta.unwrap_or(theta0),
            loss,
            status: status.kind(),
            reason,
            message,
            nfev: tr.nfev,
            time_ms: 0.0,
            steps: tr.steps,
            n_nonfinite: tr.n_nonfinite,
            history_ms: tr.hist_t_ms,
            history_loss: tr.hist_loss,
            trace: tr.trace,
            start_losses: Vec::new(),
            start_params: Vec::new(),
            timing,
        }
    }
}

#[allow(clippy::too_many_lines)] // linear orchestration: bind starts, improve, solve, report
fn fit_one(c: &CompiledModel, data: Data, options: &FitOptions) -> Result<FitResult, String> {
    let t0 = Instant::now();
    let p = c.params.len();
    // The first start is `p0`, else the first of `starts`, else all ones; a single start
    // stays out of any start list, as without multi-start.
    let mut starts = data.starts;
    let mut first = match data.p0 {
        Some(p0) => p0,
        None if starts.is_empty() => vec![1.0; p],
        None => starts.remove(0),
    };
    if let Some(s) = std::iter::once(&first)
        .chain(&starts)
        .find(|s| s.len() != p)
    {
        return Err(p0_error(s.len(), p));
    }
    let xf = options.transforms.as_deref();
    let has_xf = xf.is_some_and(|s| s.iter().any(|t| t.is_some()));
    let needs_opts = options.lower.is_some()
        || options.upper.is_some()
        || options.ftol.is_some()
        || options.xtol.is_some()
        || options.gtol.is_some()
        || has_xf
        || options.step_limit.is_some();
    let opts = needs_opts
        .then(|| solver_opts(p, options, has_xf))
        .transpose()?;
    // Every start begins inside the box and inside its transforms' domains.
    for s in std::iter::once(&mut first).chain(&mut starts) {
        if xf.is_some_and(|spec| !valid_trial(spec, s)) {
            return Err("start outside a transformed parameter's domain".into());
        }
        clamp_start(s, &opts);
    }
    // Work-limited fits count every evaluation, so the uncounted estimator
    // starts below must not run for them: their spectral/tanh gates stay off
    // and the staged deadline is already expired. Deadline-only fits keep them.
    let budgeted = options.max_iterations.is_some() || options.max_nfev.is_some();
    let expired = budgeted.then_some(t0);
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
    let bind_start = options.profile.then(Instant::now);
    let mut prob = Problem::new(c, data.x, data.y, data.w)?;
    let bind_ms = bind_start.map(|s| s.elapsed().as_secs_f64() * 1e3).unwrap_or(0.0);
    let ctx = StartCtx {
        c,
        options,
        opts: &opts,
        spec: &spec_data,
        tanh: &tanh_gate,
        expired,
        physical: !has_xf,
    };
    let r = if starts.is_empty() {
        ctx.run(&mut prob, first, fit_deadline(t0, options.budget_ms))
    } else {
        starts.insert(0, first);
        best_of(&ctx, &mut prob, starts, t0)
    };
    let total_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut result = FitResult {
        names: c.params.clone(),
        time_ms: total_ms,
        ..r
    };
    if let Some(t) = &mut result.timing {
        t.bind_ms = bind_ms;
        t.total_ms = total_ms;
    }
    Ok(result)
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
    fn bad_step_limits_are_rejected() {
        let c = compile("a*exp(-b*x) + c", &["x".into()], None).unwrap();
        for r in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let opts = FitOptions {
                step_limit: Some(r),
                ..options(None, None)
            };
            assert!(c.fit(exp_data(2.0, 0.7, 0.3), &opts).is_err(), "{r}");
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

    #[test]
    fn eval_budget_counts_initial_and_finite_rejected_trials() {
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
        // A finite rejected trial spends an evaluation and no step: from
        // a=0.1 the Gauss-Newton step lands near a=-45 (loss ~4e6 vs the
        // initial 81.1801), so evaluation 2 is a rejected finite trial by
        // construction, with a margin of ~1e4 in loss on any rounding path.
        let sq = compile("a^2", &["x".into()], None).unwrap();
        let rejected = sq
            .fit(
                Data {
                    x: vec![vec![0.0]],
                    y: vec![-9.0],
                    p0: Some(vec![0.1]),
                    ..Default::default()
                },
                &work_options(None, Some(2)),
            )
            .unwrap();
        assert_eq!(
            (
                rejected.status,
                rejected.nfev,
                rejected.steps,
                rejected.n_nonfinite
            ),
            ("max_nfev", 2, 0, 0),
            "{rejected:?}"
        );
        assert_eq!(rejected.params, vec![0.1], "{rejected:?}");
        assert!((rejected.loss - 81.1801).abs() < 1e-9, "{rejected:?}");
    }

    #[test]
    fn eval_budget_counts_nonfinite_trial() {
        // A non-finite trial likewise spends an evaluation: from a=1 the
        // step lands near a=-21, where sqrt is NaN, so evaluation 2 is
        // non-finite and rejected by construction (margin ~21 against the
        // domain edge at 0; platform rounding is ~1e-12 relative).
        let root = compile("sqrt(a)", &["x".into()], None).unwrap();
        let root_data = || Data {
            x: vec![vec![0.0]],
            y: vec![-10.0],
            p0: Some(vec![1.0]),
            ..Default::default()
        };
        let first = root.fit(root_data(), &work_options(None, Some(1))).unwrap();
        assert_eq!(
            (first.status, first.nfev, first.steps, first.n_nonfinite),
            ("max_nfev", 1, 0, 0),
            "{first:?}"
        );
        let capped = root.fit(root_data(), &work_options(None, Some(2))).unwrap();
        assert_eq!(
            (capped.status, capped.nfev, capped.steps),
            ("max_nfev", 2, 0),
            "{capped:?}"
        );
        assert_eq!(capped.n_nonfinite, 1, "{capped:?}");
        assert!(capped.n_nonfinite <= capped.nfev, "{capped:?}");
        assert_eq!(capped.params, vec![1.0], "{capped:?}");
        assert!((capped.loss - 121.0).abs() < 1e-9, "{capped:?}");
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
        // The sqrt fit's first trial is non-finite by construction (the
        // step lands near a=-21; see the eval-budget test), so reaching one
        // accepted step necessarily spent at least one non-finite trial
        // beyond the initial evaluation and the accepted step:
        // nfev > steps + 1 with n_nonfinite > 0 on any rounding path.
        let root = compile("sqrt(a)", &["x".into()], None).unwrap();
        let rejected = root
            .fit(
                Data {
                    x: vec![vec![0.0]],
                    y: vec![-10.0],
                    p0: Some(vec![1.0]),
                    ..Default::default()
                },
                &work_options(Some(1), None),
            )
            .unwrap();
        assert_eq!(
            (rejected.status, rejected.steps),
            ("max_iterations", 1),
            "{rejected:?}"
        );
        assert!(rejected.nfev > rejected.steps + 1, "{rejected:?}");
        assert!(
            rejected.n_nonfinite > 0 && rejected.n_nonfinite <= rejected.nfev,
            "{rejected:?}"
        );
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

    #[test]
    fn profiling_collects_phase_timings() {
        let c = compile("a*exp(-b*x) + c", &["x".into()], None).unwrap();
        let o = c
            .fit(
                exp_data(2.0, 0.7, 0.3),
                &FitOptions {
                    budget_ms: 100.0,
                    profile: true,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        let timing = o.timing.expect("timing should be present when profile=true");
        assert!(timing.bind_ms >= 0.0, "bind_ms: {}", timing.bind_ms);
        assert!(timing.estimators_ms >= 0.0, "estimators_ms: {}", timing.estimators_ms);
        assert!(timing.solve_ms >= 0.0, "solve_ms: {}", timing.solve_ms);
        assert!(timing.total_ms > 0.0, "total_ms: {}", timing.total_ms);
        assert!(
            (timing.total_ms - o.time_ms).abs() < 1e-6,
            "total_ms ({}) should match time_ms ({})",
            timing.total_ms,
            o.time_ms
        );
    }

    #[test]
    fn profiling_disabled_by_default() {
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
        assert!(o.timing.is_none(), "timing should be None when profile=false");
    }
}
