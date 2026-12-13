//! The installable fitter's entry points: one fit of a compiled model, and a threaded batch of
//! (expression, data) jobs that compiles each distinct expression once.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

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
    pub budget_ms: f64,
    pub record_history: bool,
    /// Box constraints per parameter (±∞ = free), used by the bounded LM.
    pub lower: Option<Vec<f64>>,
    pub upper: Option<Vec<f64>>,
    /// Prototype (`spectral-init` feature): indices of the parameters that
    /// are angular frequencies (inside `sin`/`cos`) or decay rates (inside
    /// `exp(-b*x)`), in ascending order of the values expected. The fit
    /// estimates those values from the data alone (ESPRIT, falling back to
    /// Prony) and overrides the corresponding start entries. The caller
    /// declares which parameters these are — the driver does not inspect
    /// the expression — and a model mixing both kinds in one list is not
    /// supported. `None` (the default) leaves the start untouched. The
    /// seeded candidate replaces the caller's start only when it is finite
    /// and its initial loss is strictly below the caller's start loss
    /// (see the loss guard in `fit_one`); a misdeclared index whose
    /// estimate is garbage therefore keeps `p0` instead of poisoning it.
    #[cfg(feature = "spectral-init")]
    pub spectral_init: Option<Vec<usize>>,
    /// Prototype (`lin-init` feature): linearisation start. The driver
    /// first inspects the compiled model's output register structurally
    /// (`lininit::structural_gate`): only a literal link
    /// (identity/tanh/sin/exp/sigmoid) of an affine-in-parameters
    /// argument is eligible at all — a black-box affinity check alone
    /// false-accepted on `sin_mixture` p=32 (zero Jacobian at 0 plus
    /// sigmoid clamp collapse scored residual exactly 0.0 and lost 9
    /// strict solves; see `lininit` module docs). For an eligible model
    /// the driver probes the model and its Jacobian at `0` plus the
    /// model at one fixed pseudo-random point below
    /// `LIN_INIT_PROBES_FULL_P` parameters (three at/above it; see
    /// `lininit::affinity_probe_count`); if the structural
    /// link inverse (`g^{-1}`) makes the probed values affine in the
    /// parameters below 1e-10 on every probe, it solves that linear
    /// system for a candidate start and uses it only when its initial
    /// loss is at most `LIN_INIT_ACCEPT_RATIO` (1e-6) times the current
    /// start's loss. Ineligible models keep `p0` without spending probe
    /// evaluations. Default `false`.
    #[cfg(feature = "lin-init")]
    pub linear_init: bool,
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
            #[cfg(feature = "spectral-init")]
            spectral_init: None,
            #[cfg(feature = "lin-init")]
            linear_init: false,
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

/// Pre-gate decision (`struct-init` only): skip the estimator when the
/// start already explains the targets to `STRUCT_INIT_PREGATE_RATIO` of
/// their variance, or when the fit is below the (currently disabled)
/// work threshold. A non-finite start loss always runs the estimator.
#[cfg(feature = "struct-init")]
// Work gate shipped disabled (STRUCT_INIT_MIN_WORK = 0, see constants); the comparison is the documented knob.
#[allow(clippy::absurd_extreme_comparisons)]
fn struct_pregate_skip(loss_p0: f64, scale: f64, work: usize) -> bool {
    (loss_p0.is_finite()
        && scale.is_finite()
        && loss_p0 <= crate::constants::STRUCT_INIT_PREGATE_RATIO * scale)
        || work < crate::constants::STRUCT_INIT_MIN_WORK
}

/// Pre-gate decision (`spectral-init` only): skip the estimator when the
/// start already explains the targets to `SPECTRAL_PREGATE_RATIO` of their
/// variance. A non-finite start loss always runs the estimator. See
/// `constants` for the calibration (the ratio sits below every measured
/// rv at which the estimator changed a fit).
#[cfg(feature = "spectral-init")]
fn spectral_pregate_skip(loss_p0: f64, scale: f64) -> bool {
    loss_p0.is_finite()
        && scale.is_finite()
        && loss_p0 <= crate::constants::SPECTRAL_PREGATE_RATIO * scale
}

/// Spectral loss-guard decision (`spectral-init` only): the seeded
/// candidate replaces the caller's start only when every candidate value
/// and its initial loss are finite and that loss is strictly below the
/// caller's start loss. A non-finite caller loss (the case the pre-gate
/// always runs the estimator for) counts as beaten by any finite
/// candidate loss. Measured need (panel v4): declaring XPS log-widths as
/// spectral indices feeds ESPRIT/Prony frequencies into parameters they
/// do not describe; without this guard the unconditional seed returned
/// garbage, slowed fits up to 244x and lost strict solves the default
/// start reached, with no check that the seed was even an improvement.
#[cfg(feature = "spectral-init")]
fn spectral_candidate_accepted(cand: &[f64], loss_cand: f64, loss_p0: f64) -> bool {
    cand.iter().all(|v| v.is_finite())
        && loss_cand.is_finite()
        && (!loss_p0.is_finite() || loss_cand < loss_p0)
}

/// Lin-init eligibility (`lin-init` only): the probe runs only when the
/// caller asked for it, `p` clears `LIN_INIT_MIN_P`, and the model has at
/// least one nonlinear parameter. A purely linear model
/// (`n_linear == p`, no nonlinear parameters) is solved exactly by the
/// VarPro/linear route in `fit` regardless of the start, so probing it
/// only wastes the Jacobian/probe evaluations (measured 3.62x slower on
/// purely linear PSTR problems). The structural gate alone does not skip
/// this case — an affine program passes it as `Only(Identity)` — hence
/// the check here, before any probe is spent.
#[cfg(feature = "lin-init")]
fn lin_init_eligible(linear_init: bool, p: usize, n_linear: usize) -> bool {
    linear_init && p >= crate::constants::LIN_INIT_MIN_P && n_linear < p
}

/// Variance of the (weighted) targets: the scale for the structural-start
/// and spectral-start pre-gates. Predicting the mean gives exactly this
/// loss, so `loss(theta0) / var` reads as "fraction of target variance the
/// start fails to explain".
#[cfg(any(feature = "spectral-init", feature = "struct-init"))]
fn y_variance(y_eff: &[f64]) -> f64 {
    let m = y_eff.len();
    if m == 0 {
        return 0.0;
    }
    let mean = y_eff.iter().sum::<f64>() / m as f64;
    y_eff.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / m as f64
}

// Staged-start pipeline (bounds clamp, spectral/struct/lin starts, supervised run) sharing prob/theta0/opts.
#[allow(clippy::too_many_lines)]
fn fit_one(c: &CompiledModel, data: Data, options: &FitOptions) -> Result<FitResult, String> {
    let t0 = Instant::now();
    let p = c.params.len();
    let mut theta0 = data.p0.unwrap_or_else(|| vec![1.0; p]);
    if theta0.len() != p {
        return Err(format!(
            "p0 has {} values, the model has {p} parameters",
            theta0.len()
        ));
    }
    let opts = (options.lower.is_some() || options.upper.is_some())
        .then(|| solver_opts(p, options))
        .transpose()?;
    // A bounded fit starts inside the box: the solvers begin here and an unrecorded fit
    // returns it. Unbounded fits skip the pass.
    if let Some(o) = &opts {
        for (i, v) in theta0.iter_mut().enumerate() {
            let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
            *v = v.clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
        }
    }
    // Spectral start (prototype): the caller declared which parameters are
    // frequencies/rates; estimate them from the single data column via the
    // kind-routed estimator (`spectral_estimate`: validated cheap Prony
    // first on exp-like data, ESPRIT-first otherwise -- see `spectral`)
    // and override only those start entries, keeping the rest from p0. The
    // expression is not inspected, so a model mixing both kinds in one
    // index list is unsupported; both estimators returning None (e.g.
    // non-uniform grid) leaves theta0 unchanged, as does `p` outside
    // [SPECTRAL_MIN_P, SPECTRAL_MAX_P] (below it there is no
    // frequency/rate parameter to seed; above it estimator cost grows
    // too fast; see `constants`). Estimator time comes out of the fit
    // budget (the deadline starts at t0 above). Loss pre-gate: the problem
    // is bound below (before this block runs) and theta0's loss there is
    // compared against `SPECTRAL_PREGATE_RATIO * var(y_eff)`; the estimator
    // runs only when the start looks bad (see `constants`), and its
    // candidate is seeded only when the loss guard at the block below
    // accepts it. The estimator inputs are cloned before the problem
    // consumes the data (one O(m) copy, only for eligible fits).
    #[cfg(feature = "spectral-init")]
    let spectral_eligible = options.spectral_init.as_ref().is_some_and(|idx| {
        data.x.len() == 1
            && (crate::constants::SPECTRAL_MIN_P..=crate::constants::SPECTRAL_MAX_P).contains(&p)
            && !idx.is_empty()
            && idx.iter().all(|&i| i < p)
    });
    #[cfg(feature = "spectral-init")]
    let spectral_data = spectral_eligible.then(|| {
        (
            data.x[0].clone(),
            data.y.clone(),
            options.spectral_init.clone().unwrap_or_default(),
        )
    });
    // Linearisation start (prototype): retain targets/weights (the probe
    // runs through the bound problem below, see `lininit`; the problem
    // binds every data column, so there is no variable-count gate). Probe time
    // comes out of the fit budget via the same t0 deadline as the
    // spectral estimator above. Gated like the spectral window above:
    // `p < LIN_INIT_MIN_P` keeps the caller's start untouched, because the
    // probe overhead dominates the sub-0.2 ms fits those small models
    // finish in (see `constants`); and a purely linear model
    // (`c.linear.len() == p`, no nonlinear parameters) keeps it untouched
    // at every `p`, because VarPro/the linear route already solves it
    // exactly — see `lin_init_eligible`.
    #[cfg(feature = "lin-init")]
    let lin_data = lin_init_eligible(options.linear_init, p, c.linear.len())
        .then(|| (data.y.clone(), data.w.clone()));
    // Structural start (feature `struct-init`): automatic when the compiled
    // model was recognised as a lorentzian/gaussian/pseudo-voigt peak or an
    // am_carrier/chirp. Pre-gate: the problem is bound first and theta0's
    // loss (one residual eval, reused by the loss guard below) is compared
    // against `STRUCT_INIT_PREGATE_RATIO * var(y_eff)`; the estimator runs
    // only when the start looks bad (see `constants`). Estimator inputs are
    // cloned before the problem consumes the data (one O(m) copy, only for
    // detected models); estimator time is charged to the same t0 deadline.
    #[cfg(feature = "struct-init")]
    let struct_detected = data.x.len() == 1
        && c.variables.len() == 1
        && c.struct_init.as_ref().is_some_and(|si| si.var == 0);
    #[cfg(feature = "struct-init")]
    let struct_data = struct_detected.then(|| (data.x[0].clone(), data.y.clone(), data.w.clone()));
    let mut prob = Problem::new(c, data.x, data.y, data.w)?;
    // Shared start loss for the spectral/struct pre-gates: one residual
    // eval at the bounds-clamped theta0, computed only when at least one
    // gated estimator is eligible. The spectral block below may replace
    // theta0 entries; when it does it invalidates this value (`None`), so
    // the struct pre-gate/guard re-evaluates at the spectral start instead
    // of comparing against the pre-spectral loss.
    #[cfg(not(feature = "spectral-init"))]
    #[cfg(any(feature = "spectral-init", feature = "struct-init"))]
    let spectral_eligible = false;
    #[cfg(not(feature = "struct-init"))]
    #[cfg(any(feature = "spectral-init", feature = "struct-init"))]
    let struct_detected = false;
    #[cfg(any(feature = "spectral-init", feature = "struct-init"))]
    #[allow(unused_mut)]
    let mut pregate_loss_p0 = (spectral_eligible || struct_detected).then(|| {
        let mut buf = vec![0.0; prob.m];
        let sse_p0 = prob.residual(&theta0, &mut buf);
        prob.loss(sse_p0)
    });
    // Spectral start (gated): run the estimator only when the shared
    // pre-gate loss says the caller's start looks bad. Loss guard: the
    // seeded candidate (estimator entries clamped into any bound box)
    // replaces theta0 only when `spectral_candidate_accepted` holds —
    // finite candidate and finite initial loss strictly below the
    // caller's start loss (`pregate_loss_p0`, the same one-residual-eval
    // pattern as the struct guard below; re-evaluated if somehow absent).
    // Estimator time stays charged to the shared t0 deadline either way.
    // A rejected candidate leaves theta0 (and the shared pre-gate loss)
    // untouched.
    #[cfg(feature = "spectral-init")]
    if let Some((sx, sy, idx)) = &spectral_data {
        let skip = pregate_loss_p0
            .is_some_and(|loss_p0| spectral_pregate_skip(loss_p0, y_variance(&prob.y_eff)));
        if !skip {
            if let Some(est) = crate::spectral::spectral_estimate(sx, sy, idx.len()) {
                let mut cand = theta0.clone();
                for (&i, &v) in idx.iter().zip(&est) {
                    cand[i] = v;
                }
                if let Some(o) = &opts {
                    for &i in idx {
                        let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
                        cand[i] =
                            cand[i].clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
                    }
                }
                let loss_p0 = pregate_loss_p0.unwrap_or_else(|| {
                    let mut buf = vec![0.0; prob.m];
                    let sse_p0 = prob.residual(&theta0, &mut buf);
                    prob.loss(sse_p0)
                });
                let mut buf = vec![0.0; prob.m];
                let sse_cand = prob.residual(&cand, &mut buf);
                let loss_cand = prob.loss(sse_cand);
                if spectral_candidate_accepted(&cand, loss_cand, loss_p0) {
                    theta0 = cand;
                    // theta0 changed: the shared pre-gate loss is stale
                    // (only the struct pre-gate reads it after this point).
                    #[cfg(feature = "struct-init")]
                    {
                        pregate_loss_p0 = None;
                    }
                }
            }
        }
    }
    #[cfg(feature = "struct-init")]
    let (struct_candidate, struct_loss_p0) = match &struct_data {
        Some((sx, sy, sw)) => {
            // Reuse the shared pre-gate loss when theta0 is unchanged since
            // it was taken; re-evaluate after a spectral start replaced it.
            let loss_p0 = pregate_loss_p0.unwrap_or_else(|| {
                let mut buf = vec![0.0; prob.m];
                let sse_p0 = prob.residual(&theta0, &mut buf);
                prob.loss(sse_p0)
            });
            let scale = y_variance(&prob.y_eff);
            let work = prob.m.saturating_mul(prob.p);
            let cand = if struct_pregate_skip(loss_p0, scale, work) {
                None
            } else {
                c.struct_init
                    .as_ref()
                    .and_then(|si| crate::structinit::estimate(si, &theta0, sx, sy, sw.as_deref()))
            };
            (cand, Some(loss_p0))
        }
        None => (None, None),
    };
    #[cfg(feature = "struct-init")]
    if let Some(mut cand) = struct_candidate {
        if let Some(o) = &opts {
            for (i, v) in cand.iter_mut().enumerate() {
                let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
                *v = v.clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
            }
        }
        let mut buf = vec![0.0; prob.m];
        let sse_cand = prob.residual(&cand, &mut buf);
        let loss_cand = prob.loss(sse_cand);
        // Reuse the pre-gate loss at theta0 (theta0 is unchanged since).
        let loss_p0 = struct_loss_p0.unwrap_or(f64::INFINITY);
        if cand.iter().all(|v| v.is_finite()) && loss_cand.is_finite() && loss_cand < loss_p0 {
            theta0 = cand;
        }
    }
    #[cfg(feature = "lin-init")]
    let lin_candidate = lin_data.as_ref().and_then(|(y, w)| {
        crate::lininit::linearised_start_gated(
            &mut prob,
            y,
            w.as_deref(),
            crate::lininit::structural_gate(&c.f),
        )
    });
    // Loss guard: clamp the candidate into any bound box, then accept it
    // only if finite, strictly better than the start it would replace,
    // and better by the hardened relative margin
    // `LIN_INIT_ACCEPT_RATIO` — a merely-better initial loss is not
    // enough evidence that the candidate sits in a better basin (the
    // measured sin_mixture false accept beat far starts by factors of
    // only 0.12..0.91 in loss; genuine coupled_tanh candidates improve
    // by >= ~21 orders of magnitude). One residual each; otherwise
    // theta0 is kept untouched.
    #[cfg(feature = "lin-init")]
    if let Some(mut cand) = lin_candidate {
        if let Some(o) = &opts {
            for (i, v) in cand.iter_mut().enumerate() {
                let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
                *v = v.clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
            }
        }
        let mut buf = vec![0.0; prob.m];
        let sse_cand = prob.residual(&cand, &mut buf);
        let loss_cand = prob.loss(sse_cand);
        let sse_p0 = prob.residual(&theta0, &mut buf);
        let loss_p0 = prob.loss(sse_p0);
        if cand.iter().all(|v| v.is_finite())
            && loss_cand.is_finite()
            && loss_cand < loss_p0
            && loss_cand <= crate::constants::LIN_INIT_ACCEPT_RATIO * loss_p0
        {
            theta0 = cand;
        }
    }
    let mut tr = Tracker::new(
        options.budget_ms - t0.elapsed().as_secs_f64() * 1e3,
        prob.inv_scale,
    );
    tr.record_history = options.record_history;
    let status = catch_unwind(AssertUnwindSafe(|| match &opts {
        Some(opts) => fit_with(&mut prob, &theta0, &mut tr, opts),
        None => fit(&mut prob, &theta0, &mut tr),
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
    Ok(FitResult {
        names: c.params.clone(),
        params: tr.best_theta.unwrap_or(theta0),
        loss,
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

/// When true, a batch whose effective thread count is 1 runs in the calling
/// thread instead of spawning a worker behind per-job mutex slots. Measured
/// (`bench/trigexplore/fitbench/src/bin/poolbench.rs`, Apple M5 Pro): the
/// spawned-thread path costs ~16 us of spawn plus per-job mutex and
/// cold-cache effects — 10-30% of batch wall for tiny fits (3-9 us/job),
/// recovered almost entirely by the in-place loop (1.1-1.3x at N=1000,
/// bit-identical results). Effective thread count >= 2 keeps the dynamic
/// mutex-slot path below unchanged: static per-thread queues measured at
/// parity on homogeneous batches and 0.47x on an adversarial heterogeneous
/// batch (lost work stealing), so they are not used. Set to false to
/// restore the original spawned-thread behaviour for every thread count.
const BATCH_SINGLE_THREAD_IN_PLACE: bool = true;

/// Run `jobs` on `threads` threads, results in job order. Each job's budget starts when a thread
/// picks it up. `done` counts finished jobs; setting `cancel` stops picking up new ones (their
/// results are `Err("cancelled")`). With an effective thread count of 1 the jobs run
/// sequentially in the calling thread (see `BATCH_SINGLE_THREAD_IN_PLACE`).
pub fn fit_many(
    jobs: Vec<FitJob>,
    threads: usize,
    done: &AtomicUsize,
    cancel: &AtomicBool,
) -> Vec<Result<FitResult, String>> {
    let mut models = HashMap::new();
    let prep: Vec<_> = jobs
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
            (model, data, options)
        })
        .collect();
    let effective = threads.clamp(1, prep.len().max(1));
    if BATCH_SINGLE_THREAD_IN_PLACE && effective == 1 {
        let n = prep.len();
        let mut results = Vec::with_capacity(n);
        for (model, data, options) in prep {
            if cancel.load(Ordering::Relaxed) {
                results.extend((results.len()..n).map(|_| Err("cancelled".into())));
                return results;
            }
            results.push(model.and_then(|c| c.fit(data, &options)));
            done.fetch_add(1, Ordering::Relaxed);
        }
        return results;
    }
    let slots: Vec<_> = prep.into_iter().map(|j| Mutex::new(Some(j))).collect();
    let results: Vec<_> = slots
        .iter()
        .map(|_| Mutex::new(Err("cancelled".into())))
        .collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..effective {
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

    #[cfg(feature = "lin-init")]
    #[test]
    fn linear_init_defaults_off() {
        assert!(!FitOptions::default().linear_init);
        assert!(!FitOptions::new(5.0, false).linear_init);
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

    fn options(lower: Option<Vec<f64>>, upper: Option<Vec<f64>>) -> FitOptions {
        FitOptions {
            budget_ms: 200.0,
            record_history: false,
            lower,
            upper,
            ..FitOptions::default()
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

    #[cfg(feature = "struct-init")]
    #[test]
    fn struct_init_far_lorentzian_converges_in_few_steps() {
        let truth = [2.0, 0.5, 0.08, 0.2];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] / (1.0 + ((xi - truth[1]) / truth[2]).powi(2)) + truth[3])
            .collect();
        let c = compile("a/(1 + (-b + x)**2/c**2) + d", &["x".into()], None).unwrap();
        let data = Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![0.85, 0.9, 0.11, 0.0]),
        };
        let o = c
            .fit(
                data,
                &FitOptions {
                    budget_ms: 100.0,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        for (got, want) in o.params.iter().zip(truth) {
            assert!((got - want).abs() < 1e-6, "{o:?}");
        }
        assert!(
            o.steps <= 15,
            "structural start should need few steps: {o:?}"
        );
    }

    #[cfg(feature = "struct-init")]
    #[test]
    fn struct_init_far_two_peak_mixture_converges_in_few_steps() {
        let truth = [1.5, 0.30, 0.07, 1.2, 0.68, 0.08, 0.15];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0] * (-((xi - truth[1]) / truth[2]).powi(2)).exp()
                    + truth[3] / (1.0 + ((xi - truth[4]) / truth[5]).powi(2))
                    + truth[6]
            })
            .collect();
        let c = compile(
            "a*exp(-((x-b)/c)**2) + d/(1+((x-e)/f)**2) + g",
            &["x".into()],
            None,
        )
        .unwrap();
        let data = Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![0.6, 0.62, 0.15, 0.8, 0.32, 0.17, 0.0]),
        };
        let o = c
            .fit(
                data,
                &FitOptions {
                    budget_ms: 100.0,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        for (got, want) in o.params.iter().zip(truth) {
            assert!((got - want).abs() < 1e-6, "{o:?}");
        }
        assert!(
            o.steps <= 15,
            "structural start should need few steps: {o:?}"
        );
    }

    #[cfg(feature = "struct-init")]
    #[test]
    fn struct_init_far_wrapped_double_gaussian_converges_in_few_steps() {
        // Stringer double_gaussian form: shared width, antipodal centre
        // m+pi, wrapped differences (bench/suites/stringer2019.py).
        let pi = std::f64::consts::PI;
        // First-appearance order in the expression string: b, a1, m, s, a2.
        let truth = [0.2, 2.0, 1.0, 0.4, 1.1];
        let x: Vec<f64> = (0..256).map(|i| 2.0 * pi * i as f64 / 255.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0]
                    + truth[1]
                        * (-0.5 * (crate::special::wrap(xi - truth[2]) / truth[3]).powi(2)).exp()
                    + truth[4]
                        * (-0.5 * (crate::special::wrap(xi - truth[2] - pi) / truth[3]).powi(2))
                            .exp()
            })
            .collect();
        let expr =
            format!("b + a1*exp(-0.5*(wrap(x-m)/s)^2) + a2*exp(-0.5*(wrap(x-m-{pi:.17e})/s)^2)");
        let c = compile(&expr, &["x".into()], None).unwrap();
        let data = Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![0.05, 0.7, 2.4, 0.9, 0.6]),
        };
        let o = c
            .fit(
                data,
                &FitOptions {
                    budget_ms: 100.0,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        for (got, want) in o.params.iter().zip(truth) {
            assert!((got - want).abs() < 1e-6, "{o:?}");
        }
        assert!(
            o.steps <= 15,
            "structural start should need few steps: {o:?}"
        );
    }

    #[cfg(feature = "struct-init")]
    #[test]
    fn struct_init_far_am_carrier_converges_in_few_steps() {
        // Frontier case shapes/am_carrier/0/far (truth/p0 from the gate
        // workload, as embedded in shapesfrontier.rs).
        let truth = [
            0.921427987216327,
            0.44881737688359813,
            7.725938513779017,
            48.111350633693355,
        ];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (1.0 + truth[1] * (truth[2] * xi).cos()) * (truth[3] * xi).sin())
            .collect();
        let c = compile("a*(b*cos(c*x) + 1)*sin(d*x)", &["x".into()], None).unwrap();
        let data = Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![
                1.4704455420022633,
                0.7058580595681727,
                8.000794614136769,
                74.38508905942746,
            ]),
        };
        let o = c
            .fit(
                data,
                &FitOptions {
                    budget_ms: 100.0,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        for (got, want) in o.params.iter().zip(truth) {
            assert!((got - want).abs() < 1e-6, "{o:?}");
        }
        assert!(
            o.steps <= 15,
            "structural start should need few steps: {o:?}"
        );
    }

    #[cfg(feature = "struct-init")]
    #[test]
    fn struct_init_far_chirp_converges_to_canonical_in_few_steps() {
        // Frontier case shapes/chirp/0/far; the literal (non-orbit) check
        // requires the a ≥ 0 representative, which all truth values have.
        let truth = [
            0.8966674388631729,
            6.798020166379289,
            17.163519356036588,
            0.33934967976952857,
        ];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (truth[1] * xi + truth[2] * xi * xi + truth[3]).sin())
            .collect();
        let c = compile("a*sin(b*x + c*x**2 + d)", &["x".into()], None).unwrap();
        let data = Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![
                1.2221858058162982,
                5.3125387314522134,
                14.797902782168073,
                0.23236269823288047,
            ]),
        };
        let o = c
            .fit(
                data,
                &FitOptions {
                    budget_ms: 100.0,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        assert!(o.params[0] > 0.0, "canonical orbit: {o:?}");
        for (got, want) in o.params.iter().zip(truth) {
            assert!((got - want).abs() < 1e-6, "{o:?}");
        }
        assert!(
            o.steps <= 15,
            "structural start should need few steps: {o:?}"
        );
    }

    #[cfg(feature = "struct-init")]
    #[test]
    fn struct_init_far_gompertz_converges_in_few_steps() {
        // shapes.py gompertz form and centre.
        let truth = [2.0, 5.0, 4.0, 0.1];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (-truth[1] * (-truth[2] * xi).exp()).exp() + truth[3])
            .collect();
        let c = compile("a*exp(-b*exp(-c*x))+d", &["x".into()], None).unwrap();
        let data = Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![0.9, 8.0, 1.5, 0.0]),
        };
        let o = c
            .fit(
                data,
                &FitOptions {
                    budget_ms: 100.0,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        for (got, want) in o.params.iter().zip(truth) {
            assert!((got - want).abs() < 1e-6, "{o:?}");
        }
        assert!(
            o.steps <= 15,
            "structural start should need few steps: {o:?}"
        );
    }

    #[cfg(feature = "struct-init")]
    #[test]
    fn struct_init_far_logistic_converges_in_few_steps() {
        // Gate synthetic sigmoid form.
        let truth = [1.6, 1.3, 0.9, 0.15];
        let x: Vec<f64> = (0..161).map(|i| 2.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] / (1.0 + (-truth[1] * (xi - truth[2])).exp()) + truth[3])
            .collect();
        let c = compile("a/(1+exp(-b*(x-c))) + d", &["x".into()], None).unwrap();
        let data = Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![0.8, 0.5, 0.3, 0.0]),
        };
        let o = c
            .fit(
                data,
                &FitOptions {
                    budget_ms: 100.0,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        for (got, want) in o.params.iter().zip(truth) {
            assert!((got - want).abs() < 1e-6, "{o:?}");
        }
        assert!(
            o.steps <= 15,
            "structural start should need few steps: {o:?}"
        );
    }

    #[cfg(feature = "struct-init")]
    #[test]
    fn struct_init_far_ecoli_gompertz_converges_in_few_steps() {
        // ecoli_growth gompertz form; params appear as b, a, s, c with
        // s = ln(k). The far start mirrors the suite's displaced start.
        let truth = [0.08, 0.85, 0.55f64.ln(), 4.2];
        let x: Vec<f64> = (0..161).map(|i| 12.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] + truth[1] * (-((-truth[2].exp()) * (xi - truth[3])).exp()).exp())
            .collect();
        let c = compile("b + a*exp(-exp(-exp(s)*(x-c)))", &["x".into()], None).unwrap();
        let data = Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![0.08, 0.425, 0.55f64.ln() - 1.0, 7.2]),
        };
        let o = c
            .fit(
                data,
                &FitOptions {
                    budget_ms: 100.0,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(o.status, "converged", "{o:?}");
        for (got, want) in o.params.iter().zip(truth) {
            assert!((got - want).abs() < 1e-6, "{o:?}");
        }
        assert!(
            o.steps <= 15,
            "structural start should need few steps: {o:?}"
        );
    }

    #[cfg(feature = "struct-init")]
    #[test]
    fn struct_pregate_skips_only_already_good_starts() {
        // Already explaining >=99% of the target variance: skip.
        assert!(struct_pregate_skip(0.005, 1.0, 10_000));
        assert!(struct_pregate_skip(0.01, 1.0, 10_000));
        // Mediocre start (the measured rescued/overlap zone): run.
        assert!(!struct_pregate_skip(0.5, 1.0, 10_000));
        // Non-finite start loss: always run (estimator may rescue it).
        assert!(!struct_pregate_skip(f64::NAN, 1.0, 10_000));
        assert!(!struct_pregate_skip(f64::INFINITY, 1.0, 10_000));
        // Zero-variance targets: only an exactly-zero loss skips.
        assert!(struct_pregate_skip(0.0, 0.0, 10_000));
        assert!(!struct_pregate_skip(1e-30, 0.0, 10_000));
        // Work gate is shipped disabled: tiny work alone never skips.
        assert!(!struct_pregate_skip(0.5, 1.0, 0));
    }

    #[cfg(feature = "spectral-init")]
    #[test]
    fn spectral_pregate_skips_only_already_good_starts() {
        // At (or below) the calibrated fraction of target variance: skip.
        let at = crate::constants::SPECTRAL_PREGATE_RATIO;
        assert!(spectral_pregate_skip(0.0, 1.0));
        assert!(spectral_pregate_skip(at, 1.0));
        assert!(!spectral_pregate_skip(at * 10.0, 1.0));
        // Mediocre start (the measured rescued/overlap zone): run.
        assert!(!spectral_pregate_skip(0.5, 1.0));
        // Non-finite start loss: always run (estimator may rescue it).
        assert!(!spectral_pregate_skip(f64::NAN, 1.0));
        assert!(!spectral_pregate_skip(f64::INFINITY, 1.0));
        // Zero-variance targets: only an exactly-zero loss skips.
        assert!(spectral_pregate_skip(0.0, 0.0));
        assert!(!spectral_pregate_skip(1e-30, 0.0));
    }

    #[cfg(feature = "spectral-init")]
    #[test]
    fn spectral_candidate_guard_requires_strict_improvement() {
        // Strictly better finite candidate: accept.
        assert!(spectral_candidate_accepted(&[1.0, 2.0], 0.5, 1.0));
        // Equal or worse: reject (the XPS-width harm case).
        assert!(!spectral_candidate_accepted(&[1.0, 2.0], 1.0, 1.0));
        assert!(!spectral_candidate_accepted(&[1.0, 2.0], 2.0, 1.0));
        // Non-finite candidate value or loss: reject.
        assert!(!spectral_candidate_accepted(&[1.0, f64::NAN], 0.5, 1.0));
        assert!(!spectral_candidate_accepted(&[1.0, 2.0], f64::NAN, 1.0));
        assert!(!spectral_candidate_accepted(
            &[1.0, 2.0],
            f64::INFINITY,
            1.0
        ));
        // Non-finite caller loss (pre-gate always runs the estimator):
        // any finite candidate beats it.
        assert!(spectral_candidate_accepted(&[1.0, 2.0], 0.5, f64::NAN));
        assert!(spectral_candidate_accepted(&[1.0, 2.0], 0.5, f64::INFINITY));
    }

    #[cfg(feature = "spectral-init")]
    #[test]
    fn spectral_guard_rejects_worse_seed_and_accepts_better_seed() {
        // y = 1.3*sin(5x) + 0.4 under a*sin(b*x+c)+d.
        let x: Vec<f64> = (0..64).map(|i| i as f64 / 63.0).collect();
        let y: Vec<f64> = x.iter().map(|&xi| 1.3 * (5.0 * xi).sin() + 0.4).collect();
        let c = compile("a*sin(b*x+c)+d", &["x".into()], None).unwrap();
        let fit = |p0: Vec<f64>, spectral_init: Option<Vec<usize>>| {
            c.fit(
                Data {
                    x: vec![x.clone()],
                    y: y.clone(),
                    w: None,
                    p0: Some(p0),
                },
                &FitOptions {
                    budget_ms: 1000.0,
                    spectral_init,
                    ..FitOptions::default()
                },
            )
            .unwrap()
        };
        // Misdeclared index: the phase c is seeded with the estimated
        // frequency (~5), a far worse start than p0's c=0 at b=4.5. The
        // guard must keep p0, so the guarded fit is bit-identical to the
        // default fit (same trajectory, steps and parameters).
        let plain = fit(vec![1.0, 4.5, 0.0, 0.0], None);
        let guarded = fit(vec![1.0, 4.5, 0.0, 0.0], Some(vec![2]));
        assert_eq!(guarded.status, "converged", "{guarded:?}");
        assert_eq!(guarded.params, plain.params);
        assert_eq!(guarded.steps, plain.steps);
        assert_eq!(guarded.nfev, plain.nfev);
        // Correctly declared index: the frequency estimate (~5) beats the
        // far start b=1 strictly and is accepted, converging to the truth
        // in few steps.
        let accepted = fit(vec![1.0, 1.0, 0.0, 0.0], Some(vec![1]));
        assert_eq!(accepted.status, "converged", "{accepted:?}");
        for (got, want) in accepted.params.iter().zip([1.3, 5.0, 0.0, 0.4]) {
            assert!((got - want).abs() < 1e-6, "{accepted:?}");
        }
        assert!(accepted.steps <= 15, "seeded start: {accepted:?}");
    }

    #[cfg(feature = "lin-init")]
    #[test]
    fn lin_init_eligible_skips_purely_linear_and_small_models() {
        // p >= LIN_INIT_MIN_P with a nonlinear parameter: eligible.
        assert!(lin_init_eligible(true, 16, 15));
        assert!(lin_init_eligible(true, 99, 0));
        // Purely linear (c.linear.len() == p): never probe.
        assert!(!lin_init_eligible(true, 16, 16));
        assert!(!lin_init_eligible(true, 99, 99));
        // Below the p gate or not requested: never probe.
        assert!(!lin_init_eligible(true, 15, 0));
        assert!(!lin_init_eligible(false, 99, 0));
    }

    #[cfg(feature = "lin-init")]
    #[test]
    fn linear_init_purely_linear_fit_is_the_exact_solve() {
        // p=20 purely linear cosine design (well-conditioned): VarPro/
        // linear route is exact from any start, and the probe must be
        // skipped (see eligibility test).
        let p = 20usize;
        let names: Vec<String> = (0..p).map(|j| format!("t{j}")).collect();
        let pi = std::f64::consts::PI;
        let expr = names
            .iter()
            .enumerate()
            .map(|(j, n)| format!("{n}*cos({:.17e}*x)", j as f64 * pi))
            .collect::<Vec<_>>()
            .join(" + ");
        let c = compile(&expr, &["x".into()], Some(&names)).unwrap();
        assert_eq!(c.linear.len(), p);
        let x: Vec<f64> = (0..128).map(|i| i as f64 / 127.0).collect();
        let truth: Vec<f64> = (0..p).map(|j| ((j % 5) as f64 - 2.0) * 0.3).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth
                    .iter()
                    .enumerate()
                    .map(|(j, &t)| t * (j as f64 * pi * xi).cos())
                    .sum()
            })
            .collect();
        let r = c
            .fit(
                Data {
                    x: vec![x],
                    y,
                    w: None,
                    p0: Some(vec![0.0; p]),
                },
                &FitOptions {
                    budget_ms: 100.0,
                    linear_init: true,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        assert_eq!(r.nfev, 1, "{r:?}");
        for (got, want) in r.params.iter().zip(&truth) {
            assert!((got - want).abs() < 1e-6, "{r:?}");
        }
    }

    #[cfg(any(feature = "spectral-init", feature = "struct-init"))]
    #[test]
    fn y_variance_matches_population_variance() {
        assert!((y_variance(&[1.0, 2.0, 3.0]) - 2.0 / 3.0).abs() < 1e-15);
        assert_eq!(y_variance(&[5.0, 5.0]), 0.0);
        assert_eq!(y_variance(&[]), 0.0);
    }
}
