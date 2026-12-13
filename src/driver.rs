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
    /// Opt-in spectral start: indices of the parameters that
    /// are angular frequencies (inside `sin`/`cos`) or decay rates (inside
    /// `exp(-b*x)`), in ascending order of the values expected. The fit
    /// estimates those values from the data alone (ESPRIT, falling back to
    /// Prony) and overrides the corresponding start entries. The caller
    /// declares which parameters these are — the driver does not inspect
    /// the expression — and a model mixing both kinds in one list is not
    /// supported. `None` (the default) leaves the start untouched.
    pub spectral_init: Option<Vec<usize>>,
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
            spectral_init: None,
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

/// Pre-gate decision for the spectral start: skip the estimator when the
/// start already explains the targets to `SPECTRAL_PREGATE_RATIO` of their
/// variance. A non-finite start loss always runs the estimator. See
/// `constants` for the calibration (the ratio sits below every measured
/// rv at which the estimator changed a fit).
fn spectral_pregate_skip(loss_p0: f64, scale: f64) -> bool {
    loss_p0.is_finite()
        && scale.is_finite()
        && loss_p0 <= crate::constants::SPECTRAL_PREGATE_RATIO * scale
}

/// Variance of the (weighted) targets: the scale for the spectral-start
/// pre-gate. Predicting the mean gives exactly this loss, so
/// `loss(theta0) / var` reads as "fraction of target variance the start
/// fails to explain".
fn y_variance(y_eff: &[f64]) -> f64 {
    let m = y_eff.len();
    if m == 0 {
        return 0.0;
    }
    let mean = y_eff.iter().sum::<f64>() / m as f64;
    y_eff.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / m as f64
}

// Staged-start pipeline (bounds clamp, spectral start, supervised run) sharing prob/theta0/opts.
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
    // Spectral start (opt-in): the caller declared which parameters are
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
    // runs only when the start looks bad (see `constants`). The estimator
    // inputs are cloned before the problem consumes the data (one O(m)
    // copy, only for eligible fits).
    let spectral_eligible = options.spectral_init.as_ref().is_some_and(|idx| {
        data.x.len() == 1
            && (crate::constants::SPECTRAL_MIN_P..=crate::constants::SPECTRAL_MAX_P).contains(&p)
            && !idx.is_empty()
            && idx.iter().all(|&i| i < p)
    });
    let spectral_data = spectral_eligible.then(|| {
        (
            data.x[0].clone(),
            data.y.clone(),
            options.spectral_init.clone().unwrap_or_default(),
        )
    });
    let mut prob = Problem::new(c, data.x, data.y, data.w)?;
    // Spectral pre-gate loss: one residual eval at the bounds-clamped
    // theta0, computed only when the spectral estimator is eligible.
    let pregate_loss_p0 = spectral_eligible.then(|| {
        let mut buf = vec![0.0; prob.m];
        let sse_p0 = prob.residual(&theta0, &mut buf);
        prob.loss(sse_p0)
    });
    // Spectral start (gated): run the estimator only when the
    // pre-gate loss says the caller's start looks bad.
    if let Some((sx, sy, idx)) = &spectral_data {
        let skip = pregate_loss_p0
            .is_some_and(|loss_p0| spectral_pregate_skip(loss_p0, y_variance(&prob.y_eff)));
        if !skip {
            if let Some(est) = crate::spectral::spectral_estimate(sx, sy, idx.len()) {
                for (&i, &v) in idx.iter().zip(&est) {
                    theta0[i] = v;
                }
                if let Some(o) = &opts {
                    for &i in idx {
                        let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
                        theta0[i] =
                            theta0[i].clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
                    }
                }
            }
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

    #[test]
    fn spectral_init_defaults_off() {
        assert!(FitOptions::default().spectral_init.is_none());
        assert!(FitOptions::new(5.0, false).spectral_init.is_none());
    }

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

    #[test]
    fn y_variance_matches_population_variance() {
        assert!((y_variance(&[1.0, 2.0, 3.0]) - 2.0 / 3.0).abs() < 1e-15);
        assert_eq!(y_variance(&[5.0, 5.0]), 0.0);
        assert_eq!(y_variance(&[]), 0.0);
    }
}
