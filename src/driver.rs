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
    /// Linearisation start (opt-in, default `false`): the driver first
    /// inspects the compiled model's output register structurally
    /// (`lininit::structural_gate`): only a literal link
    /// (identity/tanh/sin/exp/sigmoid) of an affine-in-parameters argument
    /// is eligible at all — a black-box affinity check alone false-accepted
    /// on `sin_mixture` p=32 (zero Jacobian at 0 plus sigmoid clamp collapse
    /// scored residual exactly 0.0 and lost 9 strict solves; see `lininit`
    /// module docs). For an eligible model the driver probes the model and
    /// its Jacobian at `0` plus the model at one fixed pseudo-random point
    /// below `LIN_INIT_PROBES_FULL_P` parameters (three at/above it; see
    /// `lininit::affinity_probe_count`); if the structural link inverse
    /// (`g^{-1}`) makes the probed values affine in the parameters below
    /// 1e-10 on every probe, it solves that linear system for a candidate
    /// start and uses it only when its initial loss is at most
    /// `LIN_INIT_ACCEPT_RATIO` (1e-6) times the current start's loss.
    /// Ineligible models keep `p0` without spending probe evaluations:
    /// below `LIN_INIT_MIN_P` parameters, and purely linear models
    /// (every parameter linear, no nonlinear parameters) at any `p` —
    /// the linear route already solves those exactly (see
    /// `lin_init_eligible`).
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
            linear_init: false,
        }
    }
}

/// Lin-init eligibility: the probe runs only when the caller asked for
/// it, `p` clears `LIN_INIT_MIN_P`, and the model has at least one
/// nonlinear parameter. A purely linear model (`n_linear == p`, no
/// nonlinear parameters) is solved exactly by the VarPro/linear route
/// in `fit` regardless of the start, so probing it only wastes the
/// Jacobian/probe evaluations (measured 3.62x slower on purely linear
/// PSTR problems, panel v4). The structural gate alone does not skip
/// this case — an affine program passes it as `Only(Identity)` — hence
/// the check here, before any probe is spent.
fn lin_init_eligible(linear_init: bool, p: usize, n_linear: usize) -> bool {
    linear_init && p >= crate::constants::LIN_INIT_MIN_P && n_linear < p
}

/// Clamp `theta` into the bound box in `opts` (no-op when unbounded).
fn clamp_to_bounds(theta: &mut [f64], opts: &Option<Opts>) {
    if let Some(o) = opts {
        for (i, v) in theta.iter_mut().enumerate() {
            let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
            *v = v.clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
        }
    }
}

/// Linearisation start (`lin-init`): probe the bound problem for a
/// candidate start under the model's structural gate, then replace
/// `theta0` with it only when the loss guard passes — clamp into any
/// bound box, candidate finite, strictly better than the start, and
/// better by the hardened relative margin `LIN_INIT_ACCEPT_RATIO` (a
/// merely-better initial loss is not enough evidence of a better
/// basin: the measured sin_mixture false accept beat far starts by
/// factors of only 0.12..0.91 in loss; genuine coupled_tanh candidates
/// improve by ~21 or more orders of magnitude). The start loss is
/// computed here (this block's own eval), not shared with any
/// pre-gate. `lin` is `None` for ineligible fits, which keep `theta0`
/// untouched without probe evals.
fn apply_lin_start(
    prob: &mut Problem,
    c: &CompiledModel,
    theta0: &mut Vec<f64>,
    opts: &Option<Opts>,
    lin: Option<&(Vec<f64>, Option<Vec<f64>>)>,
) {
    let Some((y, w)) = lin else { return };
    let gate = crate::lininit::structural_gate(&c.f);
    let Some(mut cand) = crate::lininit::linearised_start_gated(prob, y, w.as_deref(), gate) else {
        return;
    };
    clamp_to_bounds(&mut cand, opts);
    let mut buf = vec![0.0; prob.m];
    let sse_cand = prob.residual(&cand, &mut buf);
    let loss_cand = prob.loss(sse_cand);
    let sse_p0 = prob.residual(theta0, &mut buf);
    let loss_p0 = prob.loss(sse_p0);
    if cand.iter().all(|v| v.is_finite())
        && loss_cand.is_finite()
        && loss_cand < loss_p0
        && loss_cand <= crate::constants::LIN_INIT_ACCEPT_RATIO * loss_p0
    {
        *theta0 = cand;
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
    clamp_to_bounds(&mut theta0, &opts);
    // Linearisation start (opt-in): retain targets/weights (the probe runs
    // through the bound problem below, see `lininit`; the problem binds
    // every data column, so there is no variable-count gate). Probe time
    // comes out of the fit budget via the same t0 deadline. Gated:
    // `p < LIN_INIT_MIN_P` keeps the caller's start untouched, because the
    // probe overhead dominates the sub-0.2 ms fits those small models
    // finish in (see `constants`); and a purely linear model
    // (`c.linear.len() == p`, no nonlinear parameters) keeps it untouched
    // at every `p`, because VarPro/the linear route already solves it
    // exactly — see `lin_init_eligible`.
    let lin_data = lin_init_eligible(options.linear_init, p, c.linear.len())
        .then(|| (data.y.clone(), data.w.clone()));
    let mut prob = Problem::new(c, data.x, data.y, data.w)?;
    apply_lin_start(&mut prob, c, &mut theta0, &opts, lin_data.as_ref());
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
    fn linear_init_defaults_off() {
        assert!(!FitOptions::default().linear_init);
        assert!(!FitOptions::new(5.0, false).linear_init);
    }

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
