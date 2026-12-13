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

/// Pre-gate decision: skip the estimator when the start already explains
/// the targets to `STRUCT_INIT_PREGATE_RATIO` of their variance, or when
/// the fit is below the (currently disabled) work threshold. A non-finite
/// start loss always runs the estimator.
// Work gate shipped disabled (STRUCT_INIT_MIN_WORK = 0, see constants); the comparison is the documented knob.
#[allow(clippy::absurd_extreme_comparisons)]
fn struct_pregate_skip(loss_p0: f64, scale: f64, work: usize) -> bool {
    (loss_p0.is_finite()
        && scale.is_finite()
        && loss_p0 <= crate::constants::STRUCT_INIT_PREGATE_RATIO * scale)
        || work < crate::constants::STRUCT_INIT_MIN_WORK
}

/// Variance of the (weighted) targets: the scale for the structural-start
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
    // Structural start: automatic when the compiled model was recognised
    // as a peak/am_carrier/chirp/growth model. Pre-gate: the problem is
    // bound first and theta0's loss (one residual eval, reused by the
    // loss guard below) is compared against
    // `STRUCT_INIT_PREGATE_RATIO * var(y_eff)`; the estimator runs only
    // when the start looks bad (see `constants`). Estimator inputs are
    // cloned before the problem consumes the data (one O(m) copy, only
    // for detected models); estimator time is charged to the same t0
    // deadline.
    let struct_detected = data.x.len() == 1
        && c.variables.len() == 1
        && c.struct_init.as_ref().is_some_and(|si| si.var == 0);
    let struct_data = struct_detected.then(|| (data.x[0].clone(), data.y.clone(), data.w.clone()));
    let mut prob = Problem::new(c, data.x, data.y, data.w)?;
    // Start loss for the pre-gate, computed only for detected models.
    let pregate_loss_p0 = struct_detected.then(|| {
        let mut buf = vec![0.0; prob.m];
        let sse_p0 = prob.residual(&theta0, &mut buf);
        prob.loss(sse_p0)
    });
    if let Some((sx, sy, sw)) = &struct_data {
        let loss_p0 = pregate_loss_p0.expect("detected models priced the start");
        let work = prob.m.saturating_mul(prob.p);
        if !struct_pregate_skip(loss_p0, y_variance(&prob.y_eff), work) {
            let cand = c
                .struct_init
                .as_ref()
                .and_then(|si| crate::structinit::estimate(si, &theta0, sx, sy, sw.as_deref()));
            if let Some(mut cand) = cand {
                if let Some(o) = &opts {
                    for (i, v) in cand.iter_mut().enumerate() {
                        let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
                        *v = v.clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
                    }
                }
                let mut buf = vec![0.0; prob.m];
                let sse_cand = prob.residual(&cand, &mut buf);
                let loss_cand = prob.loss(sse_cand);
                if cand.iter().all(|v| v.is_finite())
                    && loss_cand.is_finite()
                    && loss_cand < loss_p0
                {
                    theta0 = cand;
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
    #[test]
    fn y_variance_matches_population_variance() {
        assert!((y_variance(&[1.0, 2.0, 3.0]) - 2.0 / 3.0).abs() < 1e-15);
        assert_eq!(y_variance(&[5.0, 5.0]), 0.0);
        assert_eq!(y_variance(&[]), 0.0);
    }
}
