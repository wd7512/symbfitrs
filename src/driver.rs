//! Stable single-start API. See [`crate::advanced`] for additional fit controls.
use std::sync::atomic::{AtomicBool, AtomicUsize};

use crate::advanced;
pub use crate::advanced::{compile, CompiledModel, FitModel};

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
        Self {
            budget_ms: 5.0,
            record_history: false,
            lower: None,
            upper: None,
        }
    }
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
        self.fit_advanced(data.into(), &options.clone().into())
            .map(Into::into)
    }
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
    let jobs = jobs
        .into_iter()
        .map(|j| advanced::FitJob {
            model: j.model,
            data: j.data.into(),
            options: j.options.into(),
        })
        .collect();
    advanced::fit_many(jobs, threads, done, cancel)
        .into_iter()
        .map(|r| r.map(Into::into))
        .collect()
}

impl From<Data> for advanced::Data {
    fn from(d: Data) -> Self {
        Self {
            x: d.x,
            y: d.y,
            w: d.w,
            p0: d.p0,
            starts: Vec::new(),
        }
    }
}

impl From<FitOptions> for advanced::FitOptions {
    fn from(o: FitOptions) -> Self {
        Self {
            budget_ms: o.budget_ms,
            record_history: o.record_history,
            lower: o.lower,
            upper: o.upper,
            ..Self::default()
        }
    }
}

impl From<advanced::FitResult> for FitResult {
    fn from(r: advanced::FitResult) -> Self {
        Self {
            names: r.names,
            params: r.params,
            loss: r.loss,
            status: r.status,
            message: r.message,
            nfev: r.nfev,
            time_ms: r.time_ms,
            steps: r.steps,
            n_nonfinite: r.n_nonfinite,
            history_ms: r.history_ms,
            history_loss: r.history_loss,
        }
    }
}
