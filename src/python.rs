//! Python bindings (`symbfitrs._core`). Arrays cross as native-endian float64 bytes, so the
//! module needs only the stable ABI; `python/symbfitrs` wraps it in the public API.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::problem::Transform;
use crate::{driver, tape, Data, FitJob, FitOptions, FitResult, Model as RustModel};

fn f64s(b: &[u8]) -> PyResult<Vec<f64>> {
    match b.as_chunks::<8>() {
        (words, []) => Ok(words.iter().map(|w| f64::from_ne_bytes(*w)).collect()),
        _ => Err(PyValueError::new_err("array buffer is not float64")),
    }
}

/// x columns, y, weights (float64 bytes) and p0.
type RawData = (Vec<Vec<u8>>, Vec<u8>, Option<Vec<u8>>, Option<Vec<f64>>);
type RawBounds = (Vec<f64>, Vec<f64>);
type RawOptions = (
    Option<f64>,
    Option<usize>,
    Option<usize>,
    bool,
    Option<f64>,
    Option<f64>,
    Option<f64>,
);
type RawJob = (
    Option<Py<Model>>,
    String,
    Vec<String>,
    RawData,
    Option<RawBounds>,
);

fn data((x, y, w, p0): RawData) -> PyResult<Data> {
    Ok(Data {
        x: x.iter().map(|c| f64s(c)).collect::<PyResult<_>>()?,
        y: f64s(&y)?,
        w: w.map(|w| f64s(&w)).transpose()?,
        p0,
    })
}

type Stats = (usize, f64, usize, usize, Option<(Vec<f64>, Vec<f64>)>);
type PyOutcome<'py> = (
    Vec<String>,
    Vec<f64>,
    f64,
    Bound<'py, PyString>,
    String,
    Bound<'py, PyString>,
    Stats,
);

/// Cached Python strings for the known `status` values, so a fit does not
/// allocate a fresh string for it on every call; unknown values fall back
/// to a fresh string with the same value.
fn status_str<'py>(py: Python<'py>, status: &str) -> Bound<'py, PyString> {
    match status {
        "converged" => pyo3::intern!(py, "converged").clone(),
        "stalled" => pyo3::intern!(py, "stalled").clone(),
        "deadline" => pyo3::intern!(py, "deadline").clone(),
        "max_iterations" => pyo3::intern!(py, "max_iterations").clone(),
        "max_nfev" => pyo3::intern!(py, "max_nfev").clone(),
        "failure" => pyo3::intern!(py, "failure").clone(),
        other => PyString::new(py, other),
    }
}

/// Cached Python strings for the known `reason` values (see `status_str`).
fn reason_str<'py>(py: Python<'py>, reason: &str) -> Bound<'py, PyString> {
    match reason {
        "" => pyo3::intern!(py, "").clone(),
        "ftol" => pyo3::intern!(py, "ftol").clone(),
        "xtol" => pyo3::intern!(py, "xtol").clone(),
        "gtol" => pyo3::intern!(py, "gtol").clone(),
        "exact" => pyo3::intern!(py, "exact").clone(),
        "linear" => pyo3::intern!(py, "linear").clone(),
        other => PyString::new(py, other),
    }
}

fn out<'py>(py: Python<'py>, r: FitResult) -> PyOutcome<'py> {
    let history = (!r.history_ms.is_empty()).then_some((r.history_ms, r.history_loss));
    let stats = (r.nfev, r.time_ms, r.steps, r.n_nonfinite, history);
    (
        r.names,
        r.params,
        r.loss,
        status_str(py, r.status),
        r.message,
        reason_str(py, r.reason),
        stats,
    )
}

#[pyclass(frozen, module = "symbfitrs._core")]
struct Model(Arc<RustModel>);

#[pymethods]
impl Model {
    #[getter]
    fn params(&self) -> Vec<String> {
        self.0.params.clone()
    }

    #[getter]
    fn variables(&self) -> Vec<String> {
        self.0.variables.clone()
    }

    #[getter]
    fn linear(&self) -> Vec<usize> {
        self.0.linear.clone()
    }

    fn evaluate(
        &self,
        py: Python<'_>,
        x: Vec<Vec<u8>>,
        p: Vec<f64>,
        jacobian: bool,
    ) -> PyResult<Vec<Vec<f64>>> {
        let x = x.iter().map(|c| f64s(c)).collect::<PyResult<Vec<_>>>()?;
        let m = x.first().map_or(1, Vec::len);
        if p.len() != self.0.params.len() || x.iter().any(|c| c.len() != m) {
            return Err(PyValueError::new_err(
                "inconsistent parameter count or column lengths",
            ));
        }
        py.detach(|| {
            let program = if jacobian { &self.0.fj } else { &self.0.f };
            let mut tape =
                tape::Bound::new(program.clone(), &x, m, p.len()).map_err(PyValueError::new_err)?;
            tape.eval(&p);
            let mut columns = vec![vec![0.0; m]; tape.n_outputs() - usize::from(jacobian)];
            for (i, column) in columns.iter_mut().enumerate() {
                tape.output_into(i + usize::from(jacobian), column);
            }
            Ok(columns)
        })
    }

    fn rescore(
        &self,
        py: Python<'_>,
        raw: RawData,
        candidates: Vec<Vec<f64>>,
    ) -> PyResult<Vec<(f64, f64)>> {
        let d = data(raw)?;
        py.detach(|| self.0.rescore(d, &candidates))
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (raw, budget_ms, history, lower=None, upper=None, transforms=None, ftol=None, xtol=None, gtol=None, max_iterations=None, max_nfev=None))]
    #[allow(clippy::too_many_arguments)] // the PyO3 signature mirrors `Model.fit`
    fn fit<'py>(
        &self,
        py: Python<'py>,
        raw: RawData,
        budget_ms: Option<f64>,
        history: bool,
        lower: Option<Vec<f64>>,
        upper: Option<Vec<f64>>,
        transforms: Option<Vec<Option<(String, f64, f64)>>>,
        ftol: Option<f64>,
        xtol: Option<f64>,
        gtol: Option<f64>,
        max_iterations: Option<usize>,
        max_nfev: Option<usize>,
    ) -> PyResult<PyOutcome<'py>> {
        let d = data(raw)?;
        let transforms = transforms
            .map(|s| {
                s.into_iter()
                    .map(|t| match t {
                        None => Ok(None),
                        Some((kind, ..)) if kind == "log" => Ok(Some(Transform::Log)),
                        Some((kind, lo, hi)) if kind == "logit" => {
                            Ok(Some(Transform::Logit(lo, hi)))
                        }
                        Some((kind, ..)) => {
                            Err(PyValueError::new_err(format!("unknown transform {kind:?}")))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        py.detach(|| {
            self.0.fit(
                d,
                &FitOptions {
                    budget_ms: budget_ms.unwrap_or(f64::INFINITY),
                    max_iterations,
                    max_nfev,
                    record_history: history,
                    lower,
                    upper,
                    transforms,
                    ftol,
                    xtol,
                    gtol,
                },
            )
        })
        .map(|r| out(py, r))
        .map_err(PyValueError::new_err)
    }
}

#[pyfunction]
#[pyo3(signature = (expr, variables, params=None))]
fn compile(expr: &str, variables: Vec<String>, params: Option<Vec<String>>) -> PyResult<Model> {
    driver::compile(expr, &variables, params.as_deref())
        .map(|c| Model(Arc::new(c)))
        .map_err(PyValueError::new_err)
}

fn raw_jobs(
    jobs: Vec<RawJob>,
    (budget_ms, max_iterations, max_nfev, record_history, ftol, xtol, gtol): RawOptions,
) -> PyResult<Vec<FitJob>> {
    jobs.into_iter()
        .map(|(model, expr, variables, raw, bounds)| {
            let model = match model {
                Some(m) => driver::FitModel::Compiled(m.get().0.clone()),
                None => driver::FitModel::Expression(expr, variables),
            };
            let data = data(raw)?;
            let (lower, upper) =
                bounds.map_or((None, None), |(lower, upper)| (Some(lower), Some(upper)));
            let mut options = FitOptions::new(budget_ms.unwrap_or(f64::INFINITY), record_history);
            (options.max_iterations, options.max_nfev) = (max_iterations, max_nfev);
            (options.lower, options.upper) = (lower, upper);
            (options.ftol, options.xtol, options.gtol) = (ftol, xtol, gtol);
            Ok(FitJob {
                model,
                data,
                options,
            })
        })
        .collect()
}

/// Jobs are (expression or compiled model, variables, data, bounds); results in job order, each
/// (outcome tuple, "") or (None, error). `progress(n)` is called with the number of newly
/// finished jobs.
#[pyfunction]
#[pyo3(signature = (jobs, options, threads, progress=None))]
fn fit_many(
    py: Python<'_>,
    jobs: Vec<RawJob>,
    options: RawOptions,
    threads: usize,
    progress: Option<Py<PyAny>>,
) -> PyResult<Vec<(Option<PyOutcome<'_>>, String)>> {
    let n = jobs.len();
    let jobs = raw_jobs(jobs, options)?;
    let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
    let (completed, wake) = (Mutex::new(false), Condvar::new());
    let mut interrupt: Option<PyErr> = None;
    let results = py.detach(|| {
        std::thread::scope(|s| {
            let worker = s.spawn(|| {
                let results = driver::fit_many(jobs, threads, &done, &cancel);
                *completed.lock().unwrap() = true;
                wake.notify_one();
                results
            });
            let mut reported = 0;
            loop {
                let finished = worker.is_finished() || *completed.lock().unwrap();
                let d = done.load(Ordering::Relaxed);
                let err = Python::attach(|py| -> PyResult<()> {
                    py.check_signals()?;
                    if let (Some(cb), true) = (&progress, d > reported) {
                        cb.call1(py, (d - reported,))?;
                    }
                    Ok(())
                });
                reported = d;
                if let Err(e) = err {
                    cancel.store(true, Ordering::Relaxed);
                    interrupt.get_or_insert(e);
                }
                if finished || reported == n {
                    return worker.join().expect("fit_many worker panicked");
                }
                drop(wake.wait_timeout_while(
                    completed.lock().unwrap(),
                    Duration::from_millis(20),
                    |done| !*done,
                ));
            }
        })
    });
    interrupt.map_or(Ok(()), Err)?;
    Ok(results
        .into_iter()
        .map(|r| match r {
            Ok(o) => (Some(out(py, o)), String::new()),
            Err(e) => (None, e),
        })
        .collect())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add_function(wrap_pyfunction!(compile, m)?)?;
    m.add_function(wrap_pyfunction!(fit_many, m)?)?;
    // The rank cut-off, for the Python diagnostics: one value, defined in src/constants.rs.
    m.add("RANK_RTOL", crate::constants::RANK_RTOL)?;
    Ok(())
}
