//! Per-fit bookkeeping shared by every solver: the cooperative deadline, best-so-far
//! parameters (timestamped, no late credit at checkpoints), evaluation counters and the
//! compressed loss history (first value + every strict improvement).

use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    Deadline,
}

pub type Res<T> = Result<T, Stop>;

pub struct Tracker {
    t0: Instant,
    deadline_ns: u64,
    pub(crate) inv_scale: f64,
    pub best_loss: f64,
    pub best_theta: Option<Vec<f64>>,
    pub hist_t_ms: Vec<f64>,
    pub hist_loss: Vec<f64>,
    pub nfev: usize,
    pub steps: usize,
    pub record_history: bool,
    /// Tracing and the step limit, decided once per fit: `None` (the default) keeps both out
    /// of every evaluation and step, and costs one pointer in the tracker.
    pub observer: Option<Box<Observer>>,
    pub n_nonfinite: usize,
}

/// Optional per-fit observation: the accepted iterates (start first) and a step limit.
#[derive(Default)]
pub struct Observer {
    pub trace: Option<Vec<Vec<f64>>>,
    pub max_steps: Option<usize>,
}

impl Observer {
    /// `None` when neither is asked for: the solvers then run without observation.
    pub fn new(trace: bool, max_steps: Option<usize>) -> Option<Box<Observer>> {
        (trace || max_steps.is_some()).then(|| {
            Box::new(Observer {
                trace: trace.then(Vec::new),
                max_steps,
            })
        })
    }
}

impl Tracker {
    pub fn new(deadline_ms: f64, inv_scale: f64) -> Tracker {
        Tracker {
            t0: Instant::now(),
            deadline_ns: (deadline_ms * 1e6) as u64,
            inv_scale,
            best_loss: f64::INFINITY,
            best_theta: None,
            hist_t_ms: Vec::new(),
            hist_loss: Vec::new(),
            nfev: 0,
            steps: 0,
            record_history: true,
            observer: None,
            n_nonfinite: 0,
        }
    }

    #[inline]
    pub fn elapsed_ns(&self) -> u64 {
        self.t0.elapsed().as_nanos() as u64
    }

    /// Cooperative deadline check, done before starting any evaluation.
    #[inline]
    pub fn check(&self) -> Res<()> {
        if self.elapsed_ns() >= self.deadline_ns {
            Err(Stop::Deadline)
        } else {
            Ok(())
        }
    }

    /// Count a residual evaluation, after the deadline check.
    #[inline]
    pub fn timed<T>(&mut self, f: impl FnOnce() -> T) -> Res<T> {
        self.check()?;
        self.nfev += 1;
        Ok(f())
    }

    /// Whether this fit records its accepted iterates.
    pub fn tracing(&self) -> bool {
        self.observer.as_ref().is_some_and(|o| o.trace.is_some())
    }

    /// Trace an accepted iterate (full parameters). Only observed fits call this: the
    /// evaluation path (`record`) never looks at the observer.
    pub fn trace(&mut self, theta: Vec<f64>) {
        if let Some(Observer {
            trace: Some(trace), ..
        }) = self.observer.as_deref_mut()
        {
            trace.push(theta);
        }
    }

    /// The step limit was reached (observed fits only).
    pub fn at_step_limit(&self) -> bool {
        self.observer
            .as_ref()
            .and_then(|o| o.max_steps)
            .is_some_and(|k| self.steps >= k)
    }

    /// Record a trial with full parameters `theta` and residual sum of squares `sse`.
    pub fn record(&mut self, theta: &[f64], sse: f64) -> f64 {
        let loss = sse * self.inv_scale;
        if !loss.is_finite() {
            self.n_nonfinite += 1;
            return loss;
        }
        if loss < self.best_loss {
            if self.record_history {
                self.hist_t_ms.push(self.elapsed_ns() as f64 / 1e6);
                self.hist_loss.push(loss);
            }
            self.best_loss = loss;
            match &mut self.best_theta {
                Some(b) if b.len() == theta.len() => b.copy_from_slice(theta),
                _ => self.best_theta = Some(theta.to_vec()),
            }
        }
        loss
    }
}
