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
    pub n_nonfinite: usize,
    /// Non-finite-Jacobian aborts in the LM core; the snapshot fields are from the last one
    /// (`jacobian_abort_best_loss` is ∞ when no abort has happened).
    pub n_jacobian_abort: usize,
    pub jacobian_abort_best_loss: f64,
    pub jacobian_abort_steps: usize,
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
            n_nonfinite: 0,
            n_jacobian_abort: 0,
            jacobian_abort_best_loss: f64::INFINITY,
            jacobian_abort_steps: 0,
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

    /// Record a non-finite-Jacobian abort, snapshotting the best loss and accepted steps so
    /// far. Called only on that terminal path, so ordinary fits pay nothing for it.
    pub fn note_jacobian_abort(&mut self) {
        self.n_jacobian_abort += 1;
        self.jacobian_abort_best_loss = self.best_loss;
        self.jacobian_abort_steps = self.steps;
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
