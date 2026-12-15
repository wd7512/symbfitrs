//! Per-fit bookkeeping shared by every solver: the cooperative deadline, best-so-far
//! parameters (timestamped, no late credit at checkpoints), evaluation counters and the
//! compressed loss history (first value + every strict improvement).

use std::time::Instant;

use crate::solvers::Status;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    Deadline,
}

pub type Res<T> = Result<T, Stop>;

pub struct Tracker {
    t0: Instant,
    deadline_ns: u64,
    /// Clock sampled every this many `sampled_check` calls; `None` until a fit sizes it (or a
    /// caller pins it), and every call is sampled meanwhile.
    check_every: Option<u32>,
    /// `sampled_check` calls still to skip before the clock is sampled again.
    checks_to_skip: u32,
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

/// Optional per-fit observation: accepted iterates (start first) and a step limit.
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
            check_every: None,
            checks_to_skip: 0,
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

    /// Size the deadline sampling interval for a fit over `m` residuals and `p`
    /// parameters, unless a caller pinned one. Called once at fit entry, so the first
    /// check of the fit always samples the clock.
    pub(crate) fn size_check_every(&mut self, m: usize, p: usize) {
        if self.check_every.is_none() {
            self.check_every = Some(check_every_for(m, p));
            self.checks_to_skip = 0;
        }
    }

    /// Pin the sampling interval explicitly (tests); fit entry will not overwrite it.
    #[cfg(test)]
    pub(crate) fn pin_check_every(&mut self, every: u32) {
        self.check_every = Some(every.max(1));
        self.checks_to_skip = 0;
    }

    /// Check the deadline immediately, even between solver samples.
    #[inline]
    pub fn check(&self) -> Res<()> {
        if self.elapsed_ns() >= self.deadline_ns {
            Err(Stop::Deadline)
        } else {
            Ok(())
        }
    }

    /// Cooperative deadline check, done before starting any evaluation. The clock is
    /// sampled only every `check_every`-th call (sized by `check_every_for`); skipped
    /// calls repeat the last sampled verdict, and a sampled deadline repeats on every
    /// following call, so behaviour inside the deadline is unchanged.
    #[inline]
    pub(crate) fn sampled_check(&mut self) -> Res<()> {
        if self.checks_to_skip > 0 {
            self.checks_to_skip -= 1;
            return Ok(());
        }
        self.check()?;
        self.checks_to_skip = self.check_every.unwrap_or(1) - 1;
        Ok(())
    }

    /// Count a residual evaluation, after the deadline check.
    #[inline]
    pub fn timed<T>(&mut self, f: impl FnOnce() -> T) -> Res<T> {
        self.sampled_check()?;
        self.nfev += 1;
        Ok(f())
    }

    /// Whether this fit records its accepted iterates.
    pub fn tracing(&self) -> bool {
        self.observer.as_ref().is_some_and(|o| o.trace.is_some())
    }

    /// Trace the start (once: a VarPro rank fallback re-enters the solver).
    pub fn trace_start(&mut self, theta: Vec<f64>) {
        if let Some(Observer {
            trace: Some(trace), ..
        }) = self.observer.as_deref_mut()
        {
            if trace.is_empty() {
                trace.push(theta);
            }
        }
    }

    /// Trace an accepted iterate (full parameters).
    pub fn trace(&mut self, theta: Vec<f64>) {
        if let Some(Observer {
            trace: Some(trace), ..
        }) = self.observer.as_deref_mut()
        {
            trace.push(theta);
        }
    }

    /// The accepted-step limit has been reached (observed fits only).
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

    pub fn nonfinite_abort(&mut self, progressed: bool) -> Status {
        self.n_nonfinite += 1;
        if progressed {
            Status::Stalled
        } else {
            Status::Failure("non-finite Jacobian".into())
        }
    }
}

/// Sampling interval for a problem of `m` residuals and `p` parameters. The work
/// between two checks is at least one residual or Jacobian evaluation, growing with
/// `m * p`, so the tiers halve the interval as that work grows: at most 7, 3 or 1
/// unchecked segments slip past the deadline, of roughly constant total proxy work
/// (~10³ element operations) — a few microseconds on current hardware, far inside
/// the smallest (1 ms) budgets in use. Large problems keep checking every call.
fn check_every_for(m: usize, p: usize) -> u32 {
    match m.saturating_mul(p) {
        0..=128 => 8,
        129..=512 => 4,
        513..=2048 => 2,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_shrink_as_problems_grow() {
        for ((m, p), want) in [
            ((20, 3), 8),
            ((128, 1), 8),
            ((129, 1), 4),
            ((50, 10), 4),
            ((513, 1), 2),
            ((200, 10), 2),
            ((2049, 1), 1),
            ((1000, 100), 1),
        ] {
            assert_eq!(check_every_for(m, p), want, "m={m} p={p}");
        }
    }

    #[test]
    fn shared_check_reads_the_clock_even_between_samples() {
        let mut tr = Tracker::new(0.0, 1.0);
        tr.checks_to_skip = 2;
        let shared = &tr;
        assert_eq!(shared.check(), Err(Stop::Deadline));
    }

    #[test]
    fn first_check_always_samples_and_a_deadline_sticks() {
        // A zero deadline is already expired: even the most amortised tracker must
        // report it on the first call, and on every call after that.
        let mut tr = Tracker::new(0.0, 1.0);
        tr.pin_check_every(8);
        for _ in 0..16 {
            assert_eq!(tr.sampled_check(), Err(Stop::Deadline));
        }
    }

    #[test]
    fn skipped_checks_repeat_the_last_sampled_verdict() {
        let mut tr = Tracker::new(1000.0, 1.0);
        tr.pin_check_every(8);
        // One sample, then 7 skips, then the next sample.
        assert!(tr.sampled_check().is_ok());
        assert_eq!(tr.checks_to_skip, 7);
        for _ in 0..7 {
            assert!(tr.sampled_check().is_ok());
        }
        assert_eq!(tr.checks_to_skip, 0);
        assert!(tr.sampled_check().is_ok());
        assert_eq!(tr.checks_to_skip, 7);
    }

    #[test]
    fn unsized_tracker_checks_every_call() {
        let mut tr = Tracker::new(1000.0, 1.0);
        for _ in 0..4 {
            assert!(tr.sampled_check().is_ok());
            assert_eq!(tr.checks_to_skip, 0);
        }
    }
}
