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
    inv_scale: f64,
    snap_ns: Vec<u64>,
    pub snapshots: Vec<Option<Vec<f64>>>,
    pub best_loss: f64,
    pub best_theta: Option<Vec<f64>>,
    pub hist_t_ms: Vec<f64>,
    pub hist_loss: Vec<f64>,
    pub n_trials: usize,
    pub nfev: usize,
    pub fev_ns: u64,
    pub n_nonfinite: usize,
    /// Opt-in: θ after each accepted update (the start is entry 0), and the accepted-update cap.
    pub trace: Option<Vec<Vec<f64>>>,
    pub max_steps: Option<usize>,
    pub steps: usize,
    pending: Vec<f64>,
}

impl Tracker {
    pub fn new(deadline_ms: f64, budgets_ms: &[f64], inv_scale: f64) -> Tracker {
        let mut snap_ns: Vec<u64> = budgets_ms.iter().map(|b| (b * 1e6) as u64).collect();
        snap_ns.sort_unstable();
        Tracker {
            t0: Instant::now(),
            deadline_ns: (deadline_ms * 1e6) as u64,
            inv_scale,
            snap_ns,
            snapshots: Vec::new(),
            best_loss: f64::INFINITY,
            best_theta: None,
            hist_t_ms: Vec::new(),
            hist_loss: Vec::new(),
            n_trials: 0,
            nfev: 0,
            fev_ns: 0,
            n_nonfinite: 0,
            trace: None,
            max_steps: None,
            steps: 0,
            pending: Vec::new(),
        }
    }

    /// Record θ at the start and after every accepted update; stop after `max_steps` updates.
    pub fn enable_trace(&mut self, trace: bool, max_steps: Option<usize>) {
        self.trace = trace.then(Vec::new);
        self.max_steps = max_steps;
    }

    /// The last finite trial became the iterate. `initial` marks the start (step 0). Returns
    /// true once `max_steps` accepted updates have been taken.
    pub fn accept_step(&mut self, initial: bool) -> bool {
        if let Some(t) = &mut self.trace {
            t.push(self.pending.clone());
        }
        if !initial {
            self.steps += 1;
        }
        self.max_steps.is_some_and(|m| self.steps >= m)
    }

    #[inline]
    pub fn elapsed_ns(&self) -> u64 {
        self.t0.elapsed().as_nanos() as u64
    }

    /// Restart the clock (and the deadline with it) before anything is recorded: lets a
    /// benchmark baseline leave its untimed setup out of the fit.
    pub fn restart(&mut self) {
        debug_assert!(self.nfev == 0 && self.hist_loss.is_empty());
        self.t0 = Instant::now();
    }

    pub fn elapsed_ms(&self) -> f64 {
        self.elapsed_ns() as f64 / 1e6
    }

    /// Cooperative deadline check, done before starting any evaluation.
    #[inline]
    pub fn check(&self) -> Res<()> {
        self.check_ns().map(|_| ())
    }

    /// Deadline check that also returns the elapsed time it measured, so a caller timing an
    /// evaluation can reuse it as the start timestamp instead of reading the clock again.
    #[inline]
    pub fn check_ns(&self) -> Res<u64> {
        let t = self.elapsed_ns();
        if t >= self.deadline_ns {
            Err(Stop::Deadline)
        } else {
            Ok(t)
        }
    }

    /// Time a residual evaluation, after the deadline check.
    #[inline]
    pub fn timed<T>(&mut self, f: impl FnOnce() -> T) -> Res<T> {
        self.timed_at(f).map(|(out, _)| out)
    }

    /// As [`Self::timed`], but also returns the end timestamp for [`Self::record_at`].
    #[inline]
    pub fn timed_at<T>(&mut self, f: impl FnOnce() -> T) -> Res<(T, u64)> {
        let t0 = self.check_ns()?;
        let out = f();
        let t1 = self.elapsed_ns();
        self.nfev += 1;
        self.fev_ns += t1 - t0;
        Ok((out, t1))
    }

    /// Record a trial with full parameters `theta` and residual sum of squares `sse`.
    pub fn record(&mut self, theta: &[f64], sse: f64) -> f64 {
        let loss = sse * self.inv_scale;
        if !loss.is_finite() {
            self.n_nonfinite += 1;
            return loss;
        }
        // Rejected trials with no checkpoint pending need no timestamp at all.
        let need_t = self.snapshots.len() < self.snap_ns.len()
            || self.hist_loss.is_empty()
            || loss < self.best_loss;
        let t = if need_t { self.elapsed_ns() } else { 0 };
        self.record_finite(theta, loss, t)
    }

    /// Record a trial whose timestamp was measured by the caller (e.g. the end of a timed
    /// evaluation), avoiding a second clock read. Callers must pass the end of *all* work
    /// belonging to the trial; if anything follows the timed evaluation, use [`Self::record`]
    /// instead so the timestamp is taken after that work.
    pub fn record_at(&mut self, theta: &[f64], sse: f64, t: u64) -> f64 {
        let loss = sse * self.inv_scale;
        if !loss.is_finite() {
            self.n_nonfinite += 1;
            return loss;
        }
        self.record_finite(theta, loss, t)
    }

    fn record_finite(&mut self, theta: &[f64], loss: f64, t: u64) -> f64 {
        self.n_trials += 1;
        if self.trace.is_some() {
            self.pending.clear();
            self.pending.extend_from_slice(theta);
        }
        while self.snapshots.len() < self.snap_ns.len() && t > self.snap_ns[self.snapshots.len()] {
            self.snapshots.push(self.best_theta.clone());
        }
        if self.hist_loss.is_empty() || loss < self.best_loss {
            self.hist_t_ms.push(t as f64 / 1e6);
            self.hist_loss.push(loss);
        }
        if loss < self.best_loss {
            self.best_loss = loss;
            match &mut self.best_theta {
                Some(b) if b.len() == theta.len() => b.copy_from_slice(theta),
                _ => self.best_theta = Some(theta.to_vec()),
            }
        }
        loss
    }

    /// Best θ available at each checkpoint (no later record crossed ⇒ final best).
    pub fn snapshot_thetas(&self) -> Vec<Option<Vec<f64>>> {
        let mut out = self.snapshots.clone();
        while out.len() < self.snap_ns.len() {
            out.push(self.best_theta.clone());
        }
        out
    }
}

impl Tracker {
    /// 1 / (m · denom): converts a residual sum of squares to the normalised loss.
    pub fn inv_scale(&self) -> f64 {
        self.inv_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_ns_enforces_deadline_and_supplies_the_timestamp() {
        let mut tr = Tracker::new(0.0, &[], 1.0);
        assert_eq!(tr.check(), Err(Stop::Deadline));
        assert!(tr.check_ns().is_err());
        assert!(tr.timed_at(|| 7).is_err());
        assert_eq!(tr.nfev, 0);

        let mut tr = Tracker::new(10_000.0, &[], 1.0);
        let t0 = tr.check_ns().unwrap();
        let (v, t1) = tr.timed_at(|| 7).unwrap();
        assert_eq!(v, 7);
        assert!(t1 >= t0);
        assert_eq!(tr.nfev, 1);
        // `timed_at` takes its own start reading, so its duration can only be shorter than
        // the span measured from the earlier `t0` above.
        assert!(tr.fev_ns <= t1 - t0);
    }

    #[test]
    fn record_at_keeps_checkpoints_history_and_best() {
        let mut tr = Tracker::new(1000.0, &[0.0], 1.0);
        assert_eq!(tr.record_at(&[1.0], 10.0, 10), 10.0);
        assert_eq!(tr.record_at(&[2.0], 5.0, 20), 5.0);
        assert_eq!(tr.record_at(&[3.0], 5.0, 30), 5.0); // equal: no new best
        assert_eq!(tr.record_at(&[4.0], 100.0, 40), 100.0); // worse: rejected
        assert_eq!(tr.hist_t_ms, vec![10.0 / 1e6, 20.0 / 1e6]);
        assert_eq!(tr.hist_loss, vec![10.0, 5.0]);
        assert_eq!(tr.n_trials, 4);
        assert_eq!(tr.best_theta, Some(vec![2.0]));
        // The checkpoint was crossed at the first record, before that record's best existed.
        assert_eq!(tr.snapshots, vec![None]);
        assert_eq!(tr.snapshot_thetas(), vec![None]);
    }

    #[test]
    fn record_keeps_trace_and_counts_for_rejected_and_nonfinite_trials() {
        let mut tr = Tracker::new(1000.0, &[], 1.0);
        tr.enable_trace(true, None);
        assert_eq!(tr.record(&[1.0, 2.0], 4.0), 4.0);
        tr.accept_step(true);
        assert_eq!(tr.record(&[3.0, 4.0], 9.0), 9.0);
        tr.accept_step(false);
        assert_eq!(tr.trace.as_ref().unwrap(), &vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        assert_eq!(tr.hist_loss, vec![4.0]);
        assert_eq!(tr.n_trials, 2);
        assert!(tr.record(&[5.0, 6.0], f64::NAN).is_nan());
        assert_eq!(tr.n_nonfinite, 1);
        assert_eq!(tr.n_trials, 2);
    }
}
