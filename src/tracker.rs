//! Per-fit bookkeeping shared by every solver: the cooperative deadline, best-so-far
//! parameters (timestamped, no late credit at checkpoints), evaluation counters and the
//! compressed loss history (first value + every strict improvement). The physical →
//! optimised mapping for transformed parameters (starts and bounds) also lives here:
//! it is per-fit setup shared by every solver entry point.

use nalgebra::DMatrix;
use std::time::Instant;

use crate::problem::Transform;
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
    /// Caps on accepted steps and residual evaluations; `None` leaves a counter uncapped.
    /// Counting is the counters' own: the initial evaluation, every rejected trial and every
    /// non-finite trial each spend one evaluation, while only accepted steps spend an iteration.
    pub max_iterations: Option<usize>,
    pub max_nfev: Option<usize>,
    pub best_loss: f64,
    pub best_theta: Option<Vec<f64>>,
    pub hist_t_ms: Vec<f64>,
    pub hist_loss: Vec<f64>,
    pub nfev: usize,
    pub steps: usize,
    pub record_history: bool,
    /// Accepted iterates when tracing is on: the start first, then every accepted step,
    /// in parameter order. `None` (the default) keeps tracing out of every evaluation.
    pub trace: Option<Vec<Vec<f64>>>,
    pub n_nonfinite: usize,
    /// Which stopping criterion converged the fit: `ftol`, `xtol`, `gtol`, `exact` or
    /// `linear`; `""` until a fit converges.
    pub reason: &'static str,
}

impl Tracker {
    pub fn new(deadline_ms: f64, inv_scale: f64) -> Tracker {
        Tracker {
            t0: Instant::now(),
            deadline_ns: (deadline_ms * 1e6) as u64,
            check_every: None,
            checks_to_skip: 0,
            inv_scale,
            max_iterations: None,
            max_nfev: None,
            best_loss: f64::INFINITY,
            best_theta: None,
            hist_t_ms: Vec::new(),
            hist_loss: Vec::new(),
            nfev: 0,
            steps: 0,
            record_history: true,
            trace: None,
            n_nonfinite: 0,
            reason: "",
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

    /// Stop rather than start work on `a` that can't finish before the deadline, by a low guess at
    /// its `ns`. The first step may take as long again as the fit has so far, or as the budget: it
    /// gives the first real answer. Small matrices don't pay for a look at the clock.
    #[inline]
    pub(crate) fn check_room(&self, a: &DMatrix<f64>, ns: fn(&DMatrix<f64>) -> f64) -> Res<()> {
        if a.len() <= 1 << 14 {
            return Ok(());
        }
        // Past about 16 MB the data no longer fit in the processor's cache.
        let ns = ns(a) * if a.len() > 1 << 21 { 4.0 } else { 1.0 };
        let (spent, budget) = (self.elapsed_ns() as f64, self.deadline_ns as f64);
        let first = self.best_theta.is_none() && ns <= spent.min(budget);
        (first || spent + ns < budget)
            .then_some(())
            .ok_or(Stop::Deadline)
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

    /// Record a trial with full parameters `theta` and residual sum of squares `sse`.
    /// Only an improving trial reaches the branch below, which inside the LM loop is
    /// exactly an accepted step (a rejected trial scores at or above the best so far),
    /// so tracing the improvement traces the accepted iterates: the start first, then
    /// one row per accepted step, with no per-step work in the solver loop.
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
            if let Some(trace) = self.trace.as_mut() {
                trace.push(theta.to_vec());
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

    /// Record why the fit converged and return the convergent status.
    pub fn converged(&mut self, reason: &'static str) -> Status {
        self.reason = reason;
        Status::Converged
    }
}

/// Physical bounds → optimised bounds, one pair per parameter (identity
/// entries unchanged, missing sides ±∞); `None` if a transformed parameter's
/// bounds are infeasible. Missing sides come back as ±∞; the caller decides
/// whether an all-unbounded result means no bounds at all.
pub(crate) fn to_opt_bounds(
    spec: &[Option<Transform>],
    lower: &Option<Vec<f64>>,
    upper: &Option<Vec<f64>>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut lo_vec = Vec::with_capacity(spec.len());
    let mut hi_vec = Vec::with_capacity(spec.len());
    for (i, s) in spec.iter().enumerate() {
        let l = lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
        let h = upper.as_ref().map_or(f64::INFINITY, |b| b[i]);
        let (l, h) = s.map_or(Some((l, h)), |t| t.z_bounds(l, h).ok())?;
        lo_vec.push(l);
        hi_vec.push(h);
    }
    Some((lo_vec, hi_vec))
}

/// Reject a trial outside the open domain before it reaches the best-so-far record.
pub(crate) fn valid_trial(cols: &[Option<Transform>], theta: &[f64]) -> bool {
    cols.iter().zip(theta).all(|(t, &v)| match t {
        None => true,
        Some(Transform::Log) => v > 0.0 && v.is_finite(),
        Some(Transform::Logit(lo, hi)) => *lo < v && v < *hi,
    })
}

/// Physical starts → optimised starts, per parameter; `None` if any transformed
/// start lies outside its domain. Identity entries pass through unchanged.
pub(crate) fn to_opt_vec(spec: &[Option<Transform>], theta: &[f64]) -> Option<Vec<f64>> {
    theta
        .iter()
        .zip(spec)
        .map(|(&t, s)| s.map_or(Some(t), |x| x.opt_of(t)))
        .collect()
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
