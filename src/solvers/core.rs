//! Levenberg–Marquardt.
//!
//! Every iteration factorises the column-scaled Jacobian once (QR→SVD, see [`crate::linalg`]);
//! retries with a larger damping reuse that factorisation. A trial is accepted iff its residual
//! sum of squares is finite and strictly smaller.

use nalgebra::{DMatrix, DVector};

use super::{Bounds, Lsq, Status};
use crate::linalg::LmFactor;
use crate::problem::Transform;
use crate::tracker::Stop;

#[derive(Debug, Clone)]
pub struct Opts {
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub tau: f64,
    pub loss_floor: f64,
    /// Box constraints on the variables, one entry each (±∞ = free). `None` on both sides is
    /// unbounded and takes the original path.
    pub lower: Option<Vec<f64>>,
    pub upper: Option<Vec<f64>>,
    /// Per-variable reparameterisation in optimised space; bounds above are
    /// already mapped into that space by the caller.
    pub transforms: Option<Vec<Option<Transform>>>,
    /// Relative step cap r: |Δxᵢ| ≤ r · (1 + |xᵢ|) per step. `None` is uncapped.
    pub step_limit: Option<f64>,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            ftol: FTOL,
            xtol: XTOL,
            gtol: GTOL,
            tau: TAU,
            loss_floor: LOSS_FLOOR,
            lower: None,
            upper: None,
            transforms: None,
            step_limit: None,
        }
    }
}

pub fn solve<F: Lsq>(f: &mut F, x0: &DVector<f64>, o: &Opts) -> Status {
    let solved = if o.lower.is_none() && o.upper.is_none() {
        run::<F, false>(f, x0, o)
    } else {
        run::<F, true>(f, x0, o)
    };
    match solved {
        Ok(s) => s,
        Err(Stop::Deadline) => Status::Deadline,
    }
}

/// The LM loop. `BOUNDED` is a const parameter so the default unbounded path compiles to the
/// original closed-form loop; only the bounded instantiation carries the active-set work.
/// Work limits and the step cap are plain runtime checks rather than const parameters, which
/// doubled the compiled LM loop.
#[allow(clippy::too_many_lines)]
fn run<F: Lsq, const BOUNDED: bool>(
    f: &mut F,
    x0: &DVector<f64>,
    o: &Opts,
) -> Result<Status, Stop> {
    let (n, m) = f.dims();
    let bounds = Bounds::new(n, &o.lower, &o.upper);
    let mut x = x0.clone(); // the driver clamps the start into any bounds
    let (max_iterations, max_nfev) = (f.tracker().max_iterations, f.tracker().max_nfev);
    let mut r = DVector::zeros(m);
    if max_nfev.is_some_and(|m| f.tracker().nfev >= m) {
        return Ok(Status::Limit("max_nfev"));
    }
    let mut sse = f.residual(&x, &mut r)?;
    if !sse.is_finite() {
        return Ok(Status::Failure("non-finite initial residual".into()));
    }
    f.accept();
    let floor = o.loss_floor / f.tracker().inv_scale;
    let mut js = DMatrix::zeros(m, n);
    let mut d: DVector<f64> = DVector::from_element(n, 0.0);
    let mut cnorm = DVector::zeros(n);
    let mut grad = DVector::zeros(n);
    let mut delta = DVector::zeros(n);
    let mut step = DVector::zeros(n);
    let mut xt = DVector::zeros(n);
    let mut rt = DVector::zeros(m);
    let mut damping = Damping::default();
    let mut progressed = false;
    loop {
        if sse <= floor {
            return Ok(f.tracker().converged("exact"));
        }
        if !f.jacobian(&x, &mut js)? {
            return Ok(f.tracker().nonfinite_abort(progressed));
        }
        let Some(base) = scale_and_max_cosine(&mut js, &mut d, &r, sse, (&mut cnorm, &mut grad))
        else {
            return Ok(f.tracker().nonfinite_abort(progressed));
        };
        let (free, cosine) = if BOUNDED {
            let b = bounds.as_ref().expect("bounded run has bounds");
            let (free, cosine) = b.free_and_cosine(&x, &js, &r);
            (Some(free), cosine)
        } else {
            (None, base)
        };
        if cosine <= o.gtol {
            return Ok(f.tracker().converged("gtol"));
        }
        let selected = if BOUNDED {
            let free = free.as_ref().expect("bounded run has a free set");
            (free.len() < n).then(|| js.select_columns(free.iter()))
        } else {
            None
        };
        let jsr = selected.as_ref().unwrap_or(&js);
        let Some((scale, fac)) = LmFactor::new(jsr, &r, selected.is_none().then_some(&grad)) else {
            return Ok(Status::Failure("factorisation failed".into()));
        };
        let xs_norm = x.component_mul(&d).norm();
        damping.initialize(o.tau, scale);
        let mut retried = false;
        let (pred, sse_t, clipped) = loop {
            let mut pred = if BOUNDED {
                fac.step_free(jsr, damping.lambda, free.as_deref(), &mut step)
            } else {
                fac.step(jsr, damping.lambda, &mut step)
            };
            // If clipped trials were rejected this iteration, lambda was inflated by those
            // retries, so a tiny step is damping at work, not stationarity: stall.
            if step.norm() <= o.xtol * (o.xtol + xs_norm) {
                if xtol_stalled(o.step_limit.is_some(), retried) {
                    return Ok(Status::Stalled);
                }
                return Ok(f.tracker().converged("xtol"));
            }
            if max_iterations.is_some_and(|m| f.tracker().steps >= m) {
                return Ok(Status::Limit("max_iterations"));
            }
            for i in 0..n {
                xt[i] = x[i] + step[i] / d[i];
            }
            let clipped = if BOUNDED {
                let (b, free) = (
                    bounds.as_ref().expect("bounded run has bounds"),
                    free.as_ref().expect("bounded run has a free set"),
                );
                free.iter().fold(false, |moved, &j| {
                    let value = xt[j].clamp(b.lo[j], b.hi[j]);
                    let changed = value != xt[j];
                    xt[j] = value;
                    moved | changed
                })
            } else {
                false
            };
            if clipped {
                // the step was clipped into the box: predict from the step actually taken
                delta.copy_from(&(&xt - &x));
                step.copy_from(&delta.component_mul(&d));
                let jd = &js * &step;
                pred = -2.0 * r.dot(&jd) - jd.norm_squared();
            }
            let capped = match o.step_limit {
                Some(limit) => cap_step(limit, &x, &mut xt, &d, &js, &r, &mut pred),
                None => false,
            };
            let clipped = clipped || capped;
            if max_nfev.is_some_and(|m| f.tracker().nfev >= m) {
                return Ok(Status::Limit("max_nfev"));
            }
            let sse_t = f.residual(&xt, &mut rt)?;
            if sse_t.is_finite() && sse_t < sse {
                let rho = accepted_rho(clipped, pred, sse, sse_t);
                damping.accept(rho);
                break (pred, sse_t, clipped);
            }
            if damping.exhausted(scale) {
                return Ok(Status::Stalled);
            }
            retried = note_retry(retried, clipped);
        };
        // accepted; a clipped step's tiny reduction is the clip, not convergence
        let small_f = ftol_small(clipped, o.step_limit.is_some(), sse, sse_t, pred, o.ftol);
        std::mem::swap(&mut x, &mut xt);
        std::mem::swap(&mut r, &mut rt);
        sse = sse_t;
        f.accept();
        f.tracker().steps += 1;
        progressed = true;
        if small_f {
            return Ok(f.tracker().converged("ftol"));
        }
    }
}

/// Clamp each trial coordinate to |xt_j - x_j| <= limit (1 + |x_j|); whether any moved.
/// When any moved, also recompute `pred` from the step actually taken (as the box-clipped
/// prediction in the LM loop does), so that work stays out of the hot unbounded loop.
#[cold]
#[inline(never)]
fn cap_step(
    limit: f64,
    x: &DVector<f64>,
    xt: &mut DVector<f64>,
    d: &DVector<f64>,
    js: &DMatrix<f64>,
    r: &DVector<f64>,
    pred: &mut f64,
) -> bool {
    let mut moved = false;
    for j in 0..x.len() {
        let cap = limit * (1.0 + x[j].abs());
        let value = xt[j].clamp(x[j] - cap, x[j] + cap);
        moved |= value != xt[j];
        xt[j] = value;
    }
    if moved {
        let delta = &*xt - x;
        let step = delta.component_mul(d);
        let jd = js * &step;
        *pred = -2.0 * r.dot(&jd) - jd.norm_squared();
    }
    moved
}

/// Whether a tiny step after clipped retries is damping at work (stall) rather than stationarity.
#[cold]
#[inline(never)]
fn xtol_stalled(step_limit_is_some: bool, retried: bool) -> bool {
    step_limit_is_some && retried
}

/// Damping update ratio for an accepted trial; a clipped trial with no predicted
/// reduction counts as no agreement (rho = 0).
#[cold]
#[inline(never)]
fn accepted_rho(clipped: bool, pred: f64, sse: f64, sse_t: f64) -> f64 {
    if clipped && pred <= 0.0 {
        0.0
    } else {
        (sse - sse_t) / pred
    }
}

/// Whether an accepted step's reduction is small enough for ftol convergence; a
/// clipped step under a step limit is the clip at work, not convergence.
#[cold]
#[inline(never)]
fn ftol_small(
    clipped: bool,
    step_limit_is_some: bool,
    sse: f64,
    sse_t: f64,
    pred: f64,
    ftol: f64,
) -> bool {
    !(clipped && step_limit_is_some) && sse - sse_t <= ftol * sse && pred <= ftol * sse
}

/// Record that a clipped trial was rejected this iteration (see the xtol test in `run`).
#[cold]
#[inline(never)]
fn note_retry(retried: bool, clipped: bool) -> bool {
    retried | clipped
}

fn scale_and_max_cosine(
    js: &mut DMatrix<f64>,
    d: &mut DVector<f64>,
    r: &DVector<f64>,
    sse: f64,
    (cnorm, grad): (&mut DVector<f64>, &mut DVector<f64>),
) -> Option<f64> {
    // MINPACK scaling: d_j = max over iterations of ‖J_j‖ (1 for zero columns)
    for (j, (mut column, scale)) in js.column_iter_mut().zip(d.iter_mut()).enumerate() {
        let mut norm = column.norm();
        if !norm.is_finite() {
            // Finite entries can still overflow when squared: rescale by the largest one.
            let big = column.amax();
            if !column.iter().all(|v| v.is_finite()) || big == 0.0 {
                return None;
            }
            norm = big * column.iter().map(|v| (v / big).powi(2)).sum::<f64>().sqrt();
        }
        *scale = (*scale).max(if norm > 0.0 { norm } else { 1.0 });
        column.unscale_mut(*scale);
        cnorm[j] = if norm > 0.0 { norm / *scale } else { 0.0 };
    }
    // gradient (cosine) test on the scaled problem, reusing the released norms
    let rn = sse.sqrt();
    js.tr_mul_to(r, grad);
    let max_cosine = (0..js.ncols())
        .map(|j| {
            if cnorm[j] > 0.0 {
                grad[j].abs() / (cnorm[j] * rn)
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max);
    Some(max_cosine)
}

struct Damping {
    lambda: f64,
    growth: f64,
}

impl Default for Damping {
    fn default() -> Self {
        Self {
            lambda: -1.0,
            growth: 2.0,
        }
    }
}

impl Damping {
    fn initialize(&mut self, tau: f64, smax: f64) {
        if self.lambda < 0.0 {
            self.lambda = tau * smax * smax;
        }
    }

    fn accept(&mut self, rho: f64) {
        self.lambda *= f64::max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0).powi(3));
        self.growth = 2.0;
    }

    fn exhausted(&mut self, smax: f64) -> bool {
        self.lambda *= self.growth;
        self.growth *= 2.0;
        !self.lambda.is_finite() || self.lambda > LAMBDA_CEIL * smax * smax
    }
}

// Imported here, after all production code, so that adding it moves no production line:
// panic locations, and so the build hash, stay unchanged.
use crate::constants::{FTOL, GTOL, LAMBDA_CEIL, LOSS_FLOOR, TAU, XTOL};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracker::{Res, Tracker};

    // One variable, one residual r(x) = x, so x0 = 2 gives r = 2, J = 1 and SSE = 4.
    // The scaled Jacobian is 1, its singular value is 1, and the first damping is
    // lambda = tau * 1^2 = 1e-3, so the damped step is -2 / (1 + 1e-3) and the
    // accepted iterate is x1 = 2 - 2 / 1.001 = 2 / 1001 with loss x1^2.
    struct Stub {
        tr: Tracker,
        target: Vec<f64>,
        last: DVector<f64>,
        accepted: Vec<DVector<f64>>,
        fail_at: Option<usize>,
        bad_matrix: bool,
        nonfinite_initial: bool,
        jac_calls: usize,
    }

    impl Lsq for Stub {
        fn dims(&self) -> (usize, usize) {
            (self.target.len(), self.target.len())
        }

        fn tracker(&mut self) -> &mut Tracker {
            &mut self.tr
        }

        fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
            self.last = x.clone();
            for (entry, (&xi, &t)) in r.iter_mut().zip(x.iter().zip(&self.target)) {
                *entry = xi - t;
            }
            let nonfinite_initial = self.nonfinite_initial;
            let target = self.target.clone();
            let sse = self.tr.timed(|| {
                if nonfinite_initial {
                    f64::INFINITY
                } else {
                    x.iter().zip(&target).map(|(a, t)| (a - t).powi(2)).sum()
                }
            })?;
            self.tr.record(x.as_slice(), sse);
            Ok(sse)
        }

        fn accept(&mut self) {
            self.accepted.push(self.last.clone());
        }

        fn jacobian(&mut self, _x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
            self.tr.check()?;
            self.jac_calls += 1;
            if self.fail_at == Some(self.jac_calls) {
                if self.bad_matrix {
                    j[(0, 0)] = f64::INFINITY;
                    return Ok(true);
                }
                return Ok(false);
            }
            for i in 0..j.nrows() {
                for k in 0..j.ncols() {
                    j[(i, k)] = if i == k { 1.0 } else { 0.0 };
                }
            }
            Ok(true)
        }
    }

    fn run_stub(
        fail_at: Option<usize>,
        bad_matrix: bool,
        nonfinite_initial: bool,
    ) -> (Status, Stub) {
        let mut stub = Stub {
            tr: Tracker::new(1000.0, 1.0),
            target: vec![0.0],
            last: DVector::zeros(1),
            accepted: Vec::new(),
            fail_at,
            bad_matrix,
            nonfinite_initial,
            jac_calls: 0,
        };
        let status = solve(&mut stub, &DVector::from_element(1, 2.0), &Opts::default());
        (status, stub)
    }

    fn assert_before_progress(status: &Status, stub: &Stub) {
        assert_eq!(*status, Status::Failure("non-finite Jacobian".into()));
        assert_eq!(stub.tr.steps, 0);
        assert_eq!(stub.tr.n_nonfinite, 1);
        assert_eq!(stub.tr.best_theta, Some(vec![2.0]));
        assert_eq!(stub.tr.best_loss, 4.0);
    }

    fn assert_after_progress(status: &Status, stub: &Stub) {
        assert_eq!(*status, Status::Stalled);
        assert_eq!(stub.tr.steps, 1);
        assert_eq!(stub.tr.n_nonfinite, 1);
        let want = 2.0 / 1001.0;
        let theta = stub
            .tr
            .best_theta
            .as_ref()
            .expect("the accepted step recorded a best point");
        assert_eq!(theta.len(), 1);
        assert!(
            (theta[0] - want).abs() < 1e-12,
            "best theta {} != {want}",
            theta[0]
        );
        assert!(
            (stub.tr.best_loss - want * want).abs() < 1e-15,
            "best loss {} != {}",
            stub.tr.best_loss,
            want * want
        );
    }

    #[test]
    fn jacobian_false_before_first_step_is_failure() {
        let (status, stub) = run_stub(Some(1), false, false);
        assert_before_progress(&status, &stub);
    }

    #[test]
    fn jacobian_false_after_first_step_is_stalled() {
        let (status, stub) = run_stub(Some(2), false, false);
        assert_after_progress(&status, &stub);
    }

    #[test]
    fn nonfinite_jacobian_entries_before_first_step_is_failure() {
        let (status, stub) = run_stub(Some(1), true, false);
        assert_before_progress(&status, &stub);
    }

    #[test]
    fn nonfinite_jacobian_entries_after_first_step_is_stalled() {
        let (status, stub) = run_stub(Some(2), true, false);
        assert_after_progress(&status, &stub);
    }

    #[test]
    fn nonfinite_initial_residual_stays_failure() {
        let (status, stub) = run_stub(None, false, true);
        assert_eq!(
            status,
            Status::Failure("non-finite initial residual".into())
        );
        assert_eq!(stub.tr.steps, 0);
        assert_eq!(stub.tr.n_nonfinite, 1);
        assert_eq!(stub.tr.best_theta, None);
    }

    // With a general target, `Stub` is also the trace stub: r(x) = x - target with
    // J = I, and `accept` (called after the initial residual and each accepted
    // trial) records the trace of accepted iterates.
    fn run_trace(x0: &[f64], target: &[f64], o: &Opts) -> (Status, Vec<DVector<f64>>) {
        let mut stub = Stub {
            tr: Tracker::new(1000.0, 1.0),
            target: target.to_vec(),
            last: DVector::zeros(x0.len()),
            accepted: Vec::new(),
            fail_at: None,
            bad_matrix: false,
            nonfinite_initial: false,
            jac_calls: 0,
        };
        let status = solve(&mut stub, &DVector::from_column_slice(x0), o);
        (status, stub.accepted)
    }

    fn assert_trace_within_cap(accepted: &[DVector<f64>], r: f64) {
        for w in accepted.windows(2) {
            for i in 0..w[0].len() {
                let step = (w[1][i] - w[0][i]).abs();
                let limit = r * (1.0 + w[0][i].abs());
                assert!(
                    step <= limit * (1.0 + 1e-12) + 1e-15,
                    "accepted step {step} exceeds cap {limit} at {w:?}"
                );
            }
        }
    }

    #[test]
    fn accepted_steps_respect_the_cap_near_zero_and_at_large_values() {
        let capped = Opts {
            step_limit: Some(0.5),
            ..Opts::default()
        };
        // Near zero the cap is r * 1: from 0 toward 10 the first accepted step is 0.5.
        let (status, accepted) = run_trace(&[0.0], &[10.0], &capped);
        assert_eq!(status, Status::Converged, "{accepted:?}");
        assert!((accepted[1][0] - 0.5).abs() < 1e-12, "{accepted:?}");
        assert!((accepted.last().expect("trace")[0] - 10.0).abs() < 1e-9);
        assert_trace_within_cap(&accepted, 0.5);
        // At a large value the cap scales with |x|: from 100 toward 0 it is 0.5 * 101.
        let (status, accepted) = run_trace(&[100.0], &[0.0], &capped);
        assert_eq!(status, Status::Converged, "{accepted:?}");
        assert!((accepted[1][0] - 49.5).abs() < 1e-12, "{accepted:?}");
        assert!(accepted.last().expect("trace")[0].abs() < 1e-9);
        assert_trace_within_cap(&accepted, 0.5);
    }

    #[test]
    fn accepted_steps_keep_fixed_params_active_edges_and_the_cap() {
        // x1 is fixed at 3 by its box, x2 is held at its upper edge 4; x0 reaches 10.
        let opts = Opts {
            lower: Some(vec![f64::NEG_INFINITY, 3.0, f64::NEG_INFINITY]),
            upper: Some(vec![f64::INFINITY, 3.0, 4.0]),
            step_limit: Some(0.5),
            ..Opts::default()
        };
        let (status, accepted) = run_trace(&[0.0, 3.0, 0.0], &[10.0, 10.0, 10.0], &opts);
        assert_eq!(status, Status::Converged, "{accepted:?}");
        assert!(accepted.iter().all(|x| x[1] == 3.0), "{accepted:?}");
        assert!(accepted.iter().all(|x| x[2] <= 4.0 + 1e-12), "{accepted:?}");
        let last = accepted.last().expect("trace");
        assert!((last[0] - 10.0).abs() < 1e-9, "{accepted:?}");
        assert!((last[2] - 4.0).abs() < 1e-12, "{accepted:?}");
        assert_trace_within_cap(&accepted, 0.5);
    }
}
