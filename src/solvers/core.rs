//! Levenberg–Marquardt.
//!
//! Every iteration factorises the column-scaled Jacobian once (QR→SVD, see [`crate::linalg`]);
//! retries with a larger damping reuse that factorisation. A trial is accepted iff its residual
//! sum of squares is finite and strictly smaller.

use nalgebra::{DMatrix, DVector};

use super::{Bounds, Lsq, Status};
use crate::blocked::svd_overruns;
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
    /// Relative step cap r: |Δxᵢ| ≤ r · (1 + |xᵢ|) per step. `None` is uncapped,
    /// except that logit-transformed columns are always capped at r ≤ 1.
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
    // A step cap runs in the bounded loop (with infinite bounds if none are given), so the
    // default unbounded loop stays exactly as it was.
    let solved = if o.lower.is_none() && o.upper.is_none() && o.step_limit.is_none() {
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
/// Work limits are plain runtime checks rather than a `BUDGETED` const parameter, which
/// doubled the compiled LM loop.
#[allow(clippy::too_many_lines)]
fn run<F: Lsq, const BOUNDED: bool>(
    f: &mut F,
    x0: &DVector<f64>,
    o: &Opts,
) -> Result<Status, Stop> {
    let (n, m) = f.dims();
    let bounds = BOUNDED.then(|| Bounds::new(n, &o.lower, &o.upper));
    // Steps can be capped (step_limit, or the logit tail cap): a clipped step is then not
    // evidence of convergence.
    let capped = BOUNDED
        && (o.step_limit.is_some()
            || (o.transforms.iter().flatten()).any(|t| matches!(t, Some(Transform::Logit(..)))));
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
    let mut js = crate::room::zeros(m, n);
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
        let rushed = svd_overruns(jsr.nrows(), jsr.ncols(), f.tracker());
        let known = selected.is_none().then_some(&grad);
        let Some((scale, fac)) = LmFactor::new(jsr, &r, known, rushed) else {
            return Ok(Status::Failure("factorisation failed".into()));
        };
        let xs_norm = x.component_mul(&d).norm();
        damping.initialize(o.tau, scale);
        let mut retried = false;
        let (pred, sse_t, clipped) = loop {
            let mut pred = if BOUNDED {
                fac.step_free(damping.lambda, free.as_deref(), &mut step)
            } else {
                fac.step(damping.lambda, &mut step)
            };
            if step.norm() <= o.xtol * (o.xtol + xs_norm) {
                // after rejected capped trials, lambda was inflated by the retries: a tiny
                // step is damping at work, not stationarity
                if retried && capped {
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
                    let mut value = xt[j].clamp(b.lo[j], b.hi[j]);
                    // A logit step crossing zero can overshoot into the flat
                    // opposite tail. Allow at most one log-odds unit past zero.
                    let limit = match o.transforms.as_ref().and_then(|v| v[j]) {
                        Some(Transform::Logit(..)) => Some(o.step_limit.unwrap_or(1.0).min(1.0)),
                        _ => o.step_limit,
                    };
                    if let Some(limit) = limit {
                        let cap = limit * (1.0 + x[j].abs());
                        value = value.clamp(x[j] - cap, x[j] + cap);
                    }
                    let changed = value != xt[j];
                    xt[j] = value;
                    moved | changed
                })
            } else {
                false
            };
            if clipped {
                // clipped by the box and/or the cap: predict from the step actually taken
                delta.copy_from(&(&xt - &x));
                step.copy_from(&delta.component_mul(&d));
                let jd = &js * &step;
                pred = -2.0 * r.dot(&jd) - jd.norm_squared();
            }
            // At a minimum the next step promises nothing, so keep it and don't pay to try it.
            // It still counts: on noisy data it moves the parameters. `growth`
            // and `lambda` say that no rejected trial is what made the step small. A looser
            // `ftol` still needs the trial: the prediction alone ends far fits early.
            let undamped = damping.growth == 2.0 && damping.lambda <= o.tau * scale * scale;
            let settled = progressed && !clipped && undamped && fac.conditioned();
            if settled && pred <= o.ftol.min(FTOL) * sse && f.keep(&x, &xt, sse - pred) {
                return Ok(f.tracker().converged("ftol"));
            }
            if max_nfev.is_some_and(|m| f.tracker().nfev >= m) {
                return Ok(Status::Limit("max_nfev"));
            }
            let sse_t = f.residual(&xt, &mut rt)?;
            if sse_t.is_finite() && sse_t < sse {
                let rho = if clipped && pred <= 0.0 {
                    0.0
                } else {
                    (sse - sse_t) / pred
                };
                damping.accept(rho);
                break (pred, sse_t, clipped);
            }
            // Short of time, don't keep trying: one trial can itself outlast the budget.
            if matches!(fac, LmFactor::Normal { cheap: true, .. }) {
                return Ok(Status::Deadline);
            }
            if damping.exhausted(scale) {
                return Ok(Status::Stalled);
            }
            retried |= clipped;
        };
        // accepted; under a cap, a clipped step's tiny reduction is the clip, not convergence
        let small_f = !(clipped && capped) && sse - sse_t <= o.ftol * sse && pred <= o.ftol * sse;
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

pub(crate) struct Damping {
    pub(crate) lambda: f64,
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
    pub(crate) fn initialize(&mut self, tau: f64, smax: f64) {
        if self.lambda < 0.0 {
            self.lambda = tau * smax * smax;
        }
    }

    pub(crate) fn accept(&mut self, rho: f64) {
        self.lambda *= f64::max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0).powi(3));
        self.growth = 2.0;
    }

    pub(crate) fn exhausted(&mut self, smax: f64) -> bool {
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

        fn keep(&mut self, _: &DVector<f64>, _: &DVector<f64>, _: f64) -> bool {
            false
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
    fn clipped_prediction_matches_independent_linear_calculation() {
        // Linear stub r(x) = x - target with J = I (so the scaled J is also I and d = 1):
        // starting at (0, 0) toward (10, 0.6), tau = 0.5 gives lambda0 = 0.5 and a raw
        // first step of (10, 0.6) / 1.5 = (6.67, 0.4). The 0.5 cap clips x to 0.5 while
        // y's 0.4 stays unclipped, so the recorded trial point is the clipped step.
        let opts = Opts {
            tau: 0.5,
            step_limit: Some(0.5),
            ..Opts::default()
        };
        let (status, accepted) = run_trace(&[0.0, 0.0], &[10.0, 0.6], &opts);
        assert_eq!(status, Status::Converged, "{accepted:?}");
        let r0 = DVector::from_column_slice(&[-10.0, -0.6]);
        let delta = &accepted[1] - &accepted[0];
        assert!((delta[0] - 0.5).abs() < 1e-9, "{accepted:?}");
        assert!((delta[1] - 0.4).abs() < 1e-9, "{accepted:?}");
        // Independent prediction for the clipped step, from the stub's known J (= I,
        // so J delta = delta) and r at the accepted start: -2 rᵀ(J δ) - |J δ|².
        let jd = delta.clone();
        let pred_independent = -2.0 * r0.dot(&jd) - jd.norm_squared();
        let sse = |x: &DVector<f64>| (x[0] - 10.0).powi(2) + (x[1] - 0.6).powi(2);
        let reduction = sse(&accepted[0]) - sse(&accepted[1]);
        // A linear stub makes the actual reduction identical to the clipped prediction.
        assert!(
            (reduction - pred_independent).abs() < 1e-9,
            "reduction {reduction} != independent pred {pred_independent}"
        );
        // The prediction actually used surfaces only in the next damping, via
        // rho = reduction / pred: the independent pred gives rho = 1, hence the
        // factor max(1/3, 1 - (2rho - 1)^3) = 1/3 and lambda1 = 0.5 / 3. The second
        // y step is unclipped, so accepted[2][1] must equal y1 + (0.6 - y1)/(1 + lambda1).
        // Keeping the unclipped prediction (~89.2) instead would give rho ~0.11,
        // lambda1 ~0.73 and y2 ~0.516 rather than ~0.571, so this pins pred_used.
        let rho_independent = reduction / pred_independent;
        let factor = f64::max(1.0 / 3.0, 1.0 - (2.0 * rho_independent - 1.0).powi(3));
        let lambda1 = 0.5 * factor;
        let expected_y2 = accepted[1][1] + (0.6 - accepted[1][1]) / (1.0 + lambda1);
        assert!(
            (accepted[2][1] - expected_y2).abs() < 1e-9,
            "y2 {} != {expected_y2} from independent pred {pred_independent}; {accepted:?}",
            accepted[2][1]
        );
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
