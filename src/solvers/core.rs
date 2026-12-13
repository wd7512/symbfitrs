//! Levenberg–Marquardt.
//!
//! Every iteration factorises the column-scaled Jacobian once (QR→SVD, see [`crate::linalg`]);
//! retries with a larger damping reuse that factorisation. A trial is accepted iff its residual
//! sum of squares is finite and strictly smaller.

use nalgebra::{DMatrix, DVector};

use super::{Lsq, Status};
use crate::linalg::LmFactor;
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
        }
    }
}

pub fn solve<F: Lsq>(f: &mut F, x0: &DVector<f64>, o: &Opts) -> Status {
    let solved = if o.lower.is_none() && o.upper.is_none() {
        run::<F, false>(f, x0, o)
    } else {
        run::<F, true>(f, x0, o)
    };
    solved.unwrap_or(Status::Deadline)
}

/// The LM loop. `BOUNDED` is a const parameter so the default unbounded path compiles to the
/// original closed-form loop; only the bounded instantiation carries the active-set work.
#[allow(clippy::too_many_lines)]
fn run<F: Lsq, const BOUNDED: bool>(
    f: &mut F,
    x0: &DVector<f64>,
    o: &Opts,
) -> Result<Status, Stop> {
    let (n, m) = f.dims();
    let bounds = BOUNDED.then(|| {
        let fill =
            |b: &Option<Vec<f64>>, v| DVector::from_vec(b.clone().unwrap_or_else(|| vec![v; n]));
        (
            fill(&o.lower, f64::NEG_INFINITY),
            fill(&o.upper, f64::INFINITY),
        )
    });
    let mut x = x0.clone(); // the driver clamps the start into any bounds
    let mut r = DVector::zeros(m);
    let mut sse = f.residual(&x, &mut r)?;
    if !sse.is_finite() {
        return Ok(Status::Failure("non-finite initial residual".into()));
    }
    f.accept();
    let mut js = DMatrix::zeros(m, n);
    let mut d: DVector<f64> = DVector::from_element(n, 0.0);
    let mut cnorm = DVector::zeros(n);
    let mut grad = DVector::zeros(n);
    let mut step = DVector::zeros(n);
    let mut xt = DVector::zeros(n);
    let mut rt = DVector::zeros(m);
    let (mut lambda, mut growth) = (-1.0, 2.0);
    loop {
        let progressed = f.tracker().steps > 0;
        if sse <= o.loss_floor / f.tracker().inv_scale {
            return Ok(Status::Converged);
        }
        if !f.jacobian(&x, &mut js)? {
            return Ok(f.tracker().nonfinite_abort(progressed));
        }
        let base = {
            // MINPACK scaling: d_j = max over iterations of ‖J_j‖ (1 for zero columns)
            for (j, (mut column, scale)) in js.column_iter_mut().zip(d.iter_mut()).enumerate() {
                let mut norm = column.norm();
                if !norm.is_finite() {
                    // Finite entries can still overflow when squared: rescale by the largest one.
                    let big = column.amax();
                    if !column.iter().all(|v| v.is_finite()) || big == 0.0 {
                        return Ok(f.tracker().nonfinite_abort(progressed));
                    }
                    norm = big * column.iter().map(|v| (v / big).powi(2)).sum::<f64>().sqrt();
                }
                *scale = (*scale).max(if norm > 0.0 { norm } else { 1.0 });
                column.unscale_mut(*scale);
                cnorm[j] = if norm > 0.0 { norm / *scale } else { 0.0 };
            }
            // gradient (cosine) test on the scaled problem, reusing the released norms
            let rn = sse.sqrt();
            js.tr_mul_to(&r, &mut grad);
            (0..js.ncols())
                .map(|j| {
                    if cnorm[j] > 0.0 {
                        grad[j].abs() / (cnorm[j] * rn)
                    } else {
                        0.0
                    }
                })
                .fold(0.0, f64::max)
        };
        let (free, cosine) = if BOUNDED {
            let (lo, hi) = bounds.as_ref().expect("bounded run has bounds");
            let rn = r.norm();
            let free: Vec<_> = (0..x.len())
                .filter(|&j| {
                    !((x[j] <= lo[j] && grad[j] > 0.0) || (x[j] >= hi[j] && grad[j] < 0.0))
                })
                .collect();
            let cosine = free
                .iter()
                .map(|&j| {
                    let cn = js.column(j).norm();
                    if cn > 0.0 {
                        grad[j].abs() / (cn * rn)
                    } else {
                        0.0
                    }
                })
                .fold(0.0, f64::max);
            (Some(free), cosine)
        } else {
            (None, base)
        };
        if cosine <= o.gtol {
            return Ok(Status::Converged);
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
        if lambda < 0.0 {
            lambda = o.tau * scale * scale;
        }
        let (pred, sse_t) = loop {
            let mut pred = if BOUNDED {
                match free.as_deref().filter(|free| free.len() < n) {
                    Some(free) => {
                        let mut sub = DVector::zeros(free.len());
                        let pred = fac.step(jsr, lambda, &mut sub);
                        step.fill(0.0);
                        for (k, &j) in free.iter().enumerate() {
                            step[j] = sub[k];
                        }
                        pred
                    }
                    None => fac.step(jsr, lambda, &mut step),
                }
            } else {
                fac.step(jsr, lambda, &mut step)
            };
            if step.norm() <= o.xtol * (o.xtol + xs_norm) {
                return Ok(Status::Converged);
            }
            for i in 0..n {
                xt[i] = x[i] + step[i] / d[i];
            }
            let clipped = if BOUNDED {
                let (lo, hi) = bounds.as_ref().expect("bounded run has bounds");
                let free = free.as_ref().expect("bounded run has a free set");
                free.iter().fold(false, |moved, &j| {
                    let value = xt[j].clamp(lo[j], hi[j]);
                    let changed = value != xt[j];
                    xt[j] = value;
                    moved | changed
                })
            } else {
                false
            };
            if clipped {
                // the step was clipped into the box: predict from the step actually taken
                step.copy_from(&(&xt - &x).component_mul(&d));
                let jd = &js * &step;
                pred = -2.0 * r.dot(&jd) - jd.norm_squared();
            }
            let sse_t = f.residual(&xt, &mut rt)?;
            if sse_t.is_finite() && sse_t < sse {
                let rho = if clipped && pred <= 0.0 {
                    0.0
                } else {
                    (sse - sse_t) / pred
                };
                lambda *= f64::max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0).powi(3));
                growth = 2.0;
                break (pred, sse_t);
            }
            lambda *= growth;
            growth *= 2.0;
            if !lambda.is_finite() || lambda > LAMBDA_CEIL * scale * scale {
                return Ok(Status::Stalled);
            }
        };
        // accepted
        let small_f = sse - sse_t <= o.ftol * sse && pred <= o.ftol * sse;
        std::mem::swap(&mut x, &mut xt);
        std::mem::swap(&mut r, &mut rt);
        sse = sse_t;
        f.accept();
        f.tracker().steps += 1;
        if small_f {
            return Ok(Status::Converged);
        }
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
        fail_at: Option<usize>,
        bad_matrix: bool,
        nonfinite_initial: bool,
        jac_calls: usize,
    }

    impl Lsq for Stub {
        fn dims(&self) -> (usize, usize) {
            (1, 1)
        }

        fn tracker(&mut self) -> &mut Tracker {
            &mut self.tr
        }

        fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
            r[0] = x[0];
            let nonfinite_initial = self.nonfinite_initial;
            let sse = self.tr.timed(|| {
                if nonfinite_initial {
                    f64::INFINITY
                } else {
                    x[0] * x[0]
                }
            })?;
            self.tr.record(x.as_slice(), sse);
            Ok(sse)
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
            j[(0, 0)] = 1.0;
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
}
