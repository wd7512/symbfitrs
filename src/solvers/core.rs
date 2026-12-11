//! Levenberg–Marquardt.
//!
//! Every iteration factorises the column-scaled Jacobian once (QR→SVD, see [`crate::linalg`]);
//! retries with a larger damping reuse that factorisation. A trial is accepted iff its residual
//! sum of squares is finite and strictly smaller.

use nalgebra::{DMatrix, DVector};

use super::{Bounds, Lsq, Status};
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
            ftol: 1e-15,
            xtol: 1e-15,
            gtol: 1e-15,
            tau: 1e-3,
            loss_floor: 1e-32,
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
    match solved {
        Ok(s) => s,
        Err(Stop::Deadline) => Status::Deadline,
    }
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
    let bounds = if BOUNDED {
        Bounds::new(n, &o.lower, &o.upper)
    } else {
        None
    };
    let mut x = x0.clone(); // the driver clamps the start into any bounds
    let mut r = DVector::zeros(m);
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
            return Ok(Status::Converged);
        }
        if !f.jacobian(&x, &mut js)? {
            f.tracker().n_nonfinite += 1;
            return Ok(if progressed {
                Status::Stalled
            } else {
                Status::Failure("non-finite Jacobian".into())
            });
        }
        let Some(base) = scale_and_max_cosine(&mut js, &mut d, &r, sse, (&mut cnorm, &mut grad))
        else {
            f.tracker().n_nonfinite += 1;
            return Ok(if progressed {
                Status::Stalled
            } else {
                Status::Failure("non-finite Jacobian".into())
            });
        };
        let (free, cosine) = if BOUNDED {
            let b = bounds.as_ref().expect("bounded run has bounds");
            let (free, cosine) = b.free_and_cosine(&x, &js, &r);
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
        damping.initialize(o.tau, scale);
        let (pred, sse_t) = loop {
            let mut pred = if BOUNDED {
                fac.step_free(jsr, damping.lambda, free.as_deref(), &mut step)
            } else {
                fac.step(jsr, damping.lambda, &mut step)
            };
            if step.norm() <= o.xtol * (o.xtol + xs_norm) {
                return Ok(Status::Converged);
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
            let sse_t = f.residual(&xt, &mut rt)?;
            if sse_t.is_finite() && sse_t < sse {
                let rho = if clipped && pred <= 0.0 {
                    0.0
                } else {
                    (sse - sse_t) / pred
                };
                damping.accept(rho);
                break (pred, sse_t);
            }
            if damping.exhausted(scale) {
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
        progressed = true;
        if small_f {
            return Ok(Status::Converged);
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
        !self.lambda.is_finite() || self.lambda > 1e32 * smax * smax
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{DMatrix, DVector};

    use super::{solve, Opts, Status};
    use crate::solvers::Lsq;
    use crate::tracker::{Res, Tracker};

    struct Stub {
        tr: Tracker,
        jac_calls: usize,
        fail_at: Option<usize>,
        bad_at: Option<usize>,
        nonfinite_initial: bool,
    }

    impl Stub {
        fn new(fail_at: Option<usize>, bad_at: Option<usize>, nonfinite_initial: bool) -> Self {
            Stub {
                tr: Tracker::new(60_000.0, 1.0),
                jac_calls: 0,
                fail_at,
                bad_at,
                nonfinite_initial,
            }
        }
    }

    impl Lsq for Stub {
        fn dims(&self) -> (usize, usize) {
            (1, 1)
        }
        fn tracker(&mut self) -> &mut Tracker {
            &mut self.tr
        }
        fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
            self.tr.check()?;
            self.tr.nfev += 1;
            if self.nonfinite_initial {
                r[0] = f64::INFINITY;
                let sse = f64::INFINITY;
                self.tr.record(x.as_slice(), sse);
                return Ok(sse);
            }
            r[0] = x[0] - 2.0;
            let sse = r[0] * r[0];
            self.tr.record(x.as_slice(), sse);
            Ok(sse)
        }
        fn jacobian(&mut self, _x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
            self.tr.check()?;
            self.jac_calls += 1;
            if self.fail_at == Some(self.jac_calls) {
                return Ok(false);
            }
            if self.bad_at == Some(self.jac_calls) {
                j.fill(f64::INFINITY);
                return Ok(true);
            }
            j.fill(1.0);
            Ok(true)
        }
    }

    fn run_case(
        fail_at: Option<usize>,
        bad_at: Option<usize>,
        nonfinite_initial: bool,
    ) -> (Status, Stub) {
        let mut stub = Stub::new(fail_at, bad_at, nonfinite_initial);
        let status = solve(&mut stub, &DVector::from_vec(vec![0.0]), &Opts::default());
        (status, stub)
    }

    // Best-so-far values baked in from the pre-change build (same scripted stub, fault
    // injected but status logic untouched): the fix may only relabel, never move numbers.
    const THETA_START: f64 = 0.0;
    const LOSS_START: f64 = 4.0;
    const THETA_AFTER_STEP: f64 = 1.9980019980019983;
    const LOSS_AFTER_STEP: f64 = 3.992011984018818e-6;

    #[test]
    fn jacobian_false_on_first_call_is_failure() {
        let (status, stub) = run_case(Some(1), None, false);
        assert_eq!(status, Status::Failure("non-finite Jacobian".into()));
        assert_eq!(stub.tr.steps, 0);
        assert_eq!(stub.tr.n_nonfinite, 1);
        assert_eq!(
            stub.tr.best_theta.as_deref(),
            Some([THETA_START].as_slice())
        );
        assert_eq!(stub.tr.best_loss, LOSS_START);
    }

    #[test]
    fn nonfinite_jacobian_entry_on_first_call_is_failure() {
        let (status, stub) = run_case(None, Some(1), false);
        assert_eq!(status, Status::Failure("non-finite Jacobian".into()));
        assert_eq!(stub.tr.steps, 0);
        assert_eq!(stub.tr.n_nonfinite, 1);
        assert_eq!(
            stub.tr.best_theta.as_deref(),
            Some([THETA_START].as_slice())
        );
        assert_eq!(stub.tr.best_loss, LOSS_START);
    }

    #[test]
    fn jacobian_false_after_accepted_step_is_stalled() {
        let (status, stub) = run_case(Some(2), None, false);
        assert_eq!(status, Status::Stalled);
        assert_eq!(stub.tr.steps, 1);
        assert_eq!(stub.tr.n_nonfinite, 1);
        assert_eq!(
            stub.tr.best_theta.as_deref(),
            Some([THETA_AFTER_STEP].as_slice())
        );
        assert_eq!(stub.tr.best_loss, LOSS_AFTER_STEP);
    }

    #[test]
    fn nonfinite_jacobian_entry_after_accepted_step_is_stalled() {
        let (status, stub) = run_case(None, Some(2), false);
        assert_eq!(status, Status::Stalled);
        assert_eq!(stub.tr.steps, 1);
        assert_eq!(stub.tr.n_nonfinite, 1);
        assert_eq!(
            stub.tr.best_theta.as_deref(),
            Some([THETA_AFTER_STEP].as_slice())
        );
        assert_eq!(stub.tr.best_loss, LOSS_AFTER_STEP);
    }

    #[test]
    fn nonfinite_initial_residual_is_failure() {
        let (status, stub) = run_case(None, None, true);
        assert_eq!(
            status,
            Status::Failure("non-finite initial residual".into())
        );
        assert_eq!(stub.tr.steps, 0);
        assert_eq!(stub.tr.n_nonfinite, 1);
        assert_eq!(stub.tr.best_theta, None);
        assert_eq!(stub.tr.best_loss, f64::INFINITY);
    }
}
