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
    match run(f, x0, o) {
        Ok(s) => s,
        Err(Stop::Deadline) => Status::Deadline,
    }
}

/// The bounded LM loop is the one place that owns the active set and trial bookkeeping.
#[allow(clippy::too_many_lines)]
fn run<F: Lsq>(f: &mut F, x0: &DVector<f64>, o: &Opts) -> Result<Status, Stop> {
    let (n, m) = f.dims();
    let bounds = Bounds::new(n, &o.lower, &o.upper);
    let mut x = x0.clone();
    if let Some(b) = &bounds {
        for j in 0..n {
            x[j] = x[j].clamp(b.lo[j], b.hi[j]);
        }
    }
    let mut r = DVector::zeros(m);
    let mut sse = f.residual(&x, &mut r)?;
    if !sse.is_finite() {
        return Ok(Status::Failure("non-finite initial residual".into()));
    }
    f.accept();
    let floor = o.loss_floor / f.tracker().inv_scale;
    let mut js = DMatrix::zeros(m, n);
    let mut d: DVector<f64> = DVector::from_element(n, 0.0);
    let mut delta = DVector::zeros(n);
    let mut step = DVector::zeros(n);
    let mut xt = DVector::zeros(n);
    let mut rt = DVector::zeros(m);
    let mut damping = Damping::default();
    loop {
        if sse <= floor {
            return Ok(Status::Converged);
        }
        if !f.jacobian(&x, &mut js)? {
            return Ok(Status::Failure("non-finite Jacobian".into()));
        }
        let Some(base) = scale_and_max_cosine(&mut js, &mut d, &r) else {
            return Ok(Status::Failure("non-finite Jacobian".into()));
        };
        let (free, cosine) = match &bounds {
            Some(b) => {
                let (free, cosine) = b.free_and_cosine(&x, &js, &r);
                (Some(free), cosine)
            }
            None => (None, base),
        };
        if cosine <= o.gtol {
            return Ok(Status::Converged);
        }
        let all_free = free.as_ref().is_none_or(|free| free.len() == n);
        let selected = (!all_free).then(|| js.select_columns(free.as_ref().unwrap().iter()));
        let Some((scale, fac)) =
            LmFactor::new(selected.as_ref().unwrap_or(&js), &r, damping.lambda < 0.0)
        else {
            return Ok(Status::Failure("factorisation failed".into()));
        };
        let xs_norm = x.component_mul(&d).norm();
        damping.initialize(o.tau, scale);
        let (pred, sse_t) = loop {
            let mut pred = fac.step_free(damping.lambda, free.as_deref(), n, &mut step);
            if step.norm() <= o.xtol * (o.xtol + xs_norm) {
                return Ok(Status::Converged);
            }
            delta.copy_from(&step.component_div(&d));
            xt.copy_from(&(&x + &delta));
            let clipped = match (&bounds, &free) {
                (Some(b), Some(free)) => free.iter().fold(false, |moved, &j| {
                    let value = xt[j].clamp(b.lo[j], b.hi[j]);
                    let changed = value != xt[j];
                    xt[j] = value;
                    moved | changed
                }),
                _ => false,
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
        if small_f {
            return Ok(Status::Converged);
        }
    }
}

fn scale_and_max_cosine(
    js: &mut DMatrix<f64>,
    d: &mut DVector<f64>,
    r: &DVector<f64>,
) -> Option<f64> {
    // MINPACK scaling: d_j = max over iterations of ‖J_j‖ (1 for zero columns)
    for (mut column, scale) in js.column_iter_mut().zip(d.iter_mut()) {
        let norm = column.norm();
        if !norm.is_finite() {
            return None;
        }
        *scale = (*scale).max(if norm > 0.0 { norm } else { 1.0 });
        column.unscale_mut(*scale);
    }
    // gradient (cosine) test on the scaled problem
    let rn = r.norm();
    let grad = js.tr_mul(r);
    let max_cosine = (0..js.ncols())
        .map(|j| {
            let cn = js.column(j).norm();
            if cn > 0.0 {
                grad[j].abs() / (cn * rn)
            } else {
                0.0_f64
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
