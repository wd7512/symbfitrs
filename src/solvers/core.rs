//! Levenberg–Marquardt.
//!
//! Every iteration factorises the column-scaled Jacobian once (QR→SVD, see [`crate::linalg`]);
//! retries with a larger damping reuse that factorisation. A trial is accepted iff its residual
//! sum of squares is finite and strictly smaller.

use nalgebra::{DMatrix, DVector};

use super::{Lsq, Status};
use crate::linalg::LmFactor;
use crate::tracker::Stop;

const TOL: f64 = 1e-15;
const TAU: f64 = 1e-3;
const LOSS_FLOOR: f64 = 1e-32;

pub fn solve<F: Lsq>(f: &mut F, x0: &DVector<f64>) -> Status {
    match run(f, x0) {
        Ok(s) => s,
        Err(Stop::Deadline) => Status::Deadline,
    }
}

fn run<F: Lsq>(f: &mut F, x0: &DVector<f64>) -> Result<Status, Stop> {
    let (m, n) = (f.m(), f.n());
    let mut x = x0.clone();
    let mut r = DVector::zeros(m);
    let mut sse = f.residual(&x, &mut r)?;
    if !sse.is_finite() {
        return Ok(Status::Failure("non-finite initial residual".into()));
    }
    f.accept();
    let floor = LOSS_FLOOR / f.tracker().inv_scale();
    let mut js = DMatrix::zeros(m, n);
    let mut d: DVector<f64> = DVector::from_element(n, 0.0);
    let mut step = DVector::zeros(n);
    let mut xt = DVector::zeros(n);
    let mut rt = DVector::zeros(m);
    let mut damping = Damping::default();
    loop {
        if sse <= floor {
            return Ok(Status::Converged);
        }
        f.jacobian(&x, &mut js)?;
        let Some(cosine) = scale_and_max_cosine(&mut js, &mut d, &r) else {
            return Ok(Status::Failure("non-finite Jacobian".into()));
        };
        if cosine <= TOL {
            return Ok(Status::Converged);
        }
        let Some((scale, fac)) = LmFactor::new(&js, &r, damping.lambda < 0.0) else {
            return Ok(Status::Failure("factorisation failed".into()));
        };
        let xs_norm = x.component_mul(&d).norm();
        if damping.lambda < 0.0 {
            damping.lambda = TAU * scale * scale;
        }
        let (pred, sse_t) = loop {
            let pred = fac.step(damping.lambda, &mut step);
            if step.norm() <= TOL * (TOL + xs_norm) {
                return Ok(Status::Converged);
            }
            for (((trial, current), step), scale) in xt.iter_mut().zip(&x).zip(&step).zip(&d) {
                *trial = current + step / scale;
            }
            let sse_t = f.residual(&xt, &mut rt)?;
            if sse_t.is_finite() && sse_t < sse {
                damping.accept((sse - sse_t) / pred);
                break (pred, sse_t);
            }
            if damping.exhausted(scale) {
                return Ok(Status::Stalled);
            }
        };
        // accepted
        let small_f = sse - sse_t <= TOL * sse && pred <= TOL * sse;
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
