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
    let (mut d, mut step) = (DVector::zeros(n), DVector::zeros(n));
    let (mut xt, mut rt) = (DVector::zeros(n), DVector::zeros(m));
    let (mut lambda, mut growth) = (-1.0_f64, 2.0);
    loop {
        if sse <= floor {
            return Ok(Status::Converged);
        }
        f.jacobian(&x, &mut js)?;
        let Some((cosine, gradient)) = scale_and_max_cosine(&mut js, &mut d, &r, sse.sqrt()) else {
            return Ok(Status::Failure("non-finite Jacobian".into()));
        };
        if cosine <= TOL {
            return Ok(Status::Converged);
        }
        let Some((scale, fac)) = LmFactor::new(&js, &r, gradient, lambda < 0.0) else {
            return Ok(Status::Failure("factorisation failed".into()));
        };
        let xs_norm = x.component_mul(&d).norm();
        if lambda < 0.0 {
            lambda = TAU * scale * scale;
        }
        let (pred, sse_t) = loop {
            let pred = fac.step(&js, lambda, &mut step);
            if step.norm() <= TOL * (TOL + xs_norm) {
                return Ok(Status::Converged);
            }
            for (((trial, current), step), scale) in xt.iter_mut().zip(&x).zip(&step).zip(&d) {
                *trial = current + step / scale;
            }
            let sse_t = f.residual(&xt, &mut rt)?;
            if sse_t.is_finite() && sse_t < sse {
                let rho = (sse - sse_t) / pred;
                lambda *= f64::max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0).powi(3));
                growth = 2.0;
                break (pred, sse_t);
            }
            if reject_damping(&mut lambda, &mut growth, scale) {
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
    rn: f64,
) -> Option<(f64, DVector<f64>)> {
    let mut cosine = 0.0_f64;
    let mut gradient = DVector::zeros(d.len());
    for ((mut column, scale), g) in js
        .column_iter_mut()
        .zip(d.iter_mut())
        .zip(gradient.iter_mut())
    {
        let norm = column.norm();
        if !norm.is_finite() {
            return None;
        }
        *scale = (*scale).max(if norm > 0.0 { norm } else { 1.0 });
        column.unscale_mut(*scale);
        *g = column.dot(r);
        if norm > 0.0 {
            cosine = cosine.max(g.abs() / (norm / *scale * rn));
        }
    }
    Some((cosine, gradient))
}

fn reject_damping(lambda: &mut f64, growth: &mut f64, scale: f64) -> bool {
    *lambda *= *growth;
    *growth *= 2.0;
    !lambda.is_finite() || *lambda > 1e32 * scale * scale
}
