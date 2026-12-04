//! Baseline: GSL `multifit_nlinear` (C, `bench/native/gsl/gsl_native.c`) with the exact Jacobian from
//! the derivative tape: `gslrs_lm`, `gslrs_lmaccel` (geodesic acceleration), `gslrs_dogleg`,
//! `gslrs_subspace2d`. Tolerances 1e-15, up to 1000 iterations. Every evaluation is timed and
//! recorded through the tracker; at the deadline the callback fails and GSL stops.

use std::ffi::c_void;

use nalgebra::DMatrix;
use symbfitrs_native::residual_jacobian;
use symbfitrs::problem::Problem;
use symbfitrs::solvers::Status;
use symbfitrs::tracker::Tracker;

pub const NAMES: [&str; 4] = ["gslrs_lm", "gslrs_lmaccel", "gslrs_dogleg", "gslrs_subspace2d"];

type FCb = extern "C" fn(*mut c_void, *const f64, *mut f64) -> i32;
type StopCb = extern "C" fn(*mut c_void) -> i32;

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn symbfitrs_gsl_fit(
        n: usize, p: usize, x: *mut f64, mode: i32, ctx: *mut c_void, f: FCb, df: FCb, stop: StopCb,
        xb: *mut f64, fb: *mut f64, jb: *mut f64,
    ) -> i32;
}

struct Ctx<'a> {
    pb: &'a mut Problem,
    tr: &'a mut Tracker,
    jac: DMatrix<f64>,
    r: Vec<f64>,
    deadline: bool,
}

extern "C" fn stop(ctx: *mut c_void) -> i32 {
    let c = unsafe { &mut *(ctx as *mut Ctx) };
    i32::from(c.deadline || c.tr.check().is_err())
}

extern "C" fn f(ctx: *mut c_void, x: *const f64, out: *mut f64) -> i32 {
    let c = unsafe { &mut *(ctx as *mut Ctx) };
    let (p, m) = (c.pb.p, c.pb.m);
    let th = unsafe { std::slice::from_raw_parts(x, p) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, m) };
    let Ctx { pb, tr, .. } = c;
    match tr.timed(|| pb.residual(th, out)) {
        Ok(sse) => {
            tr.record(th, sse);
            i32::from(!sse.is_finite())
        }
        Err(_) => {
            c.deadline = true;
            1
        }
    }
}

extern "C" fn df(ctx: *mut c_void, x: *const f64, out: *mut f64) -> i32 {
    let c = unsafe { &mut *(ctx as *mut Ctx) };
    let (p, m) = (c.pb.p, c.pb.m);
    let th = unsafe { std::slice::from_raw_parts(x, p) };
    let Ctx { pb, tr, jac, r, .. } = c;
    match tr.timed(|| residual_jacobian(pb, th, r, jac)) {
        Ok(sse) => {
            tr.record(th, sse);
            let out = unsafe { std::slice::from_raw_parts_mut(out, m * p) };
            out.copy_from_slice(jac.as_slice());
            i32::from(!jac.iter().all(|v| v.is_finite()))
        }
        Err(_) => {
            c.deadline = true;
            1
        }
    }
}

pub fn fit(pb: &mut Problem, theta0: &[f64], name: &str, tr: &mut Tracker) -> Status {
    let mode = NAMES.iter().position(|n| *n == name).unwrap_or(0) as i32;
    let (m, p) = (pb.m, pb.p);
    if m < p {
        return Status::Failure("GSL needs m >= p".into());
    }
    let mut theta = theta0.to_vec();
    let (mut xb, mut fb, mut jb) = (vec![0.0; p], vec![0.0; m], vec![0.0; m * p]);
    let mut ctx = Ctx { pb, tr, jac: DMatrix::zeros(m, p), r: vec![0.0; m], deadline: false };
    let code = unsafe {
        symbfitrs_gsl_fit(
            m, p, theta.as_mut_ptr(), mode, &mut ctx as *mut Ctx as *mut c_void, f, df, stop,
            xb.as_mut_ptr(), fb.as_mut_ptr(), jb.as_mut_ptr(),
        )
    };
    if ctx.deadline || ctx.tr.check().is_err() {
        return Status::Deadline;
    }
    match code {
        0 => Status::Converged,
        1 => Status::Stalled,
        _ => Status::Failure("GSL failure".into()),
    }
}
