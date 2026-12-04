//! Baseline: native Ceres Solver (C++, `bench/native/ceres/ceres_fit.cc`) with automatic
//! differentiation through `ceres::Jet`, on the same compiled model tapes as symbfitrs.
//!
//! `ceres_rs` runs Ceres's default `Solver::Options` (Levenberg–Marquardt, DENSE_QR,
//! 50 iterations, function tolerance 1e-6); `ceres_rs_tight` sets every tolerance to 1e-15
//! and allows 1000 iterations. Setup (the functor, cost function and `ceres::Problem`) is
//! untimed: the tracker's clock restarts just before `ceres::Solve`. Every residual (and residual + Jacobian) evaluation is timed
//! and recorded through the tracker, as for the other baselines; at the deadline the
//! evaluation fails and the solve aborts.

use std::ffi::c_void;
use std::time::Instant;

use symbfitrs::problem::Problem;
use symbfitrs::solvers::Status;
use symbfitrs::tape::{Bin, Op, Program, Un};
use symbfitrs::tracker::Tracker;

pub const NAME: &str = "ceres_rs";
pub const NAME_TIGHT: &str = "ceres_rs_tight";
/// tight + Powell dogleg; tight + dense normal-equations Cholesky (cheaper for small p)
pub const NAME_DOGLEG: &str = "ceres_rs_dogleg";
pub const NAME_CHOL: &str = "ceres_rs_chol";

pub fn mode(name: &str) -> i32 {
    match name {
        NAME_TIGHT => 1,
        NAME_DOGLEG => 3,
        NAME_CHOL => 5,
        _ => 0,
    }
}

/// The model tape `f` as flat arrays for the C++ side.
pub struct Encoded {
    code: Vec<i32>,
    a: Vec<i32>,
    b: Vec<i32>,
    c: Vec<f64>,
    out: i32,
}

pub fn encode(prog: &Program) -> Result<Encoded, String> {
    use Op::*;
    let mut e = Encoded {
        code: vec![],
        a: vec![],
        b: vec![],
        c: vec![],
        out: 0,
    };
    for op in &prog.ops {
        let (k, a, b, c) = match *op {
            Const(v) => (0, 0, 0, v),
            Var(j) => (1, j as i32, 0, 0.0),
            Param(j) => (2, j as i32, 0, 0.0),
            Binary(Bin::Add, x, y) => (3, x as i32, y as i32, 0.0),
            Binary(Bin::Sub, x, y) => (4, x as i32, y as i32, 0.0),
            Binary(Bin::Mul, x, y) => (5, x as i32, y as i32, 0.0),
            Binary(Bin::Div, x, y) => (6, x as i32, y as i32, 0.0),
            Binary(Bin::Pow, x, y) => (7, x as i32, y as i32, 0.0),
            Binary(Bin::Max, x, y) => (8, x as i32, y as i32, 0.0),
            Binary(Bin::Min, x, y) => (9, x as i32, y as i32, 0.0),
            Binary(Bin::ExpWErfc, x, y) => (10, x as i32, y as i32, 0.0),
            Binary(Bin::Atan2, x, y) => (11, x as i32, y as i32, 0.0),
            PowI(x, n) => (12, x as i32, n, 0.0),
            Unary(Un::Neg, x) => (13, x as i32, 0, 0.0),
            Unary(Un::Sqrt, x) => (14, x as i32, 0, 0.0),
            Unary(Un::Exp, x) => (15, x as i32, 0, 0.0),
            Unary(Un::Log, x) => (16, x as i32, 0, 0.0),
            Unary(Un::Sin, x) => (17, x as i32, 0, 0.0),
            Unary(Un::Cos, x) => (18, x as i32, 0, 0.0),
            Unary(Un::Tan, x) => (19, x as i32, 0, 0.0),
            Unary(Un::Tanh, x) => (20, x as i32, 0, 0.0),
            Unary(Un::Sinh, x) => (21, x as i32, 0, 0.0),
            Unary(Un::Cosh, x) => (22, x as i32, 0, 0.0),
            Unary(Un::Atan, x) => (23, x as i32, 0, 0.0),
            Unary(Un::Asin, x) => (24, x as i32, 0, 0.0),
            Unary(Un::Acos, x) => (25, x as i32, 0, 0.0),
            Unary(Un::Abs, x) => (26, x as i32, 0, 0.0),
            Unary(Un::Sign, x) => (27, x as i32, 0, 0.0),
            Unary(Un::Erf, x) => (28, x as i32, 0, 0.0),
            Unary(Un::Erfc, x) => (29, x as i32, 0, 0.0),
            Unary(Un::Wrap, x) => (30, x as i32, 0, 0.0),
            Unary(Un::Step, x) => (31, x as i32, 0, 0.0),
        };
        e.code.push(k);
        e.a.push(a);
        e.b.push(b);
        e.c.push(c);
    }
    match prog.outputs.first().map(Vec::as_slice) {
        Some(&[r]) => e.out = r as i32,
        _ => return Err("model tape must have one single-register output".into()),
    }
    Ok(e)
}

type BeforeFn = extern "C" fn(*mut c_void) -> i32;
type AfterFn = extern "C" fn(*mut c_void, *const f64, f64) -> i32;
type ReadyFn = extern "C" fn(*mut c_void);

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn symbfitrs_ceres_fit(
        n: i32,
        code: *const i32,
        a: *const i32,
        b: *const i32,
        c: *const f64,
        out: i32,
        m: i32,
        p: i32,
        n_vars: i32,
        x: *const *const f64,
        y: *const f64,
        w: *const f64,
        theta: *mut f64,
        tight: i32,
        ctx: *mut c_void,
        ready: ReadyFn,
        before: BeforeFn,
        after: AfterFn,
    ) -> i32;
}

struct Ctx<'a> {
    tr: &'a mut Tracker,
    p: usize,
    t: Option<Instant>,
}

extern "C" fn ready(ctx: *mut c_void) {
    let ctx = unsafe { &mut *(ctx as *mut Ctx) };
    ctx.tr.restart();
}

extern "C" fn before(ctx: *mut c_void) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut Ctx) };
    if ctx.tr.check().is_err() {
        return 1;
    }
    ctx.t = Some(Instant::now());
    0
}

extern "C" fn after(ctx: *mut c_void, theta: *const f64, sse: f64) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut Ctx) };
    if let Some(t) = ctx.t.take() {
        ctx.tr.nfev += 1;
        ctx.tr.fev_ns += t.elapsed().as_nanos() as u64;
    }
    let theta = unsafe { std::slice::from_raw_parts(theta, ctx.p) };
    ctx.tr.record(theta, sse);
    i32::from(ctx.tr.check().is_err())
}

/// Fit `pb` (whose model tape is `tape`, on data columns `x`) from `theta0`.
pub fn fit(
    pb: &Problem,
    tape: &Encoded,
    x: &[Vec<f64>],
    theta0: &[f64],
    tight: i32,
    tr: &mut Tracker,
) -> Status {
    let mut theta = theta0.to_vec();
    let cols: Vec<*const f64> = x.iter().map(|c| c.as_ptr()).collect();
    let mut ctx = Ctx {
        tr,
        p: pb.p,
        t: None,
    };
    let code = unsafe {
        symbfitrs_ceres_fit(
            tape.code.len() as i32,
            tape.code.as_ptr(),
            tape.a.as_ptr(),
            tape.b.as_ptr(),
            tape.c.as_ptr(),
            tape.out,
            pb.m as i32,
            pb.p as i32,
            cols.len() as i32,
            cols.as_ptr(),
            pb.y_eff.as_ptr(),
            pb.w.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
            theta.as_mut_ptr(),
            tight,
            &mut ctx as *mut Ctx as *mut c_void,
            ready,
            before,
            after,
        )
    };
    match code {
        0 => Status::Converged,
        1 => Status::Stalled,
        2 => Status::Deadline,
        _ => Status::Failure("Ceres terminated with FAILURE".into()),
    }
}
