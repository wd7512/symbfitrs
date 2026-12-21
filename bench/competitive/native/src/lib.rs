//! Native rivals for the competitive map: Ceres Solver (C++) and the `levenberg-marquardt` crate
//! (a port of MINPACK's `lmder`), fitting a C kernel that `native_kernel.py` generates from the
//! model expression. Nothing here uses symbfitrs.
//!
//! A fit's clock starts before the kernel's data-only table is filled and the solver's problem is
//! built, because symbfitrs pays for binding its data too. `setup_ms` returns that part, so both
//! readings are available. Fits stop at the deadline or once `stop_mse` is reached.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use levenberg_marquardt::{LeastSquaresProblem, LevenbergMarquardt};
use nalgebra::{storage::Owned, DMatrix, DVector, Dyn};

/// Fills the table of data-only subexpressions (`table` holds n values per entry).
type Prepare = extern "C" fn(n: i64, x: *const *const f64, table: *mut f64);
/// Returns the residual sum of squares. `layout`: 0 no Jacobian, 1 column-major, 2 row-major.
type Eval = extern "C" fn(
    n: i64,
    x: *const *const f64,
    table: *const f64,
    y: *const f64,
    theta: *const f64,
    residual: *mut f64,
    jacobian: *mut f64,
    layout: i32,
    gradient: *mut f64,
) -> f64;

/// One fit. The Python side mirrors this layout (`native_kernel.Job`).
#[repr(C)]
pub struct Job {
    prepare: Prepare,
    eval: Eval,
    x: *const *const f64,
    y: *const f64,
    theta0: *const f64,
    n: i64,
    p: i64,
    table_len: i64, // data-only columns; 0 when the kernel recomputes them
    solver: i32,    // 0 Ceres DENSE_QR, 1 Ceres DENSE_NORMAL_CHOLESKY, 2 MINPACK
    budget_ms: f64,
    stop_mse: f64,
    history: *mut f64, // (ms, mse) pairs, improvements only
    history_cap: i64,
    history_len: i64,
    setup_ms: f64,
    elapsed_ms: f64,
}
unsafe impl Send for Job {}

extern "C" {
    fn rival_ceres(
        m: i32,
        p: i32,
        theta: *mut f64,
        cholesky: i32,
        ctx: *mut c_void,
        eval: extern "C" fn(*mut c_void, *const f64, *mut f64, *mut f64) -> i32,
    );
}

#[derive(PartialEq)]
enum Next {
    Continue,
    Stop,
    NonFinite,
}

struct Run<'a> {
    job: &'a mut Job,
    table: Vec<f64>,
    t0: Instant,
    best: f64,
    evals: usize,
}

impl Run<'_> {
    fn ms(&self) -> f64 {
        self.t0.elapsed().as_nanos() as f64 / 1e6
    }

    fn eval(&mut self, theta: *const f64, r: *mut f64, j: *mut f64, layout: i32) -> Next {
        let start = self.ms();
        if self.evals == 0 {
            self.job.setup_ms = start;
        }
        if start >= self.job.budget_ms {
            return Next::Stop;
        }
        self.evals += 1;
        let job = &mut *self.job;
        let g = std::ptr::null_mut();
        let sse = (job.eval)(job.n, job.x, self.table.as_ptr(), job.y, theta, r, j, layout, g);
        let mse = sse / job.n as f64;
        if !mse.is_finite() {
            return Next::NonFinite;
        }
        if mse < self.best {
            self.best = mse;
            let t = self.t0.elapsed().as_nanos() as f64 / 1e6;
            if job.history_len < job.history_cap {
                let at = 2 * job.history_len as usize;
                unsafe {
                    *job.history.add(at) = t;
                    *job.history.add(at + 1) = mse;
                }
                job.history_len += 1;
            }
        }
        if self.best <= job.stop_mse {
            Next::Stop
        } else {
            Next::Continue
        }
    }
}

extern "C" fn ceres_eval(ctx: *mut c_void, theta: *const f64, r: *mut f64, j: *mut f64) -> i32 {
    let run = unsafe { &mut *(ctx as *mut Run) };
    match run.eval(theta, r, j, if j.is_null() { 0 } else { 2 }) {
        Next::Continue => 0,
        Next::Stop => 1,
        Next::NonFinite => 2,
    }
}

struct Lsq<'r, 'a> {
    run: &'r RefCell<Run<'a>>,
    theta: DVector<f64>,
    m: usize,
}

impl LeastSquaresProblem<f64, Dyn, Dyn> for Lsq<'_, '_> {
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Dyn>;
    type ParameterStorage = Owned<f64, Dyn>;

    fn set_params(&mut self, x: &DVector<f64>) {
        self.theta.copy_from(x);
    }

    fn params(&self) -> DVector<f64> {
        self.theta.clone()
    }

    fn residuals(&self) -> Option<DVector<f64>> {
        let mut r = DVector::zeros(self.m);
        let null = std::ptr::null_mut();
        let next = self.run.borrow_mut().eval(self.theta.as_ptr(), r.as_mut_ptr(), null, 0);
        (next == Next::Continue).then_some(r)
    }

    fn jacobian(&self) -> Option<DMatrix<f64>> {
        let mut j = DMatrix::zeros(self.m, self.theta.len());
        let null = std::ptr::null_mut();
        let next = self.run.borrow_mut().eval(self.theta.as_ptr(), null, j.as_mut_ptr(), 1);
        (next == Next::Continue).then_some(j)
    }
}

fn fit(job: &mut Job) {
    let t0 = Instant::now();
    let (n, p) = (job.n as usize, job.p as usize);
    let mut table = vec![0.0; n * job.table_len as usize];
    if !table.is_empty() {
        (job.prepare)(job.n, job.x, table.as_mut_ptr());
    }
    job.history_len = 0;
    let mut theta = unsafe { std::slice::from_raw_parts(job.theta0, p) }.to_vec();
    let solver = job.solver;
    let mut run = Run { job, table, t0, best: f64::INFINITY, evals: 0 };
    if solver == 2 {
        let run = RefCell::new(run);
        let lsq = Lsq { run: &run, theta: DVector::from_vec(theta), m: n };
        LevenbergMarquardt::new().minimize(lsq);
        let run = run.into_inner();
        run.job.elapsed_ms = run.ms();
    } else {
        let ctx = &mut run as *mut Run as *mut c_void;
        unsafe { rival_ceres(n as i32, p as i32, theta.as_mut_ptr(), solver, ctx, ceres_eval) };
        run.job.elapsed_ms = run.ms();
    }
}

/// Runs `len` jobs on `threads` threads, each taking the next job when free.
///
/// # Safety
/// `jobs` must point to `len` valid jobs whose buffers outlive the call.
#[no_mangle]
pub unsafe extern "C" fn rival_queue(jobs: *mut Job, len: usize, threads: usize) {
    struct Jobs(*mut Job);
    unsafe impl Sync for Jobs {}
    let (jobs, next) = (&Jobs(jobs), &AtomicUsize::new(0));
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= len {
            break;
        }
        fit(unsafe { &mut *jobs.0.add(i) }); // each index is handed out once
    };
    if threads <= 1 {
        return work();
    }
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(work);
        }
    });
}
