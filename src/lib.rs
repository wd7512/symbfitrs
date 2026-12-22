//! symbfitrs: a fast CPU fitter for nonlinear least squares with < 100 parameters.
//!
//! * [`constants`] every numerical tolerance and threshold the solvers use
//! * [`tape`]     vectorised expression tapes (model, Jacobian, separable parts)
//! * [`problem`]  a bound fitting problem (data + tapes + starts)
//! * [`tracker`]  deadline, best-so-far, checkpoint and counter bookkeeping shared by all solvers
//! * [`linalg`]   rank-revealing QR→SVD factorisation used for every least-squares step
//! * [`solvers`]  Levenberg–Marquardt on full or variable-projected residuals
//! * [`fit`]      variable projection + LM with its structural degenerate cases
//! * [`expr`]     expression strings → tapes (parsing, differentiation, linear detection)
//! * [`driver`]   single fits and threaded batches of (expression, data) jobs

pub mod constants;
pub mod driver;
pub mod expr;
pub mod fit;
pub mod linalg;
pub mod problem;
#[cfg(feature = "python")]
mod python;
pub(crate) mod shape_start;
pub mod solvers;
pub mod special;
pub mod spectral;
mod tanh_init;
pub mod tape;
pub mod tracker;

pub use driver::{compile, fit_many, CompiledModel as Model, Data, FitJob, FitOptions, FitResult};

/// Calibration only, reverted in the next commit: never called, it just shifts where code lies.
#[no_mangle]
pub extern "C" fn gate_calibration_padding(mut x: f64) -> f64 {
    for i in 1..64 {
        x += (x * f64::from(i)).sin().exp().ln_1p().sqrt().atan().tanh().cbrt();
    }
    x
}
