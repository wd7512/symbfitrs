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

mod bends;
mod blocked;
pub mod constants;
pub mod driver;
pub mod expr;
mod finish;
pub mod fit;
mod hash;
mod jumps;
pub mod linalg;
mod parts;
pub mod problem;
#[cfg(feature = "python")]
mod python;
mod room;
pub(crate) mod shape_start;
pub mod solvers;
mod sparse;
pub mod special;
pub mod spectral;
mod tanh_init;
pub mod tape;
pub mod tracker;
mod trig;

pub use driver::{compile, fit_many, CompiledModel as Model, Data, FitJob, FitOptions, FitResult};
