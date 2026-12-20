//! symbfitrs: a CPU fitter for nonlinear least squares. See [Model::fit_predictors] for dense links.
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

impl Model {
    /// Fit a link function of linear predictors by unconstrained L-BFGS.
    ///
    /// Compile the link without variables. Each link parameter is one Xβ
    /// predictor. Pass one block of `x.ncols()` coefficients per parameter,
    /// in model order. For example, the link `u/(1+v^2)` takes `[βu, βv]`.
    /// The tracker reports mean squared error, history and best coefficients.
    /// The deadline is cooperative and checked before each evaluation.
    /// A stalled fit can still have finite best coefficients. No bounds, weights
    /// or regularization are applied. Use a differentiable link.
    ///
    /// ```
    /// let link = symbfitrs::compile("tanh(z)", &[], None)?;
    /// let x = nalgebra::DMatrix::identity(2, 2);
    /// let (_, tracker) = link.fit_predictors(&x, &[0.1, 0.2], &[0.0, 0.0], 1000.)?;
    /// assert!(tracker.best_loss < 1e-12);
    /// # Ok::<(), String>(())
    /// ```
    pub fn fit_predictors(
        &self,
        x: &nalgebra::DMatrix<f64>,
        y: &[f64],
        start: &[f64],
        budget_ms: f64,
    ) -> Result<(solvers::Status, tracker::Tracker), String> {
        if !self.variables.is_empty()
            || y.is_empty()
            || x.nrows() != y.len()
            || x.ncols() == 0
            || x.ncols().checked_mul(self.params.len()) != Some(start.len())
        {
            return Err("expected a variable-free link, matching rows and one coefficient block per parameter".into());
        }
        if !budget_ms.is_finite() || budget_ms <= 0.0 {
            return Err("expected a finite positive budget_ms".into());
        }
        let mut tr = tracker::Tracker::new(budget_ms, 1.0 / y.len() as f64);
        let status = solvers::varpro::fit_predictors(self, x, y, start, &mut tr)?;
        Ok((status, tr))
    }
}
