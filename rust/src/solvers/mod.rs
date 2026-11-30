//! Least-squares solvers over a generic residual function ([`Lsq`]).
//!
//! * [`core::solve`] — Levenberg–Marquardt
//! * [`adam::solve`] — Adam (first-order, exact gradients), an alternative to LM
//! * [`full::FullLsq`] — the model's own residual and Jacobian
//! * [`varpro::VarPro`] — variable projection (Golub–Pereyra, Kaufman Jacobian): linear
//!   parameters are eliminated by a rank-revealing solve inside every residual evaluation

pub mod adam;
pub mod core;
pub mod full;
pub mod varpro;

use nalgebra::{DMatrix, DVector};

use crate::tracker::{Res, Tracker};

/// A residual vector r(x) ∈ ℝᵐ over n free variables, with its Jacobian.
pub trait Lsq {
    fn n(&self) -> usize;
    fn m(&self) -> usize;
    fn tracker(&mut self) -> &mut Tracker;
    /// Evaluate r(x) into `r` and record the trial; returns Σ r² (non-finite on overflow).
    fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64>;
    /// The last evaluated trial becomes the current iterate (VarPro keeps its projection).
    fn accept(&mut self) {}
    /// Jacobian at the current (last accepted) iterate; Ok(false) if non-finite.
    fn jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool>;
    /// `JᵀJ` and `Jᵀr` at the current iterate without materialising `J`, if this solver can.
    /// `None` sends the LM core to the ordinary `jacobian` + factor path.
    fn normal_equations(
        &mut self,
        _x: &DVector<f64>,
        _r: &DVector<f64>,
    ) -> Res<Option<(DMatrix<f64>, DVector<f64>)>> {
        Ok(None)
    }
    /// Jacobian at the current iterate, for callers that check finiteness themselves (the LM
    /// scaling pass rejects a non-finite column norm). Defaults to the checked `jacobian`.
    fn jacobian_unchecked(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        self.jacobian(x, j)
    }
    /// Residual (recorded as a trial, like [`residual`](Self::residual)) and Jacobian at `x`:
    /// returns (Σ r², Jacobian finite). Solvers that need both at every point use this; the
    /// default evaluates them separately.
    fn residual_jacobian(&mut self, x: &DVector<f64>, r: &mut DVector<f64>, j: &mut DMatrix<f64>) -> Res<(f64, bool)> {
        let sse = self.residual(x, r)?;
        if !sse.is_finite() {
            return Ok((sse, false));
        }
        self.accept();
        Ok((sse, self.jacobian(x, j)?))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    Converged,
    Stalled,
    Deadline,
    /// `max_steps` accepted updates were taken.
    MaxSteps,
    Failure(String),
}

impl Status {
    pub fn kind(&self) -> &'static str {
        match self {
            Status::Converged => "converged",
            Status::Stalled => "stalled",
            Status::Deadline => "deadline",
            Status::MaxSteps => "max_steps",
            Status::Failure(_) => "failure",
        }
    }
}
