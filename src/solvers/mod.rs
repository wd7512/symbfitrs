//! Least-squares solvers over a generic residual function ([`Lsq`]).
//!
//! * [`core::solve`] — Levenberg–Marquardt
//! * [`full::FullLsq`] — the model's own residual and Jacobian
//! * [`varpro::VarPro`] — variable projection (Golub–Pereyra, Kaufman Jacobian): linear
//!   parameters are eliminated by a rank-revealing solve inside every residual evaluation

pub mod core;
pub mod full;
pub mod varpro;

use nalgebra::{DMatrix, DVector};

use crate::tracker::{Res, Tracker};

/// Box constraints with the unbounded sides filled in.
struct Bounds {
    lo: DVector<f64>,
    hi: DVector<f64>,
}

impl Bounds {
    fn new(n: usize, lower: &Option<Vec<f64>>, upper: &Option<Vec<f64>>) -> Bounds {
        let fill =
            |b: &Option<Vec<f64>>, v| DVector::from_vec(b.clone().unwrap_or_else(|| vec![v; n]));
        Bounds {
            lo: fill(lower, f64::NEG_INFINITY),
            hi: fill(upper, f64::INFINITY),
        }
    }

    /// Variables not held by an active bound, and the gradient (cosine) test over them.
    fn free_and_cosine(
        &self,
        x: &DVector<f64>,
        js: &DMatrix<f64>,
        r: &DVector<f64>,
    ) -> (Vec<usize>, f64) {
        let (grad, rn) = (js.tr_mul(r), r.norm());
        let free: Vec<_> = (0..x.len())
            .filter(|&j| {
                !((x[j] <= self.lo[j] && grad[j] > 0.0) || (x[j] >= self.hi[j] && grad[j] < 0.0))
            })
            .collect();
        let cosine = free
            .iter()
            .map(|&j| {
                let cn = js.column(j).norm();
                if cn > 0.0 {
                    grad[j].abs() / (cn * rn)
                } else {
                    0.0
                }
            })
            .fold(0.0, f64::max);
        (free, cosine)
    }
}

/// A residual vector r(x) ∈ ℝᵐ over n free variables, with its Jacobian.
pub trait Lsq {
    fn dims(&self) -> (usize, usize);
    fn tracker(&mut self) -> &mut Tracker;
    /// Evaluate r(x) into `r` and record the trial; returns Σ r² (non-finite on overflow).
    fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64>;
    /// The last evaluated trial becomes the current iterate (VarPro keeps its projection).
    fn accept(&mut self) {}
    /// Record `x`, a step from the accepted iterate with residual sum of squares `sse`, without
    /// evaluating it. False if the parameters there aren't known without doing so.
    fn keep(&mut self, from: &DVector<f64>, x: &DVector<f64>, sse: f64) -> bool;
    /// Jacobian at the accepted iterate. The solver checks finiteness during scaling.
    fn jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool>;
}

#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    Converged,
    Stalled,
    Deadline,
    Limit(&'static str),
    Failure(String),
}

impl Status {
    pub fn kind(&self) -> &'static str {
        match self {
            Status::Converged => "converged",
            Status::Stalled => "stalled",
            Status::Deadline => "deadline",
            Status::Limit(limit) => limit,
            Status::Failure(_) => "failure",
        }
    }
}
