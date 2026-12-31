//! Bounds and a step limit on the sparse solve, as the dense loop applies them: parameters at a
//! bound that the gradient pushes against are held, and a step is clipped to the box and the cap.

use crate::solvers::core::Opts;

pub(super) struct Limits {
    lower: Vec<f64>,
    upper: Vec<f64>,
    pub(super) cap: Option<f64>,
}

impl Limits {
    /// None for a fit of `p` parameters with no bounds and no step limit.
    pub(super) fn new(o: &Opts, p: usize) -> Option<Self> {
        let side = |b: &Option<Vec<f64>>, free| b.clone().unwrap_or_else(|| vec![free; p]);
        (o.lower.is_some() || o.upper.is_some() || o.step_limit.is_some()).then(|| Limits {
            lower: side(&o.lower, f64::NEG_INFINITY),
            upper: side(&o.upper, f64::INFINITY),
            cap: o.step_limit,
        })
    }

    /// Whether parameter `j` has a bound of its own.
    pub(super) fn bounds(&self, j: usize) -> bool {
        self.lower[j] > f64::NEG_INFINITY || self.upper[j] < f64::INFINITY
    }

    /// Whether parameter `j`, at `value`, is held: its gradient pushes it out of the box.
    pub(super) fn holds(&self, j: usize, value: f64, gradient: f64) -> bool {
        value <= self.lower[j] && gradient > 0.0 || value >= self.upper[j] && gradient < 0.0
    }

    /// Where a step of parameter `j` from `from` to `to` may end.
    pub(super) fn clip(&self, j: usize, from: f64, to: f64) -> f64 {
        let inside = to.clamp(self.lower[j], self.upper[j]);
        match self.cap {
            Some(cap) => {
                let reach = cap * (1.0 + from.abs());
                inside.clamp(from - reach, from + reach)
            }
            None => inside,
        }
    }
}
