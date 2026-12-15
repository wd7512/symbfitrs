//! A fitting problem bound to its data.
//!
//! residual r(θ) = w ⊙ (f(x; θ) − y); loss = Σ r² / (m · denom).
//! For separable models f = Φ(β) α + c(β), the `sep` program outputs [c, Φ_0, …, Φ_{k-1}]
//! (α set to zero), with α = θ[linear_idx], β = θ[nonlinear_idx].

use std::sync::Arc;

use nalgebra::DMatrix;

use crate::expr::Compiled;
use crate::tape::{Bound, Program};

#[inline]
fn weighted_difference(a: f64, b: f64, w: f64) -> f64 {
    let difference = a - b;
    if difference.is_finite() {
        difference * w
    } else {
        a * w - b * w
    }
}

pub struct Tape(Arc<Program>, Option<Bound>);

impl Tape {
    // Lazy binding cannot return a layout error to the caller. Bind eagerly only
    // when the worst case (every op holds a full column) could exceed the limit.
    fn new(prog: &Arc<Program>, x: &[Vec<f64>], m: usize, p: usize) -> Result<Self, String> {
        let bound = if prog.ops.len().saturating_mul(m) > crate::tape::MAX_SLOTS {
            Some(Bound::new(prog.clone(), x, m, p)?)
        } else {
            None
        };
        Ok(Self(prog.clone(), bound))
    }

    fn get(&mut self, x: &[Vec<f64>], m: usize, p: usize) -> &mut Bound {
        self.1.get_or_insert_with(|| {
            Bound::new(self.0.clone(), x, m, p).expect("validated compiled model")
        })
    }
}

pub struct Problem {
    pub p: usize,
    pub m: usize,
    pub y_eff: Vec<f64>,
    raw_y: Option<Vec<f64>>,
    pub w: Option<Vec<f64>>,
    pub inv_scale: f64, // 1 / (m · denom)
    pub lin: Vec<usize>,
    pub nonlin: Vec<usize>,
    x: Vec<Vec<f64>>,
    f: Tape,
    fj: Tape,
    fj_nonlin: Option<Tape>,
    pub sep: Option<Tape>,
}

impl Problem {
    /// Bind a compiled model to data: `x` holds one column per variable; loss = mean of r².
    pub fn new(
        c: &Compiled,
        x: impl Into<Vec<Vec<f64>>>,
        y: Vec<f64>,
        w: Option<Vec<f64>>,
    ) -> Result<Problem, String> {
        let x = x.into();
        let (m, p) = (y.len(), c.params.len());
        let (columns, expected) = (x.len(), c.variables.len());
        if columns != expected {
            return Err(format!(
                "expected {expected} variable columns, got {columns}"
            ));
        }
        if let Some(n) = x.iter().map(Vec::len).find(|n| *n != m) {
            return Err(format!("x has a column of length {n}, y has length {m}"));
        }
        if w.as_ref().is_some_and(|w| w.len() != m) {
            return Err(format!("weights must have length {m}"));
        }
        if m == 0 {
            return Err("no data points".into());
        }
        let (y_eff, raw_y) = match &w {
            Some(w) => (y.iter().zip(w).map(|(a, b)| a * b).collect(), Some(y)),
            None => (y, None),
        };
        let lin = c.linear.clone();
        let tape = |prog| Tape::new(prog, &x, m, p);
        Ok(Problem {
            p,
            m,
            y_eff,
            raw_y,
            w,
            inv_scale: 1.0 / m as f64,
            nonlin: (0..p).filter(|i| !lin.contains(i)).collect(),
            lin,
            f: tape(&c.f)?,
            fj: tape(&c.fj)?,
            fj_nonlin: c.fj_nonlin.as_ref().map(tape).transpose()?,
            sep: c.sep.as_ref().map(tape).transpose()?,
            x,
        })
    }

    /// r = w (f − y); returns Σ r² (non-finite if the model overflowed).
    pub fn residual(&mut self, theta: &[f64], out: &mut [f64]) -> f64 {
        let f = self.f.get(&self.x, self.m, self.p);
        f.eval(theta);
        f.output_into(0, out);
        let mut sse = 0.0;
        if let (Some(w), Some(y)) = (&self.w, &self.raw_y) {
            for ((o, y), w) in out.iter_mut().zip(y).zip(w) {
                *o = weighted_difference(*o, *y, *w);
                sse += *o * *o;
            }
        } else {
            for (o, y) in out.iter_mut().zip(&self.y_eff) {
                *o -= y;
                sse += *o * *o;
            }
        }
        sse
    }

    pub fn derivative_tape(&mut self) -> &mut Bound {
        self.fj.get(&self.x, self.m, self.p)
    }

    /// Weighted Jacobian of the full model, m × p (column-major).
    pub fn jacobian(&mut self, theta: &[f64], jac: &mut DMatrix<f64>) {
        let m = self.m;
        let fj = self.fj.get(&self.x, m, self.p);
        fj.eval(theta);
        let s = jac.as_mut_slice();
        for j in 0..self.p {
            let col = &mut s[j * m..(j + 1) * m];
            fj.output_into(1 + j, col);
        }
        if let Some(w) = &self.w {
            for j in 0..self.p {
                for (v, wi) in s[j * m..(j + 1) * m].iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        }
    }

    /// Weighted nonlinear-parameter columns of the Jacobian at θ, m × (p − k).
    pub fn jacobian_nonlinear(&mut self, theta: &[f64], out: &mut DMatrix<f64>) {
        let m = self.m;
        let (tape, nonlinear_only) = match &mut self.fj_nonlin {
            Some(tape) => (tape, true),
            None => (&mut self.fj, false),
        };
        let tape = tape.get(&self.x, m, self.p);
        tape.eval(theta);
        let s = out.as_mut_slice();
        for (c, &j) in self.nonlin.iter().enumerate() {
            let register = if nonlinear_only { c } else { j + 1 };
            tape.output_into(register, &mut s[c * m..(c + 1) * m]);
        }
        if let Some(w) = &self.w {
            for c in 0..self.nonlin.len() {
                for (v, wi) in s[c * m..(c + 1) * m].iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        }
    }

    /// Weighted target `w (y − c)` and basis `w Φ` at θ (α ignored).
    pub fn separable_target(&mut self, theta: &[f64], target: &mut [f64], phi: &mut DMatrix<f64>) {
        let m = self.m;
        let sep = self
            .sep
            .as_mut()
            .expect("separable() on a model without linear params");
        let sep = sep.get(&self.x, m, self.p);
        sep.eval(theta);
        sep.output_into(0, target);
        let s = phi.as_mut_slice();
        for k in 0..self.lin.len() {
            sep.output_into(1 + k, &mut s[k * m..(k + 1) * m]);
        }
        if let Some(w) = &self.w {
            let y = self
                .raw_y
                .as_ref()
                .expect("weighted data retains raw targets");
            for ((v, yi), wi) in target.iter_mut().zip(y).zip(w) {
                *v = weighted_difference(*yi, *v, *wi);
            }
            for k in 0..self.lin.len() {
                for (v, wi) in s[k * m..(k + 1) * m].iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        } else {
            for (v, y) in target.iter_mut().zip(&self.y_eff) {
                *v = y - *v;
            }
        }
    }

    pub fn loss(&self, sse: f64) -> f64 {
        sse * self.inv_scale
    }

    /// First data column (for single-variable start estimators).
    pub(crate) fn column0(&self) -> Option<&[f64]> {
        self.x.first().map(Vec::as_slice)
    }
}

/// The worst violation of a set of predictions against output limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OutputCheck {
    /// False when any prediction is outside the limits or non-finite.
    pub feasible: bool,
    /// Index of the worst prediction; `None` when all are inside (or there are none).
    pub worst_index: Option<usize>,
    pub worst_value: Option<f64>,
    /// Largest escape from the limits; `inf` when a prediction is non-finite.
    pub worst_violation: f64,
    pub n_nonfinite: usize,
}

/// Check `values` against `lower`/`upper`: `None` is unbounded on that side, a
/// one-element slice is a scalar limit for every value, and a slice of
/// `values.len()` is pointwise. NaN limits and a lower limit above its upper
/// limit are errors.
pub(crate) fn check_output_bounds(
    values: &[f64],
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
) -> Result<OutputCheck, String> {
    for (name, limit) in [("lower", lower), ("upper", upper)] {
        if let Some(b) = limit {
            if b.len() != 1 && b.len() != values.len() {
                return Err(format!("{name} must have 1 or {} values", values.len()));
            }
            if b.iter().any(|v| v.is_nan()) {
                return Err(format!("{name} bounds are NaN"));
            }
        }
    }
    let at = |b: Option<&[f64]>, i: usize, unbounded: f64| {
        b.map_or(unbounded, |b| if b.len() == 1 { b[0] } else { b[i] })
    };
    if (0..values.len()).any(|i| at(lower, i, f64::NEG_INFINITY) > at(upper, i, f64::INFINITY)) {
        return Err("lower output limit exceeds upper output limit".into());
    }
    let mut check = OutputCheck {
        feasible: true,
        worst_index: None,
        worst_value: None,
        worst_violation: 0.0,
        n_nonfinite: 0,
    };
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            check.n_nonfinite += 1;
        }
        let violation = if v.is_finite() {
            (at(lower, i, f64::NEG_INFINITY) - v)
                .max(v - at(upper, i, f64::INFINITY))
                .max(0.0)
        } else {
            f64::INFINITY
        };
        if violation > check.worst_violation {
            check.worst_violation = violation;
            check.worst_index = Some(i);
            check.worst_value = Some(v);
        }
    }
    check.feasible = check.worst_violation == 0.0;
    Ok(check)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;

    #[test]
    fn weighted_residual_subtracts_before_scaling() {
        let model = compile("x + a", &["x".into()], None).unwrap();
        let mut prob = Problem::new(
            &model,
            vec![vec![1e16, 1e308]],
            vec![1e16 - 2.0, -1e308],
            Some(vec![0.1, 1e-308]),
        )
        .unwrap();
        let mut residual = [0.0; 2];
        prob.residual(&[0.0], &mut residual);
        assert!((residual[0] - 0.2).abs() < 1e-15);
        assert!((residual[1] - 2.0).abs() < 1e-15);
    }

    #[test]
    fn output_bounds_report_the_worst_violation() {
        let c =
            check_output_bounds(&[0.0, 2.0, 0.5], Some(&[0.0]), Some(&[1.0, 1.0, 1.0])).unwrap();
        assert!(!c.feasible);
        assert_eq!(c.worst_index, Some(1));
        assert_eq!(c.worst_value, Some(2.0));
        assert_eq!(c.worst_violation, 1.0);
        assert_eq!(c.n_nonfinite, 0);
    }

    #[test]
    fn output_bounds_count_nonfinite_and_reject_bad_limits() {
        let c = check_output_bounds(&[1.0, f64::INFINITY, f64::NAN], None, Some(&[10.0])).unwrap();
        assert!(!c.feasible);
        assert_eq!(c.n_nonfinite, 2);
        assert_eq!(c.worst_violation, f64::INFINITY);
        assert_eq!(c.worst_index, Some(1));
        assert!(check_output_bounds(&[1.0], Some(&[2.0]), Some(&[1.0])).is_err());
        assert!(check_output_bounds(&[1.0, 2.0], Some(&[0.0; 3]), None).is_err());
        assert!(check_output_bounds(&[1.0], Some(&[f64::NAN]), None).is_err());
        assert!(check_output_bounds(&[], None, None).unwrap().feasible);
        let inside = check_output_bounds(&[0.0, 1.0], Some(&[0.0]), Some(&[1.0])).unwrap();
        assert!(inside.feasible);
        assert_eq!(inside.worst_index, None);
    }

    #[test]
    fn weighted_projection_subtracts_offset_before_scaling() {
        let model = compile("a*x + 1e16*exp(b)", &["x".into()], None).unwrap();
        let mut prob =
            Problem::new(&model, vec![vec![0.0]], vec![1e16 - 2.0], Some(vec![0.1])).unwrap();
        let mut target = [0.0];
        let mut phi = DMatrix::zeros(1, 1);
        prob.separable_target(&[0.0, 0.0], &mut target, &mut phi);
        assert_eq!(target, [-0.2]);
    }
}
