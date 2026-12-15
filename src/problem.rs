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

/// An opt-in reparameterisation of one parameter: the solver works in the
/// optimised variable `z`, the model always sees the physical `θ = phys(z)`.
/// Starts and results stay physical; `opt_of` is the inverse used for starts
/// and bounds, and returns `None` outside the open domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Transform {
    /// θ = exp(z) ∈ (0, ∞): for positive parameters spanning orders of magnitude.
    Log,
    /// θ = lo + (hi − lo)·σ(z) ∈ (lo, hi): a parameter confined to a finite interval.
    Logit(f64, f64),
}

impl Transform {
    /// Physical θ at optimised z (may overflow to ∞ for `Log`; the solver then
    /// rejects the trial as non-finite). The logit form needs no branch: for
    /// very negative z, exp(−z) overflows to ∞ and the quotient is exactly 0.
    pub(crate) fn phys(&self, z: f64) -> f64 {
        match self {
            Transform::Log => z.exp(),
            Transform::Logit(lo, hi) => lo + (hi - lo) / (1.0 + (-z).exp()),
        }
    }

    /// dθ/dz at z, for the chain rule on Jacobian columns.
    pub(crate) fn deriv(&self, z: f64) -> f64 {
        let t = self.phys(z);
        match self {
            Transform::Log => t,
            // Ratio first: (t-lo)*(hi-t) overflows for spans above ~1e154
            // although the derivative itself is finite (see tests below).
            Transform::Logit(lo, hi) => ((t - lo) / (hi - lo)) * (hi - t),
        }
    }

    /// Optimised z for a physical θ, or `None` if θ is outside the open domain.
    pub(crate) fn opt_of(&self, theta: f64) -> Option<f64> {
        match self {
            Transform::Log => (theta > 0.0 && theta.is_finite()).then(|| theta.ln()),
            Transform::Logit(lo, hi) => {
                (*lo < theta && theta < *hi).then(|| (theta - lo).ln() - (hi - theta).ln())
            }
        }
    }

    /// Map physical bounds to optimised bounds: a side at or beyond the domain
    /// edge becomes ∓∞ (log's ≤ 0 lower bound is unreachable anyway); bounds
    /// disjoint from the domain are an error.
    pub(crate) fn z_bounds(&self, lo: f64, hi: f64) -> Result<(f64, f64), &'static str> {
        let (a, b) = match self {
            Transform::Log => (0.0, f64::INFINITY),
            Transform::Logit(dlo, dhi) => (*dlo, *dhi),
        };
        // The span must also be finite: hi-lo = ∞ would make phys/deriv
        // overflow (midpoint derivative span/4 is then unrepresentable).
        let bad_logit = matches!(self, Transform::Logit(..))
            && !(a.is_finite() && b.is_finite() && a < b && (b - a).is_finite());
        if bad_logit || hi <= a || lo >= b {
            return Err("bounds do not meet the transform's domain");
        }
        let zl = if lo <= a {
            f64::NEG_INFINITY
        } else {
            self.opt_of(lo).ok_or("outside domain")?
        };
        let zh = if hi >= b {
            f64::INFINITY
        } else {
            self.opt_of(hi).ok_or("outside domain")?
        };
        (zl <= zh)
            .then_some((zl, zh))
            .ok_or("bounds outside the transform's domain")
    }
}

/// Physical bounds → optimised bounds, one pair per parameter (identity
/// entries unchanged, missing sides ±∞); `None` if a transformed parameter's
/// bounds are infeasible. Missing sides come back as ±∞; the caller decides
/// whether an all-unbounded result means no bounds at all.
pub(crate) fn to_opt_bounds(
    spec: &[Option<Transform>],
    lower: &Option<Vec<f64>>,
    upper: &Option<Vec<f64>>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut lo_vec = Vec::with_capacity(spec.len());
    let mut hi_vec = Vec::with_capacity(spec.len());
    for (i, s) in spec.iter().enumerate() {
        let l = lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
        let h = upper.as_ref().map_or(f64::INFINITY, |b| b[i]);
        let (l, h) = s.map_or(Some((l, h)), |t| t.z_bounds(l, h).ok())?;
        lo_vec.push(l);
        hi_vec.push(h);
    }
    Some((lo_vec, hi_vec))
}

/// Whether any entry of a per-parameter transform spec is `Some`.
pub(crate) fn any_transform(spec: &[Option<Transform>]) -> bool {
    spec.iter().any(|t| t.is_some())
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
        self.weight(s, self.p);
    }

    /// Multiply the first `cols` column-major blocks of `s` by the weights.
    fn weight(&self, s: &mut [f64], cols: usize) {
        if let Some(w) = &self.w {
            for (v, wi) in s[..cols * self.m].iter_mut().zip(w.iter().cycle()) {
                *v *= wi;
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
        self.weight(s, self.nonlin.len());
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
        } else {
            for (v, y) in target.iter_mut().zip(&self.y_eff) {
                *v = y - *v;
            }
        }
        self.weight(s, self.lin.len());
    }

    pub fn loss(&self, sse: f64) -> f64 {
        sse * self.inv_scale
    }

    /// First data column (for single-variable start estimators).
    pub(crate) fn column0(&self) -> Option<&[f64]> {
        self.x.first().map(Vec::as_slice)
    }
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
    fn weighted_projection_subtracts_offset_before_scaling() {
        let model = compile("a*x + 1e16*exp(b)", &["x".into()], None).unwrap();
        let mut prob =
            Problem::new(&model, vec![vec![0.0]], vec![1e16 - 2.0], Some(vec![0.1])).unwrap();
        let mut target = [0.0];
        let mut phi = DMatrix::zeros(1, 1);
        prob.separable_target(&[0.0, 0.0], &mut target, &mut phi);
        assert_eq!(target, [-0.2]);
    }

    #[test]
    fn transform_roundtrips_and_derivatives_match_finite_differences() {
        for (t, theta, z) in [
            (Transform::Log, 3.7, 1.3),
            (Transform::Logit(-2.0, 5.0), 1.1, 0.4),
            (Transform::Logit(0.0, 1.0), 0.25, -1.1),
        ] {
            assert!((t.phys(t.opt_of(theta).unwrap()) - theta).abs() < 1e-12);
            assert!((t.opt_of(t.phys(z)).unwrap() - z).abs() < 1e-12);
            let h = 1e-6;
            let fd = (t.phys(z + h) - t.phys(z - h)) / (2.0 * h);
            assert!((t.deriv(z) - fd).abs() < 1e-6 * fd.abs().max(1.0), "{t:?}");
        }
    }

    #[test]
    fn transform_domains_and_bounds_are_handled() {
        assert_eq!(Transform::Log.opt_of(0.0), None);
        assert_eq!(Transform::Log.opt_of(-1.0), None);
        assert_eq!(Transform::Log.opt_of(f64::NAN), None);
        assert_eq!(Transform::Logit(0.0, 1.0).opt_of(0.0), None);
        assert_eq!(Transform::Logit(0.0, 1.0).opt_of(1.0), None);
        assert!(Transform::Logit(1.0, 1.0)
            .z_bounds(f64::NEG_INFINITY, f64::INFINITY)
            .is_err());
        assert!(Transform::Logit(0.0, f64::INFINITY)
            .z_bounds(0.0, 1.0)
            .is_err());
        // A log bound at or below zero is unreachable: no lower bound in z.
        assert_eq!(
            Transform::Log.z_bounds(-3.0, f64::INFINITY),
            Ok((f64::NEG_INFINITY, f64::INFINITY))
        );
        assert_eq!(
            Transform::Log.z_bounds(2.0, 8.0),
            Ok((2.0f64.ln(), 8.0f64.ln()))
        );
        assert!(Transform::Log.z_bounds(f64::NEG_INFINITY, 0.0).is_err());
        // Logit endpoints map to unbounded z; disjoint bounds are rejected.
        assert_eq!(
            Transform::Logit(0.0, 1.0).z_bounds(0.0, 1.0),
            Ok((f64::NEG_INFINITY, f64::INFINITY))
        );
        assert!(Transform::Logit(0.0, 1.0).z_bounds(2.0, 3.0).is_err());
        assert!(Transform::Logit(0.0, 1.0).z_bounds(0.5, 0.5).is_ok());
        // A span that overflows f64 is rejected (phys/deriv would overflow);
        // a merely huge finite span is accepted with a finite derivative.
        assert!(Transform::Logit(-1e308, 1e308)
            .z_bounds(f64::NEG_INFINITY, f64::INFINITY)
            .is_err());
        let wide = Transform::Logit(0.0, 1e200);
        assert!(wide.z_bounds(f64::NEG_INFINITY, f64::INFINITY).is_ok());
        assert_eq!(Transform::Logit(-1e200, 1e200).deriv(0.0), 5e199);
        let z = wide.opt_of(1e199).unwrap();
        let d = wide.deriv(z);
        assert!(d.is_finite() && (d - 9e198).abs() < 1e-12 * 9e198, "{d}");
        // Vector helpers: an invalid transformed start fails the whole vector.
        let spec = [None, Some(Transform::Log)];
        assert_eq!(
            crate::tracker::to_opt_vec(&spec, &[1.0, 2.0]),
            Some(vec![1.0, 2.0f64.ln()])
        );
        assert_eq!(crate::tracker::to_opt_vec(&spec, &[1.0, 0.0]), None);
    }
}
