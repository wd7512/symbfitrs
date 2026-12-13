//! A fitting problem bound to its data.
//!
//! residual r(θ) = w ⊙ (f(x; θ) − y); loss = Σ r² / (m · denom).
//! For separable models f = Φ(β) α + c(β), the `sep` program outputs [c, Φ_0, …, Φ_{k-1}]
//! (α set to zero), with α = θ[linear_idx], β = θ[nonlinear_idx].

#[cfg(feature = "sketch-trial")]
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Arc;

use nalgebra::DMatrix;

use crate::expr::Compiled;
use crate::tape::{Bound, Program};

/// Instrumentation for the `sketch-trial` feature (process-global; the solver
/// is single-threaded per fit, benchmarks snapshot deltas around each case).
/// `SKETCH_VERIFY_REJECTS` turns on a measurement mode in which every
/// sketch-rejected trial is also evaluated in full (unrecorded) so a
/// would-have-been-accepted reject can be counted as a false reject; the
/// verification result is discarded and never affects the trajectory.
#[cfg(feature = "sketch-trial")]
pub static SKETCH_EVALS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "sketch-trial")]
pub static SKETCH_REJECTS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "sketch-trial")]
pub static SKETCH_FALSE_REJECTS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "sketch-trial")]
pub static SKETCH_VERIFY_REJECTS: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "sketch-trial")]
struct SketchTape {
    bound: Bound,
    y_eff: Vec<f64>,
    raw_y: Option<Vec<f64>>,
    w: Option<Vec<f64>>,
    out: Vec<f64>,
}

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
    #[cfg(feature = "sketch-trial")]
    sketch: Option<SketchTape>,
}

/// Shape checks for [`Problem::new`]: column count, column lengths, weight
/// length, non-empty targets. Returns `(m, p)`.
fn check_shapes(
    c: &Compiled,
    x: &[Vec<f64>],
    y: &[f64],
    w: &Option<Vec<f64>>,
) -> Result<(usize, usize), String> {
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
    Ok((m, p))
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
        let (m, p) = check_shapes(c, &x, &y, &w)?;
        let (y_eff, raw_y) = match &w {
            Some(w) => (y.iter().zip(w).map(|(a, b)| a * b).collect(), Some(y)),
            None => (y, None),
        };
        let lin = c.linear.clone();
        let tape = |prog| Tape::new(prog, &x, m, p);
        // Row-sketch tape (`sketch-trial`): the same `f` program bound to the
        // strided columns (rows 0, q, 2q, ...), so a sketch evaluation costs
        // ~1/q of a full residual instead of merely skipping the SSE reduction
        // over an already-computed full model vector. Static registers are
        // evaluated on the subset at bind time, once per problem. A bind
        // failure (e.g. a row-wise-output program, impossible for compiled
        // `f`) simply leaves screening off. The decision is per-fit: fixed
        // here and never revisited.
        #[cfg(feature = "sketch-trial")]
        let sketch = if m >= crate::constants::SKETCH_MIN_M {
            let q = crate::constants::SKETCH_STRIDE;
            let m_sub = m.div_ceil(q);
            let x_sub: Vec<Vec<f64>> = x
                .iter()
                .map(|col| (0..m).step_by(q).map(|i| col[i]).collect())
                .collect();
            Bound::new(c.f.clone(), &x_sub, m_sub, p)
                .ok()
                .map(|bound| SketchTape {
                    bound,
                    y_eff: (0..m).step_by(q).map(|i| y_eff[i]).collect(),
                    raw_y: raw_y
                        .as_ref()
                        .map(|y| (0..m).step_by(q).map(|i| y[i]).collect()),
                    w: w.as_ref()
                        .map(|w| (0..m).step_by(q).map(|i| w[i]).collect()),
                    out: vec![0.0; m_sub],
                })
        } else {
            None
        };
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
            #[cfg(feature = "sketch-trial")]
            sketch,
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

    /// Subset SSE Σ_{i∈S} r_i(θ)² over the strided rows S (`sketch-trial`
    /// only), with the subset row count. `None` when this problem has no
    /// sketch tape (small `m`, or a bind failure at construction). This is a
    /// screening statistic only: callers must not record it as a full loss.
    #[cfg(feature = "sketch-trial")]
    pub fn sketch_sse(&mut self, theta: &[f64]) -> Option<(f64, usize)> {
        use std::sync::atomic::Ordering;
        let tape = self.sketch.as_mut()?;
        SKETCH_EVALS.fetch_add(1, Ordering::Relaxed);
        let n_sub = tape.out.len();
        tape.bound.eval(theta);
        tape.bound.output_into(0, &mut tape.out);
        let mut sse = 0.0;
        if let (Some(w), Some(y)) = (&tape.w, &tape.raw_y) {
            for ((o, y), wi) in tape.out.iter_mut().zip(y).zip(w) {
                let r = weighted_difference(*o, *y, *wi);
                sse += r * r;
            }
        } else {
            for (o, y) in tape.out.iter().zip(&tape.y_eff) {
                let r = o - y;
                sse += r * r;
            }
        }
        Some((sse, n_sub))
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
}

#[cfg(all(test, feature = "sketch-trial"))]
mod sketch_tests {
    use super::*;

    fn data(m: usize) -> (Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..m).map(|i| 10.0 * i as f64 / (m - 1) as f64).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|t| (-0.8 * t).exp() * (2.3 * t).sin() + 0.4 + 0.01 * t)
            .collect();
        (x, y)
    }

    #[test]
    fn sketch_sse_matches_full_sse_on_the_same_rows() {
        let c = crate::expr::compile("exp(-a*x)*sin(b*x)+c", &["x".to_string()], None).unwrap();
        for weighted in [false, true] {
            let (x, y) = data(2048);
            let w = weighted.then(|| (0..2048).map(|i| 0.5 + (i % 7) as f64 * 0.13).collect());
            let mut prob = Problem::new(&c, vec![x], y, w).unwrap();
            for theta in [&[0.5, 1.5, 0.0][..], &[1.7, 4.2, -0.3][..]] {
                let mut full = vec![0.0; prob.m];
                let total = prob.residual(theta, &mut full);
                assert!(total.is_finite());
                let q = crate::constants::SKETCH_STRIDE;
                let want: f64 = full.iter().step_by(q).map(|r| r * r).sum();
                let (got, m_sub) = prob.sketch_sse(theta).expect("sketch tape bound");
                assert_eq!(m_sub, (prob.m).div_ceil(q));
                let rel = (got - want).abs() / want.max(1e-300);
                assert!(
                    rel < 1e-12,
                    "weighted={weighted} sketch {got} vs rows {want}"
                );
            }
        }
    }

    #[test]
    fn sketch_is_off_below_the_row_threshold() {
        let c = crate::expr::compile("exp(-a*x)*sin(b*x)+c", &["x".to_string()], None).unwrap();
        let (x, y) = data(512);
        let mut prob = Problem::new(&c, vec![x], y, None).unwrap();
        assert!(prob.sketch_sse(&[0.5, 1.5, 0.0]).is_none());
    }

    /// Screening is reject-only: a fit that exercises it still lands on the
    /// exact optimum (acceptance is always decided by a full evaluation).
    #[test]
    fn screened_fit_still_reaches_the_exact_floor() {
        let c = crate::expr::compile("exp(-a*x)*sin(b*x)", &["x".to_string()], None).unwrap();
        let (x, _) = data(2048);
        let y: Vec<f64> = x
            .iter()
            .map(|t| (-0.8 * t).exp() * (2.3 * t).sin())
            .collect();
        let mut prob = Problem::new(&c, vec![x], y, None).unwrap();
        let mut tr = crate::tracker::Tracker::new(60_000.0, prob.inv_scale);
        let status = crate::fit::fit(&mut prob, &[0.3, 5.0], &mut tr);
        assert!(
            matches!(
                status,
                crate::solvers::Status::Converged | crate::solvers::Status::Stalled
            ),
            "{status:?}"
        );
        assert!(tr.best_loss <= 1e-16, "best loss {}", tr.best_loss);
        let theta = tr.best_theta.expect("a best point");
        assert!(
            (theta[0] - 0.8).abs() < 1e-6 && (theta[1] - 2.3).abs() < 1e-6,
            "{theta:?}"
        );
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
}
