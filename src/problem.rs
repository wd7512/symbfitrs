//! A fitting problem bound to its data.
//!
//! residual r(θ) = w ⊙ (f(x; θ) − y); loss = Σ r² / (m · denom).
//! For separable models f = Φ(β) α + c(β), the `sep` program outputs [c, Φ_0, …, Φ_{k-1}]
//! (α set to zero), with α = θ[linear_idx], β = θ[nonlinear_idx].

use std::sync::Arc;

use nalgebra::DMatrix;

use crate::constants::{ZERO_TAILS_PARAMS, ZERO_TAILS_SAMPLES};
use crate::driver::Data;
use crate::expr::{bin_f, un_f, Compiled};
use crate::tape::{Bound, Op, Program, Un};

#[inline]
fn weighted_difference(a: f64, b: f64, w: f64) -> f64 {
    let difference = a - b;
    if difference.is_finite() {
        difference * w
    } else {
        a * w - b * w
    }
}

pub struct Tape(pub(crate) Arc<Program>, Option<Bound>);

impl Tape {
    // Binding is lazy: its buffer can be many gigabytes, and a sparse fit never needs it. It
    // cannot return a layout error to the caller, so check here when the worst case (every op
    // holds a full column) could exceed the limit.
    fn new(prog: &Arc<Program>, x: &[Vec<f64>], m: usize, p: usize) -> Result<Self, String> {
        if prog.ops.len().saturating_mul(m) > crate::tape::MAX_SLOTS {
            Bound::checked(prog.clone(), x, m, p, false)?;
        }
        Ok(Self(prog.clone(), None))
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
    /// rejects the trial as non-finite). Compute the logit distance from the
    /// nearer endpoint to avoid overflow and preserve small representable tails.
    pub(crate) fn phys(&self, z: f64) -> f64 {
        match self {
            Transform::Log => z.exp(),
            Transform::Logit(lo, hi) => {
                let e = (-z.abs()).exp();
                let tail = (hi - lo) * e / (1.0 + e);
                if z < 0.0 {
                    lo + tail
                } else {
                    hi - tail
                }
            }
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
        if bad_logit || lo.is_nan() || hi.is_nan() || lo > hi || hi <= a || lo >= b {
            return Err("bounds do not meet the transform's domain");
        }
        // Disjoint intervals were rejected above, so only an outer
        // endpoint can fail the inverse mapping.
        Ok((
            self.opt_of(lo).unwrap_or(f64::NEG_INFINITY),
            self.opt_of(hi).unwrap_or(f64::INFINITY),
        ))
    }
}

pub struct Problem {
    pub p: usize,
    pub m: usize,
    pub y_eff: Vec<f64>,
    pub(crate) raw_y: Option<Vec<f64>>,
    pub w: Option<Vec<f64>>,
    pub inv_scale: f64, // 1 / (m · denom)
    pub lin: Vec<usize>,
    pub nonlin: Vec<usize>,
    /// Positions in `nonlin` of the parameters that the linear ones absorb.
    pub(crate) absorbed: Vec<usize>,
    pub(crate) x: Vec<Vec<f64>>,
    pub(crate) f: Tape,
    fj: Tape,
    /// The θ whose values the split tape (`sep`, or `fj` without linear params) holds, else
    /// empty: its derivatives then need only the rest of the tape.
    held: Vec<f64>,
    head: usize,
    /// Not so when `sep`'s values read a linear parameter, which they are given as 0.
    reuse: bool,
    pub sep: Option<Tape>,
    pub(crate) checks: (bool, bool, bool, bool),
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
        let tape = |prog| Tape::new(prog, &x, m, p);
        let split = tape(&c.split.0)?;
        let (fj, sep) = if c.linear.is_empty() {
            (split, None)
        } else {
            (tape(&c.fj)?, Some(split))
        };
        let linear = |op: &Op| matches!(op, Op::Param(j) if c.linear.contains(&(*j as usize)));
        let reuse = !c.split.0.ops[..c.split.1].iter().any(linear);
        Ok(Problem {
            p,
            m,
            y_eff,
            raw_y,
            w,
            inv_scale: 1.0 / m as f64,
            nonlin: (0..p).filter(|i| !c.linear.contains(i)).collect(),
            lin: c.linear.clone(),
            f: tape(&c.f)?,
            fj,
            held: Vec::new(),
            head: c.split.1,
            reuse,
            sep,
            x,
            checks: c.checks,
            absorbed: c.absorbed.clone(),
        })
    }

    /// r = w (f − y); returns Σ r² (non-finite if the model overflowed).
    pub fn residual(&mut self, theta: &[f64], out: &mut [f64]) -> f64 {
        let f = if self.lin.is_empty() {
            theta.clone_into(&mut self.held);
            let fj = self.fj.get(&self.x, self.m, self.p);
            fj.eval_head(self.head, theta);
            fj
        } else {
            let f = self.f.get(&self.x, self.m, self.p);
            f.eval(theta);
            f
        };
        f.output_into(0, out);
        self.weighted_sse(out)
    }

    /// Σ r² for predictions in `out`, in place converted to weighted residuals.
    fn weighted_sse(&self, out: &mut [f64]) -> f64 {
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

    /// The model's tape, giving the arguments of its steps and signs instead of its value.
    pub(crate) fn step_args(&self) -> Option<Bound> {
        let ops = self.f.0.ops.clone();
        let outputs = (ops.iter())
            .filter_map(|op| match *op {
                Op::Un(Un::Step | Un::Sign, arg) => Some(vec![arg]),
                _ => None,
            })
            .collect();
        Bound::new(Arc::new(Program { ops, outputs }), &self.x, self.m, self.p).ok()
    }

    /// The Jacobian's `columns` and then the residual, m rows, with parameter `j` set to its own
    /// value `at` each data point.
    pub(crate) fn rows(
        &self,
        theta: &[f64],
        j: usize,
        at: Vec<f64>,
        columns: &[usize],
    ) -> Option<DMatrix<f64>> {
        let mut x = self.x.clone();
        x.push(at);
        let mut program = (*self.fj.0).clone();
        for op in &mut program.ops {
            if *op == Op::Param(j as u32) {
                *op = Op::Var(self.x.len() as u32);
            }
        }
        let mut fj = Bound::new(Arc::new(program), &x, self.m, self.p).ok()?;
        fj.eval(theta);
        let mut rows = DMatrix::zeros(self.m, columns.len() + 1);
        let (jac, residual) = rows.as_mut_slice().split_at_mut(self.m * columns.len());
        for (column, &k) in jac.chunks_exact_mut(self.m).zip(columns) {
            fj.output_into(1 + k, column);
        }
        self.finish_columns(jac);
        fj.output_into(0, residual);
        self.weighted_sse(residual);
        Some(rows)
    }

    /// Loss if the expression ran in float32 on this data; see [`eval_f32`].
    fn loss_f32(&mut self, theta: &[f64]) -> f64 {
        let mut pred = eval_f32(&self.f.0, &self.x, theta, self.m);
        self.loss(self.weighted_sse(&mut pred))
    }

    /// Weight derivative or basis columns, then drop what underflows.
    fn finish_columns(&self, s: &mut [f64]) {
        if let Some(w) = &self.w {
            for chunk in s.chunks_mut(self.m) {
                for (v, wi) in chunk.iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        }
        if self.p >= ZERO_TAILS_PARAMS {
            zero_tails(s, self.m);
        }
    }

    pub fn derivative_tape(&mut self) -> &mut Bound {
        self.held.clear();
        self.fj.get(&self.x, self.m, self.p)
    }

    /// Weighted Jacobian of the full model, m × p (column-major).
    pub fn jacobian(&mut self, theta: &[f64], jac: &mut DMatrix<f64>) {
        let m = self.m;
        let fj = self.fj.get(&self.x, m, self.p);
        if self.lin.is_empty() && !self.held.is_empty() && self.held == theta {
            fj.eval_tail(self.head, theta);
        } else {
            fj.eval(theta);
        }
        self.held.clear();
        let s = jac.as_mut_slice();
        for j in 0..self.p {
            let col = &mut s[j * m..(j + 1) * m];
            fj.output_into(1 + j, col);
        }
        self.finish_columns(s);
    }

    /// Weighted nonlinear-parameter columns of the Jacobian at θ, m × (p − k).
    pub fn jacobian_nonlinear(&mut self, theta: &[f64], out: &mut DMatrix<f64>) {
        let m = self.m;
        let Some(sep) = &mut self.sep else {
            return self.jacobian(theta, out); // no linear params: all are nonlinear
        };
        let tape = sep.get(&self.x, m, self.p);
        let held = &self.held;
        if held.len() == theta.len() && self.nonlin.iter().all(|&i| held[i] == theta[i]) {
            tape.eval_tail(self.head, theta);
        } else {
            tape.eval(theta);
        }
        self.held.clear();
        let s = out.as_mut_slice();
        for c in 0..self.nonlin.len() {
            tape.output_into(1 + self.lin.len() + c, &mut s[c * m..(c + 1) * m]);
        }
        self.finish_columns(s);
    }

    /// Weighted target `w (y − c)` and basis `w Φ` at θ (α ignored).
    pub fn separable_target(&mut self, theta: &[f64], target: &mut [f64], phi: &mut DMatrix<f64>) {
        let m = self.m;
        let sep = self
            .sep
            .as_mut()
            .expect("separable() on a model without linear params");
        let sep = sep.get(&self.x, m, self.p);
        sep.eval_head(self.head, theta);
        if self.reuse {
            theta.clone_into(&mut self.held);
        }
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
        self.finish_columns(s);
    }

    pub fn loss(&self, sse: f64) -> f64 {
        sse * self.inv_scale
    }

    /// First data column (for single-variable start estimators).
    pub(crate) fn column0(&self) -> Option<&[f64]> {
        self.x.first().map(Vec::as_slice)
    }
}

/// The tails of a peak are so small that products with them underflow, and each of those costs a
/// hundred cycles. Zero what is also below rounding next to its column, so tiny data stays.
/// Only a few rows of a column are looked at: missing a tail costs nothing but that time.
pub(crate) fn zero_tails(columns: &mut [f64], m: usize) {
    // sqrt(f64::MIN_POSITIVE): the square of anything smaller underflows.
    const TINY: f64 = 1.4916681462400413e-154;
    for column in columns.chunks_mut(m) {
        let mut sample = column.iter().step_by((m / ZERO_TAILS_SAMPLES).max(1));
        if !sample.any(|v| v.abs() < TINY && *v != 0.0) {
            continue;
        }
        // From a value of TINY / EPSILON on, the cut is TINY whatever else the column holds.
        let mut largest = 0.0;
        for block in column.chunks(64) {
            largest = larger(largest, largest_of(block));
            if largest >= TINY / f64::EPSILON {
                break;
            }
        }
        let cut = TINY.min(f64::EPSILON * largest);
        for v in column {
            *v = if v.abs() < cut { 0.0 } else { *v };
        }
    }
}

/// A comparison, not `f64::max`: one instruction, and a NaN is skipped all the same.
fn larger(big: f64, v: f64) -> f64 {
    if v > big {
        v
    } else {
        big
    }
}

/// The largest magnitude, four at a time and without branches, so that it uses vector
/// instructions.
fn largest_of(values: &[f64]) -> f64 {
    let mut largest = [0.0_f64; 4];
    let (fours, rest) = values.as_chunks::<4>();
    for four in fours {
        for (big, v) in largest.iter_mut().zip(four) {
            *big = larger(*big, v.abs());
        }
    }
    let rest = rest.iter().fold(0.0, |big, v| larger(big, v.abs()));
    largest.into_iter().fold(rest, larger)
}

/// Evaluate output 0 of `prog` with every register in float32, returned promoted to float64. Data,
/// parameters and constants are cast to float32 on entry and each op's
/// result is rounded to float32 before the next op, with scalars broadcast
/// exactly as in [`Bound::eval`]; casts of out-of-range values give
/// infinity, which then propagates per IEEE arithmetic. Ops are evaluated
/// in float64 on the float32 operands and rounded back: for `+ - * /` and
/// sqrt that is bit-identical to float32 arithmetic (the float64 product /
/// sum / quotient of float32 operands needs no second rounding), and for
/// transcendentals it is within 1 ulp of a native float32 libm. This is a
/// plain per-register interpreter (no slot reuse); rescoring is opt-in and
/// per candidate, never on the solver's hot path.
fn eval_f32(prog: &Program, vars: &[Vec<f64>], theta: &[f64], m: usize) -> Vec<f64> {
    let at = |v: &[f32], i: usize| v[if v.len() == 1 { 0 } else { i }];
    let mut rs: Vec<Vec<f32>> = Vec::with_capacity(prog.ops.len());
    for op in &prog.ops {
        let values = match *op {
            Op::Const(c) => vec![c as f32],
            Op::Var(j) => vars[j as usize].iter().map(|&v| v as f32).collect(),
            Op::Param(j) => vec![theta[j as usize] as f32],
            Op::Un(u, a) => rs[a as usize]
                .iter()
                .map(|&x| un_f(u, x as f64) as f32)
                .collect(),
            Op::PowI(a, n) => rs[a as usize]
                .iter()
                .map(|&x| (x as f64).powi(n) as f32)
                .collect(),
            Op::Bin(b, a, c) => {
                let (x, y) = (&rs[a as usize], &rs[c as usize]);
                let w = x.len().max(y.len());
                (0..w)
                    .map(|i| bin_f(b, at(x, i) as f64, at(y, i) as f64) as f32)
                    .collect()
            }
            Op::Select(c, a, b) => {
                let (cond, yes, no) = (&rs[c as usize], &rs[a as usize], &rs[b as usize]);
                let w = cond.len().max(yes.len()).max(no.len());
                (0..w)
                    .map(|i| match at(cond, i) {
                        v if v.is_nan() => v,
                        v if v != 0.0 => at(yes, i),
                        _ => at(no, i),
                    })
                    .collect()
            }
        };
        rs.push(values);
    }
    match rs[prog.outputs[0][0] as usize].as_slice() {
        [x] => vec![f64::from(*x); m],
        v => v.iter().map(|&x| f64::from(x)).collect(),
    }
}

impl Compiled {
    /// Both losses of every candidate on one dataset, in candidate order:
    /// `(float64 loss, float32 loss)` as in `Problem::loss_f32`. Rank by
    /// the float32 loss (non-finite last) to select for float32 deployment
    /// while retaining the float64 loss for comparison. `data.p0` is unused.
    pub fn rescore(&self, data: Data, candidates: &[Vec<f64>]) -> Result<Vec<(f64, f64)>, String> {
        let p = self.params.len();
        if let Some(c) = candidates.iter().find(|c| c.len() != p) {
            return Err(format!("candidate length {} != {} parameters", c.len(), p));
        }
        let mut prob = Problem::new(self, data.x, data.y, data.w)?;
        let mut buf = vec![0.0; prob.m];
        let mut scores = Vec::with_capacity(candidates.len());
        for theta in candidates {
            let sse = prob.residual(theta, &mut buf);
            scores.push((prob.loss(sse), prob.loss_f32(theta)));
        }
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;

    /// Derivatives taken from the values the split tape already holds equal a fresh full pass
    /// of the unsplit tape, bit for bit, whatever was evaluated in between.
    #[test]
    fn a_big_tape_is_checked_but_not_bound_until_used() {
        // 5,000 ops on 500,000 points could pass the buffer limit if each held a column.
        let terms: Vec<String> = (0..1000).map(|i| format!("exp(-a*(x - {i}))")).collect();
        let c = crate::expr::compile(&terms.join(" + "), &["x".into()], None).unwrap();
        let problem = |m: usize| Problem::new(&c, vec![vec![1.0; m]], vec![1.0; m], None);
        let prob = problem(500_000).unwrap();
        assert!(prob.f.1.is_none() && prob.fj.1.is_none());
        // Layouts over the limit are still refused at once.
        assert!(problem(4_000_000).err().unwrap().contains("31-bit"));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn split_tape_derivatives_match_the_whole_tape() {
        let x: Vec<f64> = vec![0.0, 0.25, 0.5, 1.0, 2.0, 4.0, f64::INFINITY, f64::NAN];
        let m = x.len();
        for expr in [
            "tanh(a*x + b)",
            "log(a*x + b) + atan(c*x + d) / (e*x + f)",
            "h*log(a*x + b) + g*atan(c*x + d) / (e*x + f)",
            "sqrt(a*x) + exp(b*x)*c",
            "step(x - a) + sign(x - b) + wrap(c*x)",
            "a*exp(-b*x) + c",
            "a*tanh(b*x + d*step(t)) + c",
            "a*exp(-b*x)*sign(x - t) + c",
            "a*step(x - t)*exp(-b*x) + c",
            "a*exp(-e*x) + b*sin(f*x) + c*x^g + d",
            "a*x + b",
        ] {
            let c = compile(expr, &["x".into()], None).unwrap();
            let p = c.params.len();
            let problem = || Problem::new(&c, vec![x.clone()], vec![0.5; m], None).unwrap();
            let lower: Vec<f64> = (0..p).map(|i| 0.3 + 0.2 * i as f64).collect();
            let upper: Vec<f64> = (0..p).map(|i| 1.9 - 0.1 * i as f64).collect();
            let whole = |theta: &[f64]| {
                let mut tape = Bound::new(c.fj.clone(), std::slice::from_ref(&x), m, p).unwrap();
                tape.eval(theta);
                let mut jac = DMatrix::zeros(m, p);
                for (j, column) in jac.as_mut_slice().chunks_mut(m).enumerate() {
                    tape.output_into(1 + j, column);
                }
                jac
            };
            let bits = |j: &DMatrix<f64>| j.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let mut used = problem();
            let mut r = vec![0.0; m];
            // Right after the values, again, after another trial, and after outside use.
            for step in 0..4 {
                used.residual(&lower, &mut r);
                if step == 2 {
                    used.residual(&upper, &mut r);
                }
                if step == 3 {
                    used.derivative_tape().eval(&upper);
                }
                for _ in 0..1 + usize::from(step == 1) {
                    let mut jac = DMatrix::zeros(m, p);
                    used.jacobian(&lower, &mut jac);
                    assert_eq!(bits(&jac), bits(&whole(&lower)), "{expr} step {step}");
                }
            }
            if used.sep.is_none() {
                continue;
            }
            let (mut target, mut phi) = (vec![0.0; m], DMatrix::zeros(m, used.lin.len()));
            let mut jac = DMatrix::zeros(m, used.nonlin.len());
            // Variable projection gives the values its linear parameters as 0; the second
            // and third Jacobians follow no values at their own θ.
            let mut trial = upper.clone();
            used.lin.iter().for_each(|&i| trial[i] = 0.0);
            used.separable_target(&trial, &mut target, &mut phi);
            for theta in [&upper, &upper, &lower] {
                if theta == &lower {
                    used.separable_target(&trial, &mut target, &mut phi);
                }
                used.jacobian_nonlinear(theta, &mut jac);
                let want = whole(theta).select_columns(&used.nonlin);
                assert_eq!(bits(&jac), bits(&want), "{expr} separable");
            }
        }
    }

    #[test]
    fn zeroes_only_what_underflows_and_is_below_rounding() {
        // A column of ordinary size, then one of tiny data, where the same values count.
        let mut columns = [1.0, 1e-200, -1e-200, 1e-100, 1e-170, 1e-180, 0.0, -1e-185];
        zero_tails(&mut columns, 4);
        assert_eq!(
            columns,
            [1.0, 0.0, 0.0, 1e-100, 1e-170, 1e-180, 0.0, -1e-185]
        );
    }

    #[test]
    fn a_large_value_late_in_a_long_column_still_sets_the_cut() {
        // 1e-170 is below rounding next to 1, but not next to 1e-160 alone.
        for (last, want) in [(1.0, 0.0), (1e-160, 1e-170)] {
            let mut column = [1e-170; 201];
            column[200] = last;
            zero_tails(&mut column, 201);
            assert_eq!((column[0], column[200]), (want, last));
        }
    }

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
    fn float32_rescoring_reverses_a_cancellation_ranking() {
        // y = 1 + x. Candidate 0 reaches it by cancelling 1e8-scale terms
        // that differ by 1: exact in float64, lost when a and b are cast to
        // float32 (spacing 8 there). Candidate 1 is well conditioned but
        // slightly off in float64, and stays slightly off in float32.
        let model = compile("a - b + c*x", &["x".into()], None).unwrap();
        let (x, y) = (vec![0.0, 1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0, 4.0]);
        let cands = vec![
            vec![100_000_001.0, 100_000_000.0, 1.0],
            vec![1.0, 0.0, 1.001],
            vec![1e39, 1e39, 1.0],
        ];
        let data = |x: Vec<f64>, y: Vec<f64>| Data {
            x: vec![x],
            y,
            ..Default::default()
        };
        let s = model.rescore(data(x.clone(), y.clone()), &cands).unwrap();
        // Independent float32 reference, op by op, scored in float64.
        let reference = |t: &[f64]| {
            let (a, b, c) = (t[0] as f32, t[1] as f32, t[2] as f32);
            let sse: f64 = x
                .iter()
                .zip(&y)
                .map(|(&xi, &yi)| {
                    let r = f64::from(a - b + c * xi as f32) - yi;
                    r * r
                })
                .sum();
            sse / x.len() as f64
        };
        assert_eq!(s[0].0, 0.0);
        assert_eq!(s[0].1, reference(&cands[0]));
        assert_eq!(s[0].1, 1.0); // cast of the final float64 prediction would give 0
        assert!(s[1].0 > 0.0 && (s[1].1 - reference(&cands[1])).abs() < 1e-12);
        assert!(
            s[0].0 < s[1].0 && s[1].1 < s[0].1,
            "rankings reverse: {s:?}"
        );
        assert!(s[2].1.is_nan(), "float32 overflow (inf - inf): {s:?}");
        // Well-conditioned control: both rankings agree, at the reference values.
        let control = [vec![2.0, 1.0, 1.0], vec![1.0, 0.0, 1.001]];
        let s = model.rescore(data(x.clone(), y.clone()), &control).unwrap();
        assert_eq!(s[0], (0.0, 0.0));
        assert!(s[0].0 < s[1].0 && s[0].1 < s[1].1, "{s:?}");
        assert!((s[1].1 - reference(&control[1])).abs() < 1e-12);
        assert!(model
            .rescore(data(vec![0.0], vec![0.0]), &[vec![1.0, 2.0]])
            .is_err());
        let sel = compile("where(x > a, b, c)", &["x".into()], None).unwrap();
        let s = sel
            .rescore(
                data(vec![0.0, 1.0, 2.0], vec![20.0, 10.0, 10.0]),
                &[vec![0.5, 10.0, 20.0]],
            )
            .unwrap();
        assert_eq!(s, vec![(0.0, 0.0)]);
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
