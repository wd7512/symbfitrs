//! A tanh-model start built by inverting the link exactly once.
//!
//! When the whole model is `s * tanh(z)` with `s = ±1` and `z` affine in the
//! parameters, `z` is a linear problem in disguise: with `f0` the model at
//! zero and `J` its Jacobian there, the design `A` below satisfies
//! `z(θ) = z(0) + A θ` for every `θ`, so one linear least-squares solve in
//! `atanh` space gives a near-exact start. The candidate is used only after
//! a pseudo-random probe confirms affinity and the driver confirms the
//! loss guard; otherwise the caller's start stands untouched.

use std::time::Instant;

use nalgebra::{DMatrix, DVector};

use crate::linalg::linear_fit;
use crate::problem::Problem;
use crate::tape::{Bin, Op, Program, Un};

/// Smallest parameter count worth a probe: below it the extra evaluations
/// cost more than the iterations they save.
pub(crate) const MIN_P: usize = 16;
/// Probe count at/above this many parameters; one probe below it.
const MANY_P: usize = 64;
/// Accept the candidate only at ≤ this fraction of the start's loss.
pub(crate) const ACCEPT_RATIO: f64 = 1e-6;
/// Relative affinity residual a probe must stay under.
const AFFINITY_TOL: f64 = 1e-10;
/// `atanh` arguments are clamped to ±this, keeping saturated rows finite.
const ATANH_CLIP: f64 = 0.999;
/// Fixed seed for the probe stream.
const SEED: u64 = 0xA076_1D64_78BD_642F;
/// CGLS stopping tolerance: relative normal-equations residual.
const CGLS_TOL: f64 = 1e-12;
/// CGLS iteration cap (also bounded by `4p`).
const CGLS_CAP: usize = 200;

/// Row context shared by the design and probe steps.
struct Shape<'a> {
    sign: f64,
    w: Option<&'a [f64]>,
    dead: &'a [bool],
    deadline: Option<Instant>,
}

/// True when a deadline is set and has passed (`None` = unbounded budget).
fn expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}

impl Shape<'_> {
    fn wt(&self, i: usize) -> f64 {
        self.w.map_or(1.0, |w| w[i])
    }

    fn inv(&self, v: f64) -> f64 {
        (self.sign * v).clamp(-ATANH_CLIP, ATANH_CLIP).atanh()
    }
}

/// Per-register dependence on the parameters: 0 static (parameter-free),
/// 1 affine in the parameters, 2 anything else.
fn dependence(prog: &Program) -> Vec<u8> {
    let mut st = vec![0u8; prog.ops.len()];
    for (i, op) in prog.ops.iter().enumerate() {
        let cl = |r: u32| if (r as usize) < i { st[r as usize] } else { 2 };
        st[i] = match *op {
            Op::Const(_) | Op::Var(_) => 0,
            Op::Param(_) => 1,
            Op::Un(Un::Neg, a) => cl(a),
            Op::Un(_, a) => u8::from(cl(a) != 0) * 2,
            Op::PowI(a, n) => match (cl(a), n) {
                (0, _) | (_, 0) => 0,
                (s, 1) => s,
                _ => 2,
            },
            Op::Select(..) => 2,
            Op::Bin(b, a, c) => {
                let (sa, sb) = (cl(a), cl(c));
                let ex = match prog.ops.get(c as usize) {
                    Some(Op::Const(e)) => Some(*e),
                    _ => None,
                };
                match b {
                    Bin::Add | Bin::Sub => u8::max(sa, sb),
                    Bin::Mul | Bin::MulZ => (sa + sb).min(2),
                    Bin::Div => match (sa, sb) {
                        (s, 0) => s,
                        _ => 2,
                    },
                    Bin::Pow => match (sa, sb, ex) {
                        (_, _, Some(0.0)) | (0, 0, _) => 0,
                        (s, 0, Some(1.0)) => s,
                        _ => 2,
                    },
                    _ if sa == 0 && sb == 0 => 0,
                    _ => 2,
                }
            }
        };
    }
    st
}

/// `Some(s)` when the single output register is `s * tanh(z)`, `s = ±1`,
/// with `z` affine in the parameters; `None` for every other shape.
pub(crate) fn root_sign(prog: &Program) -> Option<f64> {
    if prog.outputs.len() != 1 || prog.outputs[0].len() != 1 {
        return None;
    }
    let out = prog.outputs[0][0];
    let (sign, arg) = match prog.ops.get(out as usize)? {
        Op::Un(Un::Tanh, a) => (1.0, *a),
        Op::Un(Un::Neg, inner) => match prog.ops.get(*inner as usize)? {
            Op::Un(Un::Tanh, a) => (-1.0, *a),
            _ => return None,
        },
        _ => return None,
    };
    (dependence(prog).get(arg as usize) == Some(&1)).then_some(sign)
}

/// Raw model values at `theta`, recovered from the weighted residuals.
fn values(prob: &mut Problem, theta: &[f64], shape: &Shape) -> Vec<f64> {
    let mut out = vec![0.0; prob.m];
    prob.residual(theta, &mut out);
    for i in 0..prob.m {
        if !shape.dead[i] {
            out[i] = (out[i] + prob.y_eff[i]) / shape.wt(i);
        }
    }
    out
}

/// Deterministic probe coordinates in `[-1, 1)`.
fn probe_point(seed: u64, p: usize) -> Vec<f64> {
    let mut s = seed;
    (0..p)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            2.0 * ((s >> 11) as f64 / (1u64 << 53) as f64) - 1.0
        })
        .collect()
}

/// Link-space design `A` and offset `z(0)`: rows are the zero-start
/// Jacobian divided by the link slope `s * (1 - f0²)` there.
fn design(prob: &mut Problem, shape: &Shape) -> Option<(DMatrix<f64>, Vec<f64>)> {
    let (m, p) = (prob.m, prob.p);
    let zero = vec![0.0; p];
    let f0 = values(prob, &zero, shape);
    let z0: Vec<f64> = (0..m)
        .map(|i| if shape.dead[i] { 0.0 } else { shape.inv(f0[i]) })
        .collect();
    // The Jacobian buffer becomes the design in place (one m*p allocation):
    // dead rows are overwritten with zeros, exactly as a fresh matrix held.
    let mut a = crate::room::zeros(m, p);
    prob.jacobian(&zero, &mut a);
    let mut energy = 0.0f64;
    for i in 0..m {
        if i % 64 == 0 && expired(shape.deadline) {
            return None;
        }
        if shape.dead[i] {
            a.row_mut(i).fill(0.0);
            continue;
        }
        let slope = shape.sign * (1.0 - f0[i] * f0[i]);
        for j in 0..p {
            let v = a[(i, j)] / shape.wt(i) / slope;
            if !v.is_finite() {
                return None;
            }
            a[(i, j)] = v;
            energy += v * v;
        }
    }
    (energy.is_finite() && energy > 0.0).then_some((a, z0))
}

/// True when every probe's inverted values match `z(0) + A θ` tightly.
fn probes_ok(prob: &mut Problem, shape: &Shape, a: &DMatrix<f64>, z0: &[f64]) -> bool {
    let probes = if prob.p >= MANY_P { 3 } else { 1 };
    for k in 0..probes {
        if expired(shape.deadline) {
            return false;
        }
        let theta = probe_point(SEED + k as u64, prob.p);
        let fp = values(prob, &theta, shape);
        let (mut diff, mut norm) = (0.0f64, 0.0f64);
        for i in 0..prob.m {
            if shape.dead[i] {
                continue;
            }
            let pred: f64 = (0..prob.p).map(|j| a[(i, j)] * theta[j]).sum::<f64>() + z0[i];
            let zp = shape.inv(fp[i]);
            diff += (zp - pred) * (zp - pred);
            norm += zp * zp;
        }
        if !diff.is_finite() || diff.sqrt() / (1.0 + norm.sqrt()) >= AFFINITY_TOL {
            return false;
        }
    }
    true
}

fn apply(a: &DMatrix<f64>, x: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    let s = a.as_slice();
    for (j, &xj) in x.iter().enumerate() {
        if xj != 0.0 {
            for (o, &v) in out.iter_mut().zip(&s[j * a.nrows()..(j + 1) * a.nrows()]) {
                *o += v * xj;
            }
        }
    }
}

fn apply_t(a: &DMatrix<f64>, r: &[f64], out: &mut [f64]) {
    let (s, m) = (a.as_slice(), a.nrows());
    for (j, o) in out.iter_mut().enumerate() {
        *o = s[j * m..(j + 1) * m]
            .iter()
            .zip(r)
            .map(|(&v, &rv)| v * rv)
            .sum();
    }
}

/// CGLS for `min ‖a x - b‖`: conjugate gradient on the normal equations,
/// matrix-free through `a`, residual recomputed each iteration.
/// `None` on non-convergence, non-finite values or deadline expiry; the
/// caller falls back only when the deadline has not expired.
fn cgls(a: &DMatrix<f64>, b: &[f64], deadline: Option<Instant>) -> Option<Vec<f64>> {
    let (m, p) = (a.nrows(), a.ncols());
    if p == 0 || b.len() != m {
        return None;
    }
    let mut x = vec![0.0; p];
    let mut r = b.to_vec();
    let mut s = vec![0.0; p];
    apply_t(a, &r, &mut s);
    let mut gamma: f64 = s.iter().map(|v| v * v).sum();
    if !gamma.is_finite() {
        return None;
    }
    let s0 = gamma.sqrt();
    let mut dir = s.clone();
    let mut q = vec![0.0; m];
    let mut sn = vec![0.0; p];
    for _ in 0..(4 * p).min(CGLS_CAP) {
        if expired(deadline) {
            return None;
        }
        apply(a, &dir, &mut q);
        let qq: f64 = q.iter().map(|v| v * v).sum();
        let alpha = gamma / qq;
        if !alpha.is_finite() {
            return None;
        }
        x.iter_mut().zip(&dir).for_each(|(x, d)| *x += alpha * d);
        r.iter_mut().zip(&q).for_each(|(r, q)| *r -= alpha * q);
        apply_t(a, &r, &mut sn);
        let gn: f64 = sn.iter().map(|v| v * v).sum();
        let beta = gn / gamma;
        if !gn.is_finite() || !beta.is_finite() {
            return None;
        }
        if gn.sqrt() <= CGLS_TOL * s0 {
            return x.iter().all(|v| v.is_finite()).then_some(x);
        }
        dir.iter_mut()
            .zip(&sn)
            .for_each(|(d, s)| *d = *s + beta * *d);
        std::mem::swap(&mut s, &mut sn);
        gamma = gn;
    }
    None
}

/// Candidate start for a `s * tanh(affine)` model, or `None` when any
/// guard fails (the caller then keeps its own start).
pub(crate) fn start(
    prob: &mut Problem,
    y: &[f64],
    w: Option<&[f64]>,
    sign: f64,
    deadline: Option<Instant>,
) -> Option<Vec<f64>> {
    let (m, p) = (prob.m, prob.p);
    if p < MIN_P || prob.nonlin.is_empty() || y.len() != m || expired(deadline) {
        return None;
    }
    if w.is_some_and(|w| w.len() != m || w.iter().any(|v| !v.is_finite())) {
        return None;
    }
    let dead: Vec<bool> =
        w.map_or_else(|| vec![false; m], |w| w.iter().map(|&v| v == 0.0).collect());
    let shape = Shape {
        sign,
        w,
        dead: &dead,
        deadline,
    };
    let (mut a, z0) = design(prob, &shape)?;
    if !probes_ok(prob, &shape, &a, &z0) {
        return None;
    }
    // Weighted least squares for z(y) - z(0) = A θ; dead rows scale to 0=0.
    let b: Vec<f64> = (0..m)
        .map(|i| shape.wt(i) * ((if dead[i] { 0.0 } else { shape.inv(y[i]) }) - z0[i]))
        .collect();
    (0..m).for_each(|i| a.row_mut(i).scale_mut(shape.wt(i)));
    let rhs = DVector::from_vec(b);
    let mut resid = DVector::zeros(m);
    let mut theta = cgls(&a, rhs.as_slice(), deadline);
    // Cooperative deadline: CGLS checks the clock every iteration, but the
    // `linear_fit` fallback is one dense solve on the already-built m x p
    // design (no residual evaluations, no iteration over the data) and runs
    // to completion once started. It is therefore only entered when the
    // deadline has not expired; past it, staging gives up and the caller
    // keeps its own start. On a large problem this bounds a single fallback
    // to one factorisation of `a`, never to an unbounded loop.
    if theta.is_none() && !expired(deadline) {
        theta = linear_fit(&a, &rhs, &mut resid).map(|v| v.iter().copied().collect());
    }
    let theta = theta?;
    theta.iter().all(|v| v.is_finite()).then_some(theta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;
    use crate::problem::Problem;

    fn coupled(p: usize, truth: &[f64]) -> (crate::expr::Compiled, Vec<f64>, Vec<f64>) {
        let m = 4 * p;
        let x: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
        let pi = std::f64::consts::PI;
        let scale = (p as f64).sqrt();
        let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
        let terms: Vec<String> = (0..p)
            .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
            .collect();
        let expr = format!("tanh(({}) / {scale:.17e})", terms.join(" + "));
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                ((0..p)
                    .map(|k| truth[k] * (pi * k as f64 * xi).cos())
                    .sum::<f64>()
                    / scale)
                    .tanh()
            })
            .collect();
        (compile(&expr, &["x".into()], Some(&names)).unwrap(), x, y)
    }

    fn err(got: &[f64], want: &[f64]) -> f64 {
        got.iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn candidate_recovers_coupled_tanh() {
        let truth: Vec<f64> = (0..24).map(|k| ((k % 5) as f64 - 2.0) * 0.35).collect();
        let (model, x, y) = coupled(24, &truth);
        let sign = root_sign(&model.f).expect("tanh root");
        let mut prob = Problem::new(&model, vec![x], y.clone(), None).unwrap();
        let cand = start(&mut prob, &y, None, sign, None).expect("affine tanh passes");
        assert!(err(&cand, &truth) < 1e-6, "{cand:?}");
    }

    #[test]
    fn candidate_recovers_weighted_tanh_with_a_dead_row() {
        let truth: Vec<f64> = (0..20).map(|k| ((k % 3) as f64 - 1.0) * 0.6).collect();
        let (model, x, y) = coupled(20, &truth);
        let sign = root_sign(&model.f).unwrap();
        let w: Vec<f64> = (0..y.len())
            .map(|i| {
                if i == 3 {
                    0.0
                } else {
                    0.4 + (i % 4) as f64 * 0.2
                }
            })
            .collect();
        let mut prob = Problem::new(&model, vec![x], y.clone(), Some(w.clone())).unwrap();
        let cand = start(&mut prob, &y, Some(&w), sign, None).expect("weighted tanh passes");
        assert!(err(&cand, &truth) < 1e-6, "{cand:?}");
    }

    #[test]
    fn gate_rejects_other_shapes() {
        for expr in [
            "t0*sin(t1*x) + t2*sin(t3*x)",
            "tanh(a*sin(b*x))",
            "a*tanh(b*x)",
            "exp(a*x)",
            "a*x + b",
        ] {
            let names: Vec<String> = expr
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|s| !s.is_empty() && s.chars().next().is_some_and(|c| c.is_alphabetic()))
                .filter(|s| !["x", "tanh", "sin", "exp", "cos"].contains(s))
                .map(str::to_string)
                .collect();
            let model = compile(expr, &["x".into()], Some(&names)).unwrap();
            assert_eq!(root_sign(&model.f), None, "{expr}");
        }
        let model = compile("-tanh(a*x + b)", &["x".into()], None).unwrap();
        assert_eq!(root_sign(&model.f), Some(-1.0));
    }

    #[test]
    fn small_model_is_not_probed() {
        let truth = [0.3, -0.8, 0.5];
        let (model, x, y) = coupled(3, &truth);
        let sign = root_sign(&model.f).unwrap();
        let mut prob = Problem::new(&model, vec![x], y.clone(), None).unwrap();
        assert!(start(&mut prob, &y, None, sign, None).is_none());
    }

    #[test]
    fn expired_deadline_returns_none_quickly() {
        let truth: Vec<f64> = (0..24).map(|k| ((k % 5) as f64 - 2.0) * 0.35).collect();
        let (model, x, y) = coupled(24, &truth);
        let sign = root_sign(&model.f).unwrap();
        let mut prob = Problem::new(&model, vec![x], y.clone(), None).unwrap();
        let past = Instant::now()
            .checked_sub(std::time::Duration::from_secs(1))
            .unwrap_or_else(Instant::now);
        let t0 = Instant::now();
        // Without the entry check this valid model would return Some.
        assert!(start(&mut prob, &y, None, sign, Some(past)).is_none());
        assert!(t0.elapsed() < std::time::Duration::from_secs(1));
    }

    #[test]
    fn large_problem_short_deadline_returns_none_quickly() {
        // p=96, m=384: a design far larger than the unit-scale cases. A short
        // deadline must abort staging (None) instead of running the whole
        // design/CGLS/fallback pipeline; the caller then keeps its own start.
        let truth: Vec<f64> = (0..96).map(|k| ((k % 7) as f64 - 3.0) * 0.1).collect();
        let (model, x, y) = coupled(96, &truth);
        let sign = root_sign(&model.f).unwrap();
        let mut prob = Problem::new(&model, vec![x], y.clone(), None).unwrap();
        let deadline = Instant::now() + std::time::Duration::from_micros(50);
        let t0 = Instant::now();
        assert!(start(&mut prob, &y, None, sign, Some(deadline)).is_none());
        assert!(t0.elapsed() < std::time::Duration::from_secs(2));
    }

    #[test]
    fn design_zeroes_dead_rows_in_place() {
        let truth: Vec<f64> = (0..20).map(|k| ((k % 3) as f64 - 1.0) * 0.6).collect();
        let (model, x, y) = coupled(20, &truth);
        let sign = root_sign(&model.f).unwrap();
        let w: Vec<f64> = (0..y.len())
            .map(|i| if i == 3 { 0.0 } else { 0.5 })
            .collect();
        let dead: Vec<bool> = w.iter().map(|&v| v == 0.0).collect();
        let mut prob = Problem::new(&model, vec![x], y.clone(), Some(w.clone())).unwrap();
        let shape = Shape {
            sign,
            w: Some(&w),
            dead: &dead,
            deadline: None,
        };
        let (a, _) = design(&mut prob, &shape).expect("design");
        assert!(a.row(3).iter().all(|&v| v == 0.0), "dead row stays zero");
        assert!(a.row(0).iter().any(|&v| v != 0.0), "live rows transformed");
    }
}
