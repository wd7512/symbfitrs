//! Structural starting values for four single-variable shapes (exact v4 spellings only).
//!
//! Detection walks the model tape and recognises, up to operand order: a
//! lorentzian or pseudo-voigt (or lone gaussian) peak plus a bare baseline,
//! `a*sin(b*x + c*x^2 + d)`, and `a*(1 + b*cos(c*x))*sin(d*x)`. Estimators
//! seed the nonlinear parameters from the data (peak half-height crossings,
//! phase extrema, carrier zero crossings) and polish by pattern search with
//! the linear parameters solved by least squares at every trial.
//!
//! Measured gates: work floor `m*p >= 384` (separates the work-300 gauss-exact
//! tax outlier from the work-512..640 rescues); a ~32-point subsample
//! pre-check skips near starts; the full pre-gate needs
//! `loss(p0)/var(y_eff) >= 0.75` (rescues are >= 0.843; the panel chirp/7/far
//! case at 0.639 reverts to base); a fitted peak width over a quarter of the
//! x-range is rejected; staging only when the candidate's loss beats `p0`.

use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::tape::{Bin, Op, Program, Un};
use std::f64::consts::{FRAC_PI_2, PI};
use std::time::Instant;

/// Minimum `m*p` for staging (see module docs).
pub(crate) const MIN_WORK: usize = 384;

/// A recognised shape. `roles` are parameter indices in kind order —
/// Peak `[centre, width, base, gauss_amp, lorentz_amp]` (an absent term's amp
/// is `usize::MAX`), Chirp `[amp, lin, quad, phase]`, Am
/// `[amp, depth, modu, carrier]` — and `alpha` is Peak's
/// `[gauss_alpha, lorentz_alpha]`.
#[derive(Clone, Debug)]
pub(crate) struct Shape {
    kind: u8,
    roles: [usize; 5],
    alpha: [f64; 2],
}

const PEAK: u8 = 0;
const CHIRP: u8 = 1;
const AM: u8 = 2;

// ---- detection ---------------------------------------------------------------

type Reg = u32;

// One-line register accessors: parameter/constant leaves and node wrappers.
// (`$ops` is passed in so bodies can name the parameter under hygiene.)
macro_rules! getter {
    ($ops:ident, $name:ident, $t:ty, $pat:pat, $body:expr) => {
        fn $name($ops: &[Op], r: Reg) -> Option<$t> {
            match $ops.get(r as usize) {
                Some($pat) => $body,
                _ => None,
            }
        }
    };
}
getter!(ops, param, usize, Op::Param(v), Some(*v as usize));
getter!(ops, konst, f64, Op::Const(v), Some(*v));
getter!(ops, neg_param, usize, Op::Un(Un::Neg, v), param(ops, *v));
getter!(ops, pow2_diff, usize, Op::PowI(v, 2), diff_centre(ops, *v));
getter!(ops, cos_mod, usize, Op::Un(Un::Cos, v), lin_param(ops, *v));
getter!(ops, sin_arg, Reg, Op::Un(Un::Sin, v), Some(*v));

fn is_var0(ops: &[Op], r: Reg) -> bool {
    matches!(ops.get(r as usize), Some(Op::Var(0)))
}

/// Centre parameter of `(-b) + x` (either order).
fn diff_centre(ops: &[Op], r: Reg) -> Option<usize> {
    match ops.get(r as usize) {
        Some(Op::Bin(Bin::Add, a, b)) if is_var0(ops, *b) => neg_param(ops, *a),
        Some(Op::Bin(Bin::Add, a, b)) if is_var0(ops, *a) => neg_param(ops, *b),
        _ => None,
    }
}

/// `(constant, other)` of a `constant * other` register (either order).
fn mul_const(ops: &[Op], r: Reg) -> Option<(f64, Reg)> {
    match ops.get(r as usize) {
        Some(Op::Bin(Bin::Mul, a, b)) if konst(ops, *a).is_some() => Some((konst(ops, *a)?, *b)),
        Some(Op::Bin(Bin::Mul, a, b)) if konst(ops, *b).is_some() => Some((konst(ops, *b)?, *a)),
        _ => None,
    }
}

/// `(centre, width, α)` for `α·(x-centre)²/width²` as exported.
fn quad(ops: &[Op], r: Reg) -> Option<(usize, usize, f64)> {
    if let Some(Op::Bin(Bin::Div, num, den)) = ops.get(r as usize) {
        if let Some(Op::PowI(p, 2)) = ops.get(*den as usize) {
            let w = param(ops, *p)?;
            if let Some(c) = pow2_diff(ops, *num) {
                return Some((c, w, 1.0));
            }
            let (k, core) = mul_const(ops, *num)?;
            return Some((pow2_diff(ops, core)?, w, k));
        }
    }
    None
}

/// `(amp, centre, width, α)` for `amp / (1 + α·(x-centre)²/width²)`, α > 0.
fn lorentz_term(ops: &[Op], r: Reg) -> Option<(usize, usize, usize, f64)> {
    match ops.get(r as usize) {
        Some(Op::Bin(Bin::Div, a, den)) => {
            let q = match ops.get(*den as usize) {
                Some(Op::Bin(Bin::Add, u, v)) if konst(ops, *u) == Some(1.0) => *v,
                Some(Op::Bin(Bin::Add, u, v)) if konst(ops, *v) == Some(1.0) => *u,
                _ => return None,
            };
            let (c, w, alpha) = quad(ops, q)?;
            (alpha > 0.0 && alpha.is_finite()).then_some((param(ops, *a)?, c, w, alpha))
        }
        _ => None,
    }
}

/// `(amp, centre, width, α)` for `amp * exp(α·(x-centre)²/width²)`, α < 0.
fn gauss_term(ops: &[Op], r: Reg) -> Option<(usize, usize, usize, f64)> {
    let mut f = Vec::new();
    flatten(ops, r, Bin::Mul, &mut f);
    if f.len() != 2 {
        return None;
    }
    let amp = f.iter().find_map(|&t| param(ops, t))?;
    let e = *f.iter().find(|&&t| param(ops, t).is_none())?;
    match ops.get(e as usize) {
        Some(Op::Un(Un::Exp, arg)) => quad(ops, *arg)
            .filter(|&(_, _, a)| a < 0.0 && a.is_finite())
            .map(|(c, w, a)| (amp, c, w, a)),
        _ => None,
    }
}

/// Flatten an `Add`/`Mul` tree into its leaf registers.
fn flatten(ops: &[Op], r: Reg, bin: Bin, out: &mut Vec<Reg>) {
    match ops.get(r as usize) {
        Some(Op::Bin(op, a, b)) if *op == bin => {
            flatten(ops, *a, bin, out);
            flatten(ops, *b, bin, out);
        }
        Some(_) => out.push(r),
        None => {}
    }
}

/// Parameter of a `param * x` register (either order).
fn lin_param(ops: &[Op], r: Reg) -> Option<usize> {
    match ops.get(r as usize) {
        Some(Op::Bin(Bin::Mul, a, b)) if is_var0(ops, *a) => param(ops, *b),
        Some(Op::Bin(Bin::Mul, a, b)) if is_var0(ops, *b) => param(ops, *a),
        _ => None,
    }
}

/// Parameter of a `param * x^2` register (either order).
fn quad_param(ops: &[Op], r: Reg) -> Option<usize> {
    let x2 = |reg: Reg| matches!(ops.get(reg as usize), Some(Op::PowI(v, 2)) if is_var0(ops, *v));
    match ops.get(r as usize) {
        Some(Op::Bin(Bin::Mul, a, b)) if x2(*a) => param(ops, *b),
        Some(Op::Bin(Bin::Mul, a, b)) if x2(*b) => param(ops, *a),
        _ => None,
    }
}

/// `(depth, modu)` for `depth * cos(modu * x)` (either factor order).
fn cos_term(ops: &[Op], r: Reg) -> Option<(usize, usize)> {
    let mut f = Vec::new();
    flatten(ops, r, Bin::Mul, &mut f);
    if f.len() != 2 {
        return None;
    }
    let depth = f.iter().find_map(|&t| param(ops, t))?;
    let modu = f.iter().find_map(|&t| cos_mod(ops, t))?;
    Some((depth, modu))
}

fn distinct(roles: &[usize], nparams: usize) -> bool {
    let unique: std::collections::HashSet<usize> = roles.iter().copied().collect();
    unique.len() == roles.len() && roles.len() == nparams
}

fn detect_peak(ops: &[Op], root: Reg, nparams: usize) -> Option<Shape> {
    let mut terms = Vec::new();
    flatten(ops, root, Bin::Add, &mut terms);
    let base = terms.iter().find_map(|&t| param(ops, t));
    let gauss = terms.iter().find_map(|&t| gauss_term(ops, t));
    let lorentz = terms.iter().find_map(|&t| lorentz_term(ops, t));
    let present = base.is_some() as usize + gauss.is_some() as usize + lorentz.is_some() as usize;
    if terms.len() != present {
        return None;
    }
    let (centre, width) = match (&gauss, &lorentz) {
        (Some(g), Some(l)) if g.1 == l.1 && g.2 == l.2 => (g.1, g.2),
        (Some(g), None) => (g.1, g.2),
        (None, Some(l)) => (l.1, l.2),
        _ => return None,
    };
    let base = base?;
    let ga = gauss.map_or(usize::MAX, |g| g.0);
    let la = lorentz.map_or(usize::MAX, |l| l.0);
    let roles5 = [centre, width, base, ga, la];
    let active: Vec<usize> = roles5
        .iter()
        .copied()
        .filter(|&r| r != usize::MAX)
        .collect();
    distinct(&active, nparams).then_some(Shape {
        kind: PEAK,
        roles: roles5,
        alpha: [gauss.map_or(0.0, |g| g.3), lorentz.map_or(0.0, |l| l.3)],
    })
}

fn detect_chirp(ops: &[Op], root: Reg, nparams: usize) -> Option<Shape> {
    let mut factors = Vec::new();
    flatten(ops, root, Bin::Mul, &mut factors);
    if factors.len() != 2 {
        return None;
    }
    let amp = factors.iter().find_map(|&f| param(ops, f))?;
    let arg = factors.iter().find_map(|&f| sin_arg(ops, f))?;
    let mut terms = Vec::new();
    flatten(ops, arg, Bin::Add, &mut terms);
    if terms.len() != 3 {
        return None;
    }
    let lin = terms.iter().find_map(|&t| lin_param(ops, t))?;
    let quadp = terms.iter().find_map(|&t| quad_param(ops, t))?;
    let phase = terms.iter().find_map(|&t| param(ops, t))?;
    let roles5 = [amp, lin, quadp, phase, usize::MAX];
    distinct(&roles5[..4], nparams).then_some(Shape {
        kind: CHIRP,
        roles: roles5,
        alpha: [0.0, 0.0],
    })
}

fn detect_am(ops: &[Op], root: Reg, nparams: usize) -> Option<Shape> {
    let mut factors = Vec::new();
    flatten(ops, root, Bin::Mul, &mut factors);
    if factors.len() != 3 {
        return None;
    }
    let amp = factors.iter().find_map(|&f| param(ops, f))?;
    let carrier = factors
        .iter()
        .find_map(|&f| sin_arg(ops, f).and_then(|a| lin_param(ops, a)))?;
    let envelope = factors
        .iter()
        .copied()
        .find(|&f| param(ops, f).is_none() && sin_arg(ops, f).is_none())?;
    let mut terms = Vec::new();
    flatten(ops, envelope, Bin::Add, &mut terms);
    let ones = terms
        .iter()
        .filter(|&&t| konst(ops, t) == Some(1.0))
        .count();
    if terms.len() != 2 || ones != 1 {
        return None;
    }
    let (depth, modu) = terms.iter().find_map(|&t| cos_term(ops, t))?;
    let roles5 = [amp, depth, modu, carrier, usize::MAX];
    distinct(&roles5[..4], nparams).then_some(Shape {
        kind: AM,
        roles: roles5,
        alpha: [0.0, 0.0],
    })
}

/// Recognise a shape from the model tape `f` (single variable, exact forms).
pub(crate) fn detect(prog: &Program, nvars: usize, nparams: usize) -> Option<Shape> {
    if nvars != 1 {
        return None;
    }
    let root = prog
        .outputs
        .iter()
        .find_map(|r| (r.len() == 1).then(|| r[0]))?;
    if matches!(prog.ops.get(root as usize), Some(Op::Bin(Bin::Add, _, _))) {
        detect_peak(&prog.ops, root, nparams)
    } else if matches!(prog.ops.get(root as usize), Some(Op::Bin(Bin::Mul, _, _))) {
        detect_chirp(&prog.ops, root, nparams).or_else(|| detect_am(&prog.ops, root, nparams))
    } else {
        None
    }
}

// ---- closed-form value and loss ----------------------------------------------

fn value(shape: &Shape, th: &[f64], x: f64) -> f64 {
    let r = &shape.roles;
    match shape.kind {
        PEAK => {
            let u = (x - th[r[0]]) / th[r[1]];
            let mut v = th[r[2]];
            if r[3] != usize::MAX {
                v += th[r[3]] * (shape.alpha[0] * u * u).exp();
            }
            if r[4] != usize::MAX {
                v += th[r[4]] / (1.0 + shape.alpha[1] * u * u);
            }
            v
        }
        CHIRP => th[r[0]] * (th[r[1]] * x + th[r[2]] * x * x + th[r[3]]).sin(),
        AM => th[r[0]] * (1.0 + th[r[1]] * (th[r[2]] * x).cos()) * (th[r[3]] * x).sin(),
        _ => unreachable!(),
    }
}

/// Mean squared residual over `0, stride, 2·stride, …` (unweighted staging).
fn loss_over(shape: &Shape, th: &[f64], prob: &Problem, y: &[f64], stride: usize) -> f64 {
    let x = prob.column0().unwrap_or(&[]);
    let sse: f64 = (0..prob.m)
        .step_by(stride)
        .map(|i| (value(shape, th, x[i]) - y[i]).powi(2))
        .sum();
    sse / prob.m.div_ceil(stride).max(1) as f64
}

fn var_over(vals: &[f64], stride: usize) -> f64 {
    let n = vals.len().div_ceil(stride).max(1) as f64;
    let (sum, sq) = (0..vals.len())
        .step_by(stride)
        .fold((0.0, 0.0), |(s, q), i| (s + vals[i], q + vals[i] * vals[i]));
    (sq / n - (sum / n).powi(2)).max(0.0)
}

// ---- small linear algebra and pattern search -----------------------------------

/// Least-squares coefficients and SSE for `y ≈ Σ cₖ·cols[k]` (normal equations).
fn linfit(cols: &[Vec<f64>], y: &[f64]) -> Option<(Vec<f64>, f64)> {
    let xmat = nalgebra::DMatrix::<f64>::from_fn(y.len(), cols.len(), |row, col| cols[col][row]);
    let gram = xmat.transpose() * &xmat;
    let rhs = xmat.transpose() * nalgebra::DVector::from_vec(y.to_vec());
    let coef = nalgebra::LU::new(gram).solve(&rhs)?;
    if !coef.iter().all(|c| c.is_finite()) {
        return None;
    }
    // SSE of the least-squares fit: ‖y‖² − coef·(Xᵀy).
    let yty: f64 = y.iter().map(|v| v * v).sum();
    let cross: f64 = coef.iter().zip(rhs.iter()).map(|(&c, &r)| c * r).sum();
    let sse = (yty - cross).max(0.0);
    Some((coef.iter().copied().collect(), sse))
}

fn sse_of(cols: &[Vec<f64>], y: &[f64]) -> f64 {
    linfit(cols, y).map_or(f64::INFINITY, |(_, sse)| sse)
}

fn sorted_xy(x: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
    idx.iter().map(|&i| (x[i], y[i])).unzip()
}

/// Sorted copy, requiring a strictly increasing uniform grid.
fn uniform_sorted(x: &[f64], y: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let (xs, ys) = sorted_xy(x, y);
    let dx = if xs.len() >= 2 { xs[1] - xs[0] } else { 0.0 };
    let uniform =
        xs.len() >= 8 && dx > 0.0 && xs.windows(2).all(|w| (w[1] - w[0] - dx).abs() <= 1e-6 * dx);
    uniform.then_some((xs, ys))
}

/// Refined local extrema `(x, y)` on a uniform grid (3-point parabola vertex).
fn extrema(xs: &[f64], ys: &[f64]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let dx = xs[1] - xs[0];
    for i in 1..ys.len() - 1 {
        if (ys[i] - ys[i - 1]) * (ys[i + 1] - ys[i]) < 0.0 {
            let t = 0.5 * (ys[i - 1] - ys[i + 1]) / (ys[i - 1] - 2.0 * ys[i] + ys[i + 1]);
            out.push((xs[i] + t * dx, ys[i] - 0.25 * (ys[i - 1] - ys[i + 1]) * t));
        }
    }
    out
}

// ---- peak estimator ------------------------------------------------------------

/// Half-height crossing on one side of `idx`; `dir` is -1 (left) or +1 (right).
fn crossing(xs: &[f64], ys: &[f64], idx: usize, level: f64, dir: i32) -> Option<f64> {
    let sign = (ys[idx] - level).signum();
    let mut j = idx as i32 + dir;
    while (0..ys.len() as i32).contains(&j) {
        let ju = j as usize;
        if (ys[ju] - level).signum() != sign {
            let p = (j - dir) as usize;
            if ys[ju] == ys[p] {
                return Some(xs[ju]);
            }
            return Some(xs[p] + (level - ys[p]) * (xs[ju] - xs[p]) / (ys[ju] - ys[p]));
        }
        j += dir;
    }
    None
}

fn peak_seed(xs: &[f64], src: &[f64], factor: f64) -> Option<(f64, f64)> {
    if src.len() < 8 {
        return None;
    }
    let k = (src.len() / 16).max(3).min(src.len() / 2);
    let mut ends: Vec<f64> = src[..k].to_vec();
    ends.extend_from_slice(&src[src.len() - k..]);
    ends.sort_by(f64::total_cmp);
    let b0 = ends[ends.len() / 2];
    let idx = (0..src.len())
        .max_by(|&i, &j| (src[i] - b0).abs().total_cmp(&(src[j] - b0).abs()))
        .unwrap_or(0);
    let level = b0 + 0.5 * (src[idx] - b0);
    let half = match (
        crossing(xs, src, idx, level, -1),
        crossing(xs, src, idx, level, 1),
    ) {
        (Some(l), Some(r)) => (r - l) / 2.0,
        (Some(l), None) => (xs[idx] - l).abs(),
        (None, Some(r)) => (r - xs[idx]).abs(),
        (None, None) => return None,
    };
    let width = half / factor;
    (width > 0.0 && width.is_finite()).then_some((xs[idx], width))
}

/// Basis columns for `(is_gauss, α)` terms plus a constant column.
fn peak_basis(terms: &[(bool, f64)], xs: &[f64], centre: f64, width: f64) -> Vec<Vec<f64>> {
    let u2: Vec<f64> = xs.iter().map(|&x| ((x - centre) / width).powi(2)).collect();
    let mut cols: Vec<Vec<f64>> = terms
        .iter()
        .map(|&(g, a)| {
            u2.iter()
                .map(|&u| {
                    if g {
                        (a * u).exp()
                    } else {
                        1.0 / (1.0 + a * u)
                    }
                })
                .collect()
        })
        .collect();
    cols.push(vec![1.0; xs.len()]);
    cols
}

fn peak_start(shape: &Shape, x: &[f64], y: &[f64], p0: &[f64]) -> Option<Vec<f64>> {
    if shape.kind != PEAK {
        return None;
    }
    let r = shape.roles;
    let gauss = (r[3] != usize::MAX).then_some((r[3], shape.alpha[0]));
    let lorentz = (r[4] != usize::MAX).then_some((r[4], shape.alpha[1]));
    let (xs, ys) = sorted_xy(x, y);
    let factor = match lorentz {
        Some((_, alpha)) => (1.0 / alpha).sqrt(),
        None => (std::f64::consts::LN_2 / gauss?.1.abs()).sqrt(),
    };
    let terms: Vec<(bool, f64)> = [gauss.map(|g| (true, g.1)), lorentz.map(|l| (false, l.1))]
        .into_iter()
        .flatten()
        .collect();
    let (centre, width) = peak_seed(&xs, &ys, factor)?;
    if width > 0.25 * (xs[xs.len() - 1] - xs[0]) {
        return None;
    }
    let (coef, _) = linfit(&peak_basis(&terms, &xs, centre, width), &ys)?;
    let mut out = p0.to_vec();
    out[r[0]] = centre;
    out[r[1]] = width;
    let amps: Vec<usize> = [gauss, lorentz].iter().flatten().map(|t| t.0).collect();
    amps.iter().zip(&coef).for_each(|(&a, &c)| out[a] = c);
    out[r[2]] = coef[terms.len()];
    Some(out)
}

// ---- chirp estimator -----------------------------------------------------------

fn chirp_start(shape: &Shape, x: &[f64], y: &[f64], p0: &[f64]) -> Option<Vec<f64>> {
    if shape.kind != CHIRP {
        return None;
    }
    let r = shape.roles;
    let (xs, ys) = uniform_sorted(x, y)?;
    let ext = extrema(&xs, &ys);
    if ext.len() < 5 {
        return None;
    }
    let ex: Vec<f64> = ext.iter().map(|p| p.0).collect();
    let target: Vec<f64> = (0..ex.len()).map(|k| FRAC_PI_2 + k as f64 * PI).collect();
    let mut cols_fit: Vec<Vec<f64>> = vec![Vec::new(), ex.clone(), vec![1.0; ex.len()]];
    cols_fit[0].extend(ex.iter().map(|v| v * v));
    let (coef, _) = linfit(&cols_fit, &target)?;
    let cols = |bc: [f64; 2]| {
        vec![
            xs.iter()
                .map(|&xi| (bc[0] * xi + bc[1] * xi * xi).sin())
                .collect(),
            xs.iter()
                .map(|&xi| (bc[0] * xi + bc[1] * xi * xi).cos())
                .collect(),
        ]
    };
    let (mut b, mut c) = (coef[1], coef[0]);
    let (pq, _) = linfit(&cols([b, c]), &ys)?;
    let (mut amp, mut phase) = (pq[0].hypot(pq[1]), pq[1].atan2(pq[0]));
    let flip = (b + c * (xs[0] + xs[xs.len() - 1])).signum();
    (b, c, phase, amp) = (b * flip, c * flip, phase * flip, amp * flip);
    // Negative amplitude folds into a π phase shift.
    let (amp, phase) = (amp.abs(), phase + if amp < 0.0 { PI } else { 0.0 });
    let mut out = p0.to_vec();
    out[r[0]] = amp;
    out[r[1]] = b;
    out[r[2]] = c;
    out[r[3]] = phase.sin().atan2(phase.cos());
    Some(out)
}

// ---- amplitude-modulated carrier estimator -------------------------------------

/// Carrier frequency from linear-interpolated zero crossings (spacing π/d).
fn carrier_freq(xs: &[f64], ys: &[f64]) -> Option<f64> {
    let mut cross = Vec::new();
    for i in 0..ys.len() - 1 {
        if ys[i] == 0.0 {
            cross.push(xs[i]);
        } else if ys[i] * ys[i + 1] < 0.0 {
            cross.push(xs[i] + (xs[i + 1] - xs[i]) * ys[i] / (ys[i] - ys[i + 1]));
        }
    }
    if cross.len() < 5 {
        return None;
    }
    let ks: Vec<f64> = (0..cross.len()).map(|k| k as f64).collect();
    let (slope, _) = linfit(&[ks, vec![1.0; cross.len()]], &cross)?;
    (slope[0] > 0.0).then_some(std::f64::consts::PI / slope[0])
}

fn am_start(s: &Shape, x: &[f64], y: &[f64], p0: &[f64], dl: Option<Instant>) -> Option<Vec<f64>> {
    if s.kind != AM {
        return None;
    }
    let r = s.roles;
    let (xs, ys) = uniform_sorted(x, y)?;
    let d0 = carrier_freq(&xs, &ys)?;
    let ext = extrema(&xs, &ys);
    if ext.len() < 5 {
        return None;
    }
    let env_x: Vec<f64> = ext.iter().map(|p| p.0).collect();
    let env_y: Vec<f64> = ext.iter().map(|p| p.1.abs()).collect();
    let env_sse = |c: f64| {
        let cols = vec![
            vec![1.0; env_x.len()],
            env_x.iter().map(|&xi| (c * xi).cos()).collect(),
            env_x.iter().map(|&xi| (c * xi).sin()).collect(),
        ];
        sse_of(&cols, &env_y)
    };
    // Envelope samples sit at carrier extrema (spacing π/d0), so its
    // fundamental modulator range is (0, d0]; higher candidates alias to it.
    // The scan is capped at 256 steps: the count never scales with the
    // absolute carrier (rescaling x by 1e-6 multiplies d0 by 1e6), so the
    // cost is fixed. Typical carriers (d0 ≤ 64) keep the original 0.25 grid;
    // larger ones get a proportionally wider grid and the polish below
    // refines it with scale-relative steps.
    let n = ((d0 / 0.25).ceil() as usize).clamp(1, 48);
    let step = d0 / n as f64;
    let mut best = (f64::INFINITY, d0);
    for i in 1..=n {
        if i % 16 == 0 && dl.is_some_and(|d| Instant::now() >= d) {
            return None;
        }
        let f = env_sse(i as f64 * step);
        if f < best.0 {
            best = (f, i as f64 * step);
        }
    }
    let cols = |cd: [f64; 2]| {
        vec![
            xs.iter().map(|&xi| (cd[1] * xi).sin()).collect(),
            xs.iter()
                .map(|&xi| (cd[0] * xi).cos() * (cd[1] * xi).sin())
                .collect(),
        ]
    };
    let (cmod, carrier) = (best.1, d0);
    let (pq, _) = linfit(&cols([cmod, carrier]), &ys)?;
    if pq[0].abs() < 1e-300 {
        return None;
    }
    let mut out = p0.to_vec();
    for (i, &v) in [pq[0], pq[1] / pq[0], cmod, carrier].iter().enumerate() {
        out[r[i]] = v;
    }
    Some(out)
}

// ---- staging -------------------------------------------------------------------

/// Gated candidate start: subsample and full pre-gates, estimator (if any),
/// width guard, and the loss guard against `p0`. `None` keeps the caller's start.
pub(crate) fn staged(s: &Shape, pr: &Problem, p0: &[f64], dl: Option<Instant>) -> Option<Vec<f64>> {
    if dl.is_some_and(|d| Instant::now() >= d) {
        return None;
    }
    // Weighted fits never stage: the estimators work on raw targets.
    let x = pr.column0().filter(|_| pr.w.is_none())?;
    let y = &pr.y_eff;
    let stride = (pr.m / 32).max(1);
    let var_sub = var_over(y, stride);
    let sub_ratio = loss_over(s, p0, pr, y, stride) / var_sub;
    if !(var_sub > 0.0 && var_sub.is_finite() && sub_ratio >= 0.25) {
        return None;
    }
    let (var_full, loss0) = (var_over(y, 1), loss_over(s, p0, pr, y, 1));
    if !(var_full > 0.0 && var_full.is_finite()) || !loss0.is_finite() || loss0 / var_full < 0.75 {
        return None;
    }
    let cand = match s.kind {
        PEAK => peak_start(s, x, y, p0)?,
        CHIRP => chirp_start(s, x, y, p0)?,
        AM => am_start(s, x, y, p0, dl)?,
        _ => unreachable!(),
    };
    let cand_loss = loss_over(s, &cand, pr, y, 1);
    (cand.iter().all(|v| v.is_finite()) && cand_loss.is_finite() && cand_loss < loss0)
        .then_some(cand)
}

// Structural start for recognised shapes, gated inside `staged`; the work
// floor keeps it off small fits where its overhead cannot pay. The candidate
// is clamped FIRST and accepted only if the actual problem loss of the
// clamped candidate still beats the (already clamped) start, so the loss
// guarantee `staged` checked pre-clamp is never voided by the box.
pub(crate) fn staged_start(
    c: &crate::expr::Compiled,
    prob: &mut Problem,
    theta0: &mut Vec<f64>,
    opts: &Option<Opts>,
    dl: Option<Instant>,
) {
    let Some(shape) = &c.shape else { return };
    if prob.m.saturating_mul(theta0.len()) < MIN_WORK {
        return;
    }
    let Some(mut cand) = staged(shape, prob, theta0, dl) else {
        return;
    };
    // The pre-clamp guard inside `staged` stands unless the box changes the
    // candidate: only then is the actual-model pair (clamped candidate, clamped
    // start) evaluated, so an unbounded fit pays no extra residual pass.
    let mut clamped = cand.clone();
    crate::fit::clamp_start(&mut clamped, opts);
    if clamped != cand {
        cand = clamped;
        let mut buf = vec![0.0; prob.m];
        let (sc, s0) = (
            prob.residual(&cand, &mut buf),
            prob.residual(theta0, &mut buf),
        );
        if !(prob.loss(sc).is_finite() && prob.loss(sc) < prob.loss(s0)) {
            return;
        }
    }
    *theta0 = cand;
}

/// For a `model` with a square root that has a parameter inside: whether anything in the model
/// can bend, as `max(x - c, 0)` does. `None` for other models.
pub(crate) fn root(model: &Program) -> Option<bool> {
    let mut varies = Vec::with_capacity(model.ops.len());
    let root = model.ops.iter().any(|op| {
        let mut moves = matches!(op, Op::Param(_));
        op.visit_args(|r| moves |= varies[r as usize]);
        varies.push(moves);
        moves && matches!(op, Op::Un(Un::Sqrt, _))
    });
    let bend = |op: &Op| {
        matches!(
            op,
            Op::Bin(Bin::Max | Bin::Min, ..) | Op::Un(Un::Abs, _) | Op::Select(..)
        )
    };
    root.then(|| model.ops.iter().any(bend))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;
    use crate::problem::Problem;

    const LORENTZ: &str = "a/(1 + (-b + x)**2/c**2) + d";
    const PSEUDO: &str =
        "a*exp(-0.6931471805599453*(-b + x)**2/c**2) + d/(1 + (-b + x)**2/c**2) + e";
    const CHIRP: &str = "a*sin(b*x + c*x**2 + d)";
    const AM: &str = "a*(b*cos(c*x) + 1)*sin(d*x)";

    fn staged_for(expr: &str, truth: &[f64], p0: &[f64]) -> Option<Vec<f64>> {
        let model = compile(expr, &["x".to_string()], None).unwrap();
        let shape = model.shape.clone()?;
        let x: Vec<f64> = (0..128).map(|i| 0.01 + i as f64 * (0.99 / 127.0)).collect();
        let y: Vec<f64> = x.iter().map(|&xi| value(&shape, truth, xi)).collect();
        let prob = Problem::new(&model, vec![x], y, None).unwrap();
        staged(&shape, &prob, p0, None)
    }

    #[test]
    fn detects_the_four_shapes_and_rejects_neighbours() {
        for expr in [LORENTZ, PSEUDO, CHIRP, AM] {
            let model = compile(expr, &["x".to_string()], None).unwrap();
            assert!(model.shape.is_some(), "{expr}");
        }
        for expr in [
            "a*x**b/(c**b + x**b) + d",
            "a/(1 + (-b + x)**2/c**2) + d + e*x",
            "a*sin(b*x + c*x**2 + d) + e",
            "a*exp(-b*x) + c",
        ] {
            let model = compile(expr, &["x".to_string()], None).unwrap();
            assert!(model.shape.is_none(), "{expr}");
        }
    }

    #[test]
    fn stages_far_starts_to_the_truth() {
        for (expr, truth) in [
            (LORENTZ, &[1.99, 0.42, 0.066, 0.214][..]),
            (PSEUDO, &[1.15, 0.59, 0.081, 0.75, 0.089][..]),
            (CHIRP, &[0.9, 6.8, 17.16, 0.34][..]),
            (AM, &[0.92, 0.45, 7.7, 48.1][..]),
        ] {
            let got = staged_for(expr, truth, &vec![1.0; truth.len()])
                .unwrap_or_else(|| panic!("no stage for {expr}"));
            // A start is a basin seed, not a final estimate: it must cut the
            // loss by orders of magnitude (LM polishes the last digits).
            let model = compile(expr, &["x".to_string()], None).unwrap();
            let shape = model.shape.clone().unwrap();
            let x: Vec<f64> = (0..128).map(|i| 0.01 + i as f64 * (0.99 / 127.0)).collect();
            let loss = |th: &[f64]| {
                let sse: f64 = x
                    .iter()
                    .map(|&xi| (value(&shape, th, xi) - value(&shape, truth, xi)).powi(2))
                    .sum();
                sse / x.len() as f64
            };
            let p0 = vec![1.0; truth.len()];
            assert!(
                loss(&got) <= 1e-2 * loss(&p0),
                "{expr} staged loss {:e} vs start {:e}",
                loss(&got),
                loss(&p0)
            );
        }
    }

    #[test]
    fn lorentz_only_amp_sharing_centre_is_rejected() {
        // `b` is an unused fourth parameter: with the sentinel counted as a
        // role (the old bug) the sliced roles looked distinct at nparams=4;
        // the lorentz amplitude actually shares `a` with the centre.
        let names: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
        let shared = compile(
            "a/(1 + (-a + x)**2/c**2) + d",
            &["x".to_string()],
            Some(&names),
        )
        .unwrap();
        assert!(shared.shape.is_none(), "shared amp/centre must not detect");
        let valid = compile(LORENTZ, &["x".to_string()], None).unwrap();
        assert!(valid.shape.is_some(), "valid lorentz-only must detect");
    }

    #[test]
    fn am_scan_is_fixed_under_x_rescaling() {
        // Same AM problem with x scaled by 1e-6: frequencies scale by 1e6,
        // which under the old 0.25 grid meant ~1.9e8 scan iterations.
        let model = compile(AM, &["x".to_string()], None).unwrap();
        let shape = model.shape.clone().unwrap();
        let truth = [0.92, 0.45, 7.7e6, 48.1e6];
        let x: Vec<f64> = (0..128)
            .map(|i| (0.01 + i as f64 * (0.99 / 127.0)) * 1e-6)
            .collect();
        let y: Vec<f64> = x.iter().map(|&xi| value(&shape, &truth, xi)).collect();
        let prob = Problem::new(&model, vec![x], y, None).unwrap();
        let got = staged(&shape, &prob, &[1.0; 4], None).unwrap();
        // The cap makes the scan scale-free; the seed must land in the basin
        // (the old 0.25 grid implied ~1.9e8 iterations here).
        let loss = |th: &[f64]| {
            let sse: f64 = (0..prob.m)
                .map(|i| (value(&shape, th, prob.column0().unwrap()[i]) - prob.y_eff[i]).powi(2))
                .sum();
            sse / prob.m as f64
        };
        assert!(
            loss(&got) <= 1e-2 * loss(&[1.0; 4]),
            "rescaled AM {got:?} vs {truth:?}"
        );
    }

    #[test]
    fn near_starts_are_not_staged() {
        for (expr, truth) in [
            (LORENTZ, &[1.99, 0.42, 0.066, 0.214][..]),
            (CHIRP, &[0.9, 6.8, 17.16, 0.34][..]),
            (AM, &[0.92, 0.45, 7.7, 48.1][..]),
        ] {
            assert!(staged_for(expr, truth, truth).is_none(), "{expr}");
        }
    }
}
