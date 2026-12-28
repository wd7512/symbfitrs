//! A compile-time start for sampled mixtures of one carrier kind.
//!
//! When a model is a sum of at least two `sin` terms, or at least two
//! decaying-`exp` terms, plus optional offset parameters, uniformly
//! sampled values of either carrier obey one constant-coefficient
//! recurrence. The roots of that recurrence sit on a Hankel pencil:
//! the dominant singular subspace of the sample Hankel matrix is
//! shift-invariant, so the eigenvalues of the shift between its first
//! and last rows are the per-step modes `z`. Readings: `-ln z / h`
//! for a decay rate, `arg z / h` for a sine frequency (conjugate
//! pairs; the positive-imaginary member of each pair). One such
//! pencil serves both arms; only the reading differs.
//!
//! Detection runs once at compile time on the model tape and the
//! verdict is cached on `Compiled`, so other models never reach the
//! estimator. A candidate start replaces the caller's only when it
//! is finite and strictly lowers the initial loss.

use std::cmp::Ordering;
use std::time::Instant;

use nalgebra::linalg::Schur;
use nalgebra::{Complex, DMatrix};

use crate::constants::{SVD_EPS, SVD_MAX_ITERS};
use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::tape::{Bin, Op, Program, Un};

/// Skip the estimator when the caller's start already explains all
/// but this fraction of the target variance.
const PRE_GATE_RATIO: f64 = 1e-4;
/// Cap on samples fed to the pencil (longer runs are decimated).
const MAX_POINTS: usize = 256;
/// Bound on tape registers the flattening walk will visit.
const MAX_VISITS: usize = 4096;
/// Schur iteration cap for the small shift matrix.
const SCHUR_MAX_ITERS: usize = 512;
/// Passes the subspace iteration gets, and the movement at which it has settled.
const SUBSPACE_ITERS: usize = 8;
const SUBSPACE_TOL: f64 = 1e-8;
/// The SVD runs instead below this many rows per mode (it is as cheap there), for
/// rough data below this window, and for a mode this weak or a remainder this close.
const SUBSPACE_MIN_ROWS: usize = 24;
const SUBSPACE_ROWS_PER_MODE: usize = 5;
const SUBSPACE_WEAKEST: f64 = 1e-6;
const SUBSPACE_GAP: f64 = 0.1;

/// A detected mixture: carrier kind, the rate/frequency parameter
/// indices in program (sum-term) order, and whether an offset
/// parameter (a mode at `z = 1`) is present.
#[derive(Clone, Debug)]
pub(crate) struct Detected {
    pub(crate) sin: bool,
    pub(crate) slots: Vec<usize>,
    pub(crate) offset: bool,
}

enum Leaf {
    Offset(usize),
    Term {
        amp: Option<usize>,
        slot: usize,
        var: u32,
        sin: bool,
    },
}

fn at(prog: &Program, reg: u32) -> Option<&Op> {
    prog.ops.get(reg as usize)
}

/// Strip negation layers, reporting whether their count was odd.
fn unneg(prog: &Program, reg: u32) -> (u32, bool) {
    let (mut reg, mut odd) = (reg, false);
    while matches!(at(prog, reg), Some(Op::Un(Un::Neg, _))) {
        let Some(Op::Un(Un::Neg, inner)) = at(prog, reg) else {
            break;
        };
        reg = *inner;
        odd = !odd;
    }
    (reg, odd)
}

fn param_at(prog: &Program, reg: u32) -> Option<(usize, bool)> {
    let (reg, neg) = unneg(prog, reg);
    match at(prog, reg) {
        Some(Op::Param(i)) => Some((*i as usize, neg)),
        _ => None,
    }
}

fn var_at(prog: &Program, reg: u32) -> Option<(u32, bool)> {
    let (reg, neg) = unneg(prog, reg);
    match at(prog, reg) {
        Some(Op::Var(v)) => Some((*v, neg)),
        _ => None,
    }
}

/// `(slot, var, overall-negative)` for a carrier argument of the
/// shape `±slot * ±Var` in either operand order.
fn product_arg(prog: &Program, arg: u32) -> Option<(usize, u32, bool)> {
    let (prod, outer) = unneg(prog, arg);
    let Op::Bin(Bin::Mul, a, b) = at(prog, prod)? else {
        return None;
    };
    for (x, y) in [(*a, *b), (*b, *a)] {
        if let (Some((slot, np)), Some((var, nv))) = (param_at(prog, x), var_at(prog, y)) {
            return Some((slot, var, outer ^ np ^ nv));
        }
    }
    None
}

fn carrier_term(prog: &Program, reg: u32, amp: Option<usize>) -> Option<Leaf> {
    let (sin, arg) = match at(prog, reg)? {
        Op::Un(Un::Sin, a) => (true, *a),
        Op::Un(Un::Exp, a) => (false, *a),
        _ => return None,
    };
    let (slot, var, negative) = product_arg(prog, arg)?;
    // Exponential terms must be decaying: the argument is `-rate * x`.
    if !sin && !negative {
        return None;
    }
    Some(Leaf::Term {
        amp,
        slot,
        var,
        sin,
    })
}

fn parse_leaf(prog: &Program, reg: u32) -> Option<Leaf> {
    let (reg, _) = unneg(prog, reg);
    match at(prog, reg)? {
        Op::Param(i) => Some(Leaf::Offset(*i as usize)),
        Op::Un(Un::Sin | Un::Exp, _) => carrier_term(prog, reg, None),
        Op::Bin(Bin::Mul, a, b) => {
            for (side, carrier) in [(*a, *b), (*b, *a)] {
                if let Some((amp, _)) = param_at(prog, side) {
                    if let Some(leaf) = carrier_term(prog, carrier, Some(amp)) {
                        return Some(leaf);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn collect(prog: &Program, reg: u32, out: &mut Vec<u32>, budget: &mut usize) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    match at(prog, reg) {
        Some(Op::Bin(Bin::Add | Bin::Sub, a, b)) => {
            let (a, b) = (*a, *b);
            collect(prog, a, out, budget) && collect(prog, b, out, budget)
        }
        Some(_) => {
            out.push(reg);
            true
        }
        None => false,
    }
}

fn claim(seen: &mut [bool], param: usize) -> Option<()> {
    let taken = seen.get_mut(param)?;
    (!*taken).then(|| *taken = true)
}

/// Structural mixture verdict for a model tape, cached at compile
/// time. The output must flatten (over `+`/`-`) into offset
/// parameters and at least two terms of one carrier kind, all over
/// one shared variable, with every parameter claimed exactly once
/// as an amplitude, a rate/frequency, or an offset. Gaussian and
/// Lorentzian carriers cannot parse: their arguments mix the centre
/// and width, or the term is a quotient.
pub(crate) fn detect(prog: &Program, n_params: usize) -> Option<Detected> {
    if prog.outputs.len() != 1 || prog.outputs[0].len() != 1 {
        return None;
    }
    let mut leaves = Vec::new();
    let mut budget = MAX_VISITS;
    if !collect(prog, prog.outputs[0][0], &mut leaves, &mut budget) {
        return None;
    }
    let mut seen = vec![false; n_params];
    let (mut slots, mut kind, mut var, mut offset) = (Vec::new(), None, None, false);
    for reg in leaves {
        match parse_leaf(prog, reg)? {
            Leaf::Offset(param) => {
                claim(&mut seen, param)?;
                offset = true;
            }
            Leaf::Term {
                amp,
                slot,
                var: v,
                sin,
            } => {
                if kind.is_some_and(|s| s != sin) || var.is_some_and(|x| x != v) {
                    return None;
                }
                kind = Some(sin);
                var = Some(v);
                for param in amp.into_iter().chain([slot]) {
                    claim(&mut seen, param)?;
                }
                slots.push(slot);
            }
        }
    }
    if slots.len() < 2 || !seen.iter().all(|&s| s) {
        return None;
    }
    Some(Detected {
        sin: kind?,
        slots,
        offset,
    })
}

/// Sort samples by `x`, require one uniform step, decimate long
/// runs, and return the values with the (decimated) step.
fn ordered(x: &[f64], y: &[f64]) -> Option<(Vec<f64>, f64)> {
    if x.len() != y.len()
        || x.len() < 4
        || !x.iter().zip(y).all(|(a, b)| a.is_finite() && b.is_finite())
    {
        return None;
    }
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(Ordering::Equal));
    let xs: Vec<f64> = idx.iter().map(|&i| x[i]).collect();
    let step = xs[1] - xs[0];
    let tol = step.abs() * 1e-7 + 1e-12;
    if step.partial_cmp(&0.0) != Some(Ordering::Greater)
        || xs.windows(2).any(|w| (w[1] - w[0] - step).abs() > tol)
    {
        return None;
    }
    let stride = y.len().div_ceil(MAX_POINTS);
    let seq: Vec<f64> = idx.iter().step_by(stride).map(|&i| y[i]).collect();
    Some((seq, step * stride as f64))
}

/// Whether a deadline has passed (`None` never expires). The SVD
/// and Schur calls below are single library calls with hard
/// iteration caps on at most 256 samples, so checking at every
/// phase boundary bounds the overshoot by one capped call.
fn expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|deadline| Instant::now() >= deadline)
}

/// The dominant `rank`-dimensional column space by subspace iteration,
/// a small fraction of the SVD's cost. `None` where that would not pay
/// or could not be trusted, and the SVD decides instead.
fn iterate(hankel: &DMatrix<f64>, rank: usize) -> Option<DMatrix<f64>> {
    if hankel.nrows() < SUBSPACE_ROWS_PER_MODE * rank {
        return None;
    }
    let mut q = leading_columns(hankel, rank)?;
    for _ in 0..SUBSPACE_ITERS {
        // Through the two halves, never `H Hᵀ`, which squares the conditioning.
        let next = (hankel * hankel.tr_mul(&q).qr().q()).qr().q();
        let moved = (&next - &q * (q.transpose() * &next)).norm();
        q = next;
        if moved < SUBSPACE_TOL {
            return Some(q);
        }
    }
    None
}

/// A first basis by pivoted Gram-Schmidt, which also shows in one pass a mode
/// barely above rounding or noise close behind the last one.
fn leading_columns(hankel: &DMatrix<f64>, rank: usize) -> Option<DMatrix<f64>> {
    let mut rest = hankel.clone();
    let mut q = DMatrix::zeros(hankel.nrows(), rank);
    let largest = |m: &DMatrix<f64>| {
        let norms = m.column_iter().map(|c| c.norm()).enumerate();
        norms.max_by(|a, b| a.1.total_cmp(&b.1))
    };
    let mut pivots = Vec::with_capacity(rank);
    for k in 0..rank {
        let (j, norm) = largest(&rest)?;
        pivots.push(norm);
        let u = rest.column(j) / norm;
        let along = rest.tr_mul(&u);
        rest.ger(-1.0, &u, &along, 1.0);
        q.set_column(k, &u);
    }
    let (first, last, behind) = (pivots[0], pivots[rank - 1], largest(&rest)?.1);
    (last > SUBSPACE_WEAKEST * first && behind < SUBSPACE_GAP * last).then_some(q)
}

/// The same space from the singular value decomposition.
fn dominant(hankel: DMatrix<f64>, rank: usize) -> Option<DMatrix<f64>> {
    let svd = hankel.try_svd_unordered(true, false, SVD_EPS, SVD_MAX_ITERS)?;
    let (u, s) = (svd.u?, svd.singular_values);
    let mut order: Vec<usize> = (0..s.len()).collect();
    order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap_or(Ordering::Equal));
    (s[order[rank - 1]] > 0.0).then(|| u.select_columns(&order[..rank]))
}

/// Modes of one sampled run: dominant Hankel subspace, its shift,
/// and the shift's eigenvalues.
fn pencil_modes(seq: &[f64], rank: usize, deadline: Option<Instant>) -> Option<Vec<Complex<f64>>> {
    let m = seq.len();
    // A third of the run as the window (never below what the shift
    // needs): the wide Hankel keeps the same modes at a third of
    // the square-window SVD cost.
    let rows = (m / 3).max(2 * rank + 2);
    if rank == 0 || rows + rank > m {
        return None;
    }
    let cols = m - rows + 1;
    let hankel = DMatrix::from_fn(rows, cols, |i, j| seq[i + j]);
    if expired(deadline) {
        return None;
    }
    // Noise turns a short run often, and there the SVD decides anyway: don't try first.
    let turns = seq
        .windows(3)
        .filter(|w| (w[1] - w[0]) * (w[2] - w[1]) < 0.0);
    let quick = hankel.nrows() >= SUBSPACE_MIN_ROWS || turns.count() <= rank;
    let sub = quick.then(|| iterate(&hankel, rank)).flatten();
    let sub = sub.or_else(|| dominant(hankel, rank))?;
    let top = sub.rows(0, rows - 1).clone_owned();
    let lower = sub.rows(1, rows - 1).clone_owned();
    let gram = top.transpose() * &top;
    let psi = gram.cholesky()?.solve(&(top.transpose() * &lower));
    if expired(deadline) {
        return None;
    }
    let schur = Schur::try_new(psi, f64::EPSILON, SCHUR_MAX_ITERS)?;
    Some(schur.complex_eigenvalues().iter().copied().collect())
}

/// Read rates or frequencies off the modes. An offset mode (at
/// `z = 1`) is dropped first when the model carries an offset.
fn readings(mut modes: Vec<Complex<f64>>, det: &Detected, step: f64) -> Option<Vec<f64>> {
    if det.offset {
        let dist = |z: &Complex<f64>| (z.re - 1.0).powi(2) + z.im.powi(2);
        let at = modes
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| dist(a).partial_cmp(&dist(b)).unwrap_or(Ordering::Equal))?
            .0;
        modes.remove(at);
    }
    let mut vals: Vec<f64> = if det.sin {
        modes
            .iter()
            .filter(|z| z.im > 1e-9)
            .map(|z| z.im.atan2(z.re) / step)
            .collect()
    } else {
        if modes
            .iter()
            .any(|z| z.re <= 0.0 || z.im.abs() > 1e-6 * (1.0 + z.re.hypot(z.im)))
        {
            return None;
        }
        modes.iter().map(|z| -z.re.ln() / step).collect()
    };
    if vals.len() != det.slots.len() {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    vals.iter().all(|v| v.is_finite()).then_some(vals)
}

fn estimate(x: &[f64], y: &[f64], det: &Detected, deadline: Option<Instant>) -> Option<Vec<f64>> {
    if expired(deadline) {
        return None;
    }
    let (seq, step) = ordered(x, y)?;
    if expired(deadline) {
        return None;
    }
    let rank = det.slots.len() * if det.sin { 2 } else { 1 } + usize::from(det.offset);
    let modes = pencil_modes(&seq, rank, deadline)?;
    readings(modes, det, step)
}

fn variance(y: &[f64]) -> f64 {
    let mean = y.iter().sum::<f64>() / y.len().max(1) as f64;
    y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / y.len().max(1) as f64
}

/// Inputs to [`apply`] other than the problem and the start it may
/// replace: bounds, the detected mixture, the sampled run, and the
/// shared fit deadline.
pub(crate) struct Start<'a> {
    pub(crate) opts: &'a Option<Opts>,
    pub(crate) det: &'a Detected,
    pub(crate) xy: (&'a [f64], &'a [f64]),
    pub(crate) deadline: Option<Instant>,
}

/// Replace the caller's start with the pencil estimate when the
/// pre-gate passes and the best of the program-order and
/// start-order assignments strictly beats the caller's loss.
/// Amplitudes and offsets stay at the caller's values.
pub(crate) fn apply(prob: &mut Problem, theta: &mut Vec<f64>, start: Start<'_>) {
    let Start {
        opts,
        det,
        xy,
        deadline,
    } = start;
    let (x, y) = xy;
    let mut buf = vec![0.0; prob.m];
    let sse0 = prob.residual(theta, &mut buf);
    let loss0 = prob.loss(sse0);
    let scale = variance(&prob.y_eff);
    if loss0.is_finite() && scale.is_finite() && loss0 <= PRE_GATE_RATIO * scale {
        return;
    }
    let Some(est) = estimate(x, y, det, deadline) else {
        return;
    };
    if expired(deadline) {
        return;
    }
    let mut orders = vec![det.slots.clone()];
    let mut by_start = det.slots.clone();
    by_start.sort_by(|&a, &b| theta[a].partial_cmp(&theta[b]).unwrap_or(Ordering::Equal));
    if by_start != orders[0] {
        orders.push(by_start);
    }
    let mut best: Option<(f64, Vec<f64>)> = None;
    for order in &orders {
        let mut cand = theta.clone();
        for (n, &slot) in order.iter().enumerate() {
            cand[slot] = est[n];
        }
        if let Some(o) = opts {
            for &slot in &det.slots {
                let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[slot]);
                let hi = o.upper.as_ref().map_or(f64::INFINITY, |b| b[slot]);
                cand[slot] = cand[slot].clamp(lo, hi);
            }
        }
        let sse = prob.residual(&cand, &mut buf);
        let loss = prob.loss(sse);
        if best.as_ref().is_none_or(|(bl, _)| loss < *bl) {
            best = Some((loss, cand));
        }
    }
    if let Some((loss, cand)) = best {
        if cand.iter().all(|v| v.is_finite())
            && loss.is_finite()
            && (!loss0.is_finite() || loss < loss0)
        {
            *theta = cand;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;

    fn detected(expr: &str) -> Option<Detected> {
        let c = compile(expr, &["x".into()], None).unwrap();
        c.spectral.clone()
    }

    #[test]
    fn detector_accepts_mixtures() {
        let d = detected("a*exp(-b*x) + c*exp(-d*x) + e").unwrap();
        assert!(!d.sin && d.offset && d.slots == [1, 3]);
        let d = detected("a*sin(b*x) - sin(d*x) + c*sin(e*x)").unwrap();
        assert!(d.sin && !d.offset && d.slots == [1, 2, 4]);
        let d = detected("exp(-b*x)*a + exp(x*-d)*c").unwrap();
        assert!(!d.sin && d.slots == [0, 2]);
    }

    #[test]
    fn detector_rejects_non_mixtures() {
        for expr in [
            "a*exp(-b*x) + c",                           // one term
            "a*sin(b*x)",                                // one term
            "a*sin(b*x) + c*exp(-d*x)",                  // mixed kinds
            "a*exp(b*x) + c*exp(d*x)",                   // growth, not decay
            "a*exp(-b*x) + c*exp(-b*x)",                 // shared rate
            "a*exp(-((x-c)/w)^2) + b*exp(-((x-d)/v)^2)", // Gaussian carriers
            "a/(1 + (x-b)^2/c^2) + d/(1 + (x-e)^2/f^2)", // Lorentzian quotients
            "a*sin(b*x) + c*sin(d*y)",                   // two variables, handled below
            "a*sin(b*x) + c*sin(d*x) + e*x",             // unclaimed shape
        ] {
            let vars = if expr.contains('y') {
                vec!["x".into(), "y".into()]
            } else {
                vec!["x".into()]
            };
            let c = compile(expr, &vars, None).unwrap();
            assert!(c.spectral.is_none(), "{expr}");
        }
    }

    fn grid(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 / (n - 1) as f64).collect()
    }

    #[test]
    fn pencil_reads_both_arms() {
        let x = grid(64);
        let y: Vec<f64> = x
            .iter()
            .map(|t| 2.0 * (-0.5 * t).exp() - 1.0 * (-2.0 * t).exp() + 0.25)
            .collect();
        let det = Detected {
            sin: false,
            slots: vec![0, 0],
            offset: true,
        };
        let got = estimate(&x, &y, &det, None).unwrap();
        assert!(
            (got[0] - 0.5).abs() < 1e-6 && (got[1] - 2.0).abs() < 1e-6,
            "{got:?}"
        );

        let y: Vec<f64> = x
            .iter()
            .map(|t| (1.7 * t).sin() - 0.5 * (6.0 * t).sin())
            .collect();
        let det = Detected {
            sin: true,
            slots: vec![0, 0],
            offset: false,
        };
        let got = estimate(&x, &y, &det, None).unwrap();
        assert!(
            (got[0] - 1.7).abs() < 1e-5 && (got[1] - 6.0).abs() < 1e-5,
            "{got:?}"
        );
    }

    #[test]
    fn far_sin_mixture_starts_at_the_solution() {
        let c = compile(
            "a0*sin(b0*x) + a1*sin(b1*x) + a2*sin(b2*x) + a3*sin(b3*x)",
            &["x".into()],
            None,
        )
        .unwrap();
        let truth = [-1.3, 0.54, -0.53, -0.96, 1.64, 5.61, 6.86, 9.78];
        let x = grid(64);
        let y: Vec<f64> = x
            .iter()
            .map(|t| {
                truth[..4]
                    .iter()
                    .zip(&truth[4..])
                    .map(|(a, w)| a * (w * t).sin())
                    .sum()
            })
            .collect();
        let data = crate::driver::Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![1.0, 0.18, 0.01, 1.4, 4.87, 11.3, 9.32, 11.74]),
            ..Default::default()
        };
        let opts = crate::driver::FitOptions {
            budget_ms: 100.0,
            ..Default::default()
        };
        let r = c.fit(data, &opts).unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        assert!(r.loss < 1e-20, "{r:?}");
    }

    fn loss_of(prob: &mut crate::problem::Problem, theta: &[f64]) -> f64 {
        let mut buf = vec![0.0; prob.m];
        let sse = prob.residual(theta, &mut buf);
        prob.loss(sse)
    }

    fn applied(
        expr: &str,
        x: &[f64],
        y: &[f64],
        w: Option<Vec<f64>>,
        p0: &[f64],
    ) -> (Vec<f64>, f64, f64) {
        let c = compile(expr, &["x".into()], None).unwrap();
        let det = c.spectral.clone().unwrap();
        let mut prob = crate::problem::Problem::new(&c, vec![x.to_vec()], y.to_vec(), w).unwrap();
        let before = loss_of(&mut prob, p0);
        let mut theta = p0.to_vec();
        let start = Start {
            opts: &None,
            det: &det,
            xy: (x, y),
            deadline: None,
        };
        apply(&mut prob, &mut theta, start);
        let after = loss_of(&mut prob, &theta);
        (theta, before, after)
    }

    #[test]
    fn the_iteration_agrees_with_the_svd_and_leaves_noise_to_it() {
        let projector = |q: &DMatrix<f64>| q * q.transpose();
        let decays = |i: usize, j: usize| {
            let t = (i + j) as f64 * 0.02;
            (-t).exp() + 0.5 * (-4.0 * t).exp()
        };
        let clean = DMatrix::from_fn(40, 80, decays);
        let fast = iterate(&clean, 2).unwrap();
        let full = dominant(clean.clone(), 2).unwrap();
        assert!((projector(&fast) - projector(&full)).norm() < 1e-8);
        let noisy = DMatrix::from_fn(40, 80, |i, j| {
            decays(i, j)
                + 1e-2 * ((i + j) as f64 * 12.9898).sin()
                + 1e-2 * ((i + j) as f64 * 78.233).sin()
                + 1e-2 * ((i + j) as f64 * 37.719).sin()
        });
        assert!(iterate(&noisy, 2).is_none());
    }

    #[test]
    fn irregular_sampling_yields_no_estimate() {
        let mut x = grid(64);
        for (i, v) in x.iter_mut().enumerate() {
            *v += 0.002 * ((i * 7) % 5) as f64;
        }
        let y: Vec<f64> = x
            .iter()
            .map(|t| 2.0 * (-0.5 * t).exp() - (-2.0 * t).exp() + 0.25)
            .collect();
        let det = Detected {
            sin: false,
            slots: vec![0, 0],
            offset: true,
        };
        assert!(estimate(&x, &y, &det, None).is_none());
    }

    #[test]
    fn aliased_frequency_never_worsens_the_start() {
        let x = grid(128);
        let y: Vec<f64> = x
            .iter()
            .map(|t| (500.0 * t).sin() + 0.5 * (3.0 * t).sin())
            .collect();
        let det = Detected {
            sin: true,
            slots: vec![0, 0],
            offset: false,
        };
        if let Some(vals) = estimate(&x, &y, &det, None) {
            assert!(vals.iter().all(|v| v.is_finite()), "{vals:?}");
        }
        let (theta, before, after) = applied(
            "a*sin(b*x) + c*sin(d*x)",
            &x,
            &y,
            None,
            &[1.0, 2.0, 1.0, 2.5],
        );
        assert!(theta.iter().all(|v| v.is_finite()), "{theta:?}");
        assert!(after <= before, "start worsened: {before} -> {after}");
    }

    #[test]
    fn noisy_mixture_improves_or_safely_rejects() {
        let x = grid(64);
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let noise = (((i as f64) * 0.6180339887498949).fract() - 0.5) * 0.004;
                2.0 * (-0.5 * t).exp() - (-2.0 * t).exp() + 0.25 + noise
            })
            .collect();
        let (theta, before, after) = applied(
            "a*exp(-b*x) + c*exp(-d*x) + e",
            &x,
            &y,
            None,
            &[1.0, 0.9, 1.0, 1.4, 0.0],
        );
        assert!(theta.iter().all(|v| v.is_finite()), "{theta:?}");
        assert!(after <= before, "start worsened: {before} -> {after}");
        let c = compile("a*exp(-b*x) + c*exp(-d*x) + e", &["x".into()], None).unwrap();
        let data = crate::driver::Data {
            x: vec![x],
            y,
            w: None,
            p0: Some(vec![1.0, 0.9, 1.0, 1.4, 0.0]),
            ..Default::default()
        };
        let opts = crate::driver::FitOptions {
            budget_ms: 100.0,
            ..Default::default()
        };
        let r = c.fit(data, &opts).unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        assert!(r.loss < 1e-5, "{r:?}");
        assert!(
            (r.params[1] - 0.5).abs() < 0.2 && (r.params[3] - 2.0).abs() < 0.2,
            "{r:?}"
        );
    }

    #[test]
    fn weighted_start_never_worsens_weighted_loss() {
        let x = grid(64);
        let y: Vec<f64> = x
            .iter()
            .map(|t| 2.0 * (-0.5 * t).exp() - (-2.0 * t).exp() + 0.25)
            .collect();
        let w: Vec<f64> = (0..64).map(|i| if i < 8 { 1e4 } else { 1.0 }).collect();
        let (theta, before, after) = applied(
            "a*exp(-b*x) + c*exp(-d*x) + e",
            &x,
            &y,
            Some(w),
            &[1.0, 1.0, 1.0, 1.0, 0.0],
        );
        assert!(theta.iter().all(|v| v.is_finite()), "{theta:?}");
        assert!(
            after <= before,
            "weighted start worsened: {before} -> {after}"
        );
    }

    #[test]
    fn an_expired_deadline_keeps_the_caller_start() {
        let x = grid(64);
        let y: Vec<f64> = x
            .iter()
            .map(|t| 2.0 * (-0.5 * t).exp() - (-2.0 * t).exp() + 0.25)
            .collect();
        let past = Instant::now()
            .checked_sub(std::time::Duration::from_millis(1))
            .unwrap();
        let det = Detected {
            sin: false,
            slots: vec![0, 0],
            offset: true,
        };
        assert!(estimate(&x, &y, &det, Some(past)).is_none());
        let c = compile("a*exp(-b*x) + c*exp(-d*x) + e", &["x".into()], None).unwrap();
        let det = c.spectral.clone().unwrap();
        let mut prob = crate::problem::Problem::new(&c, vec![x.clone()], y.clone(), None).unwrap();
        let p0 = vec![1.0, 1.0, 1.0, 1.0, 0.0];
        let mut theta = p0.clone();
        let start = Start {
            opts: &None,
            det: &det,
            xy: (&x, &y),
            deadline: Some(past),
        };
        apply(&mut prob, &mut theta, start);
        assert_eq!(theta, p0);
    }
}
