//! Generic black-box linearisation starts (exploration prototype behind the
//! `lin-init` feature).
//!
//! Some models have the form `f(theta) = g(A theta + z0)` for an invertible
//! scalar link `g` applied elementwise and a static design `A` the caller
//! never has to reveal: `tanh(D theta)`, `sin(D theta)`, `exp(D theta)`,
//! a sigmoid of a static design, or a purely affine model (`g` = identity).
//! For those, `g^{-1}(f(theta))` is affine in `theta`, so one linear
//! least-squares solve against `g^{-1}(y)` recovers a start at (near) the
//! exact optimum — no expression inspection, only evaluations of the model
//! tape at probe points.
//!
//! The driver probes the bound problem's `f` at `theta = 0` and at one
//! deterministic pseudo-random `theta` (xorshift, fixed seed, components
//! in `[-1, 1]`), plus one Jacobian evaluation at `0` (through the main
//! problem, so no second tape bind; residuals/Jacobian rows are
//! unweighted by the fit weights, and zero-weight rows are excluded).
//! For a link-affine model the Jacobian columns at `0` are
//! `g'(z0_i) * A[:, j]` row-wise, so
//! `A[:, j] = J[:, j] / g'(z0)` (elementwise per row) — the same design
//! the `p` basis probes `g^{-1}(f(e_j)) - z0` would give, at the cost of
//! a single tape-sized evaluation instead of `p` evaluations plus `m*p`
//! link inverses (measured: the basis-probe variant's overhead ate most
//! of the saving at p=99; the Jacobian probe does not). For each
//! candidate link (identity, tanh, sin, exp, sigmoid, in that order) it
//! forms `z0 = g^{-1}(f(0))` and `A` as above, and checks affinity at
//! pseudo-random points from one RNG stream (how many is adaptive in
//! `p`; see [`affinity_probe_count`]):
//! `||z(theta) - (z0 + A theta)|| / (1 + ||z(theta)||) < 1e-10` on all.
//! A link failing the check (or whose inverse is undefined/non-finite on a
//! probe or on the data) is rejected and the next is tried; if no link
//! passes, there is no candidate and the caller's start is kept unchanged.
//! The affinity check is what makes this safe as a black box: clipping,
//! branch folding (`asin(sin(z))` outside the principal branch), overflow,
//! and genuinely non-linearisable models all show up as a large residual
//! at the random probes and are rejected rather than trusted.
//!
//! Hardening (measured false accept on the synthetic suite): a black-box
//! affinity check alone is NOT sufficient — on `sin_mixture` p=32 the
//! Jacobian at 0 is exactly zero, the first probe's values are all
//! `<= 0.001`, and the sigmoid link's clamp collapses every row (probe
//! and `f(0)` alike) to the same constant `logit(0.001)`, so the sigmoid
//! residual is exactly 0.0 (probes 2 and 3 from the same stream also
//! score 0.0: multi-probe alone would not have caught it). The driver
//! therefore gates on structure first ([`structural_gate`]): only the
//! link the `f` program's output register literally is (a `Tanh`/`Sin`/
//! `Exp` unary, a negated such unary, the `1/(1+exp(z))` sigmoid
//! composite, or a wholly affine program for identity) with an affine
//! argument is tried at all. Defence in depth below that gate: a
//! degenerate (zero-norm) design `A` is rejected outright, and the
//! driver accepts a candidate only when its initial loss is below
//! `LIN_INIT_ACCEPT_RATIO * loss(p0)` (see `constants`). Within the
//! gated path the probe count is also adaptive in `p` (low count
//! below `LIN_INIT_PROBES_FULL_P`, full count at/above it; the
//! black-box path always uses the full count): a fixed 3-probe count
//! cost p=32 fits disproportionately on the panel while p>=64 already
//! passed with margin, so the extra defence-in-depth probes are kept
//! exactly where their relative cost is small (see `constants`).
//!
//! Links and inverses (clipping only where the inverse is bounded):
//! * identity: `z = v`
//! * tanh: `z = atanh(clamp(v, -0.999, 0.999))`
//! * sin: `z = asin(clamp(v, -1, 1))`
//! * exp: `z = ln(v)`, requiring every probed/data value `> 0`
//! * sigmoid: `z = logit(clamp(v, 0.001, 0.999))`
//!
//! The candidate is `argmin ||A theta - (g^{-1}(y) - z0)||` (rows weighted
//! by the fit weights when present). For `p < 16` it is solved by normal
//! equations with a Cholesky pivot guard (cheap there); for `p >= 16` by
//! matrix-free CGLS (conjugate gradient on the normal equations, `A*v` /
//! `A^T*v` through the stored `A`, `O(k m p)` instead of the `O(m p^2)`
//! Gram formation), falling back to that Cholesky path — and in turn to a
//! truncated SVD (nalgebra, singular values below `1e-12 * smax` dropped)
//! when the Gram matrix is not safely positive definite — whenever CGLS
//! fails to converge or returns non-finite values. The driver additionally
//! clamps the candidate into any bound box and accepts it only when its
//! (weighted) loss is finite, strictly below the start it replaces, and
//! at most `LIN_INIT_ACCEPT_RATIO` times that start's loss.
//!
//! Everything is deterministic: fixed probes and a fixed-seed pseudo-random
//! stream. Cost is two `f` evaluations (`0` and one probe) plus up to
//! two further probe evaluations where the adaptive count is full
//! (see [`affinity_probe_count`]), one Jacobian evaluation, and one
//! least-squares solve (`O(m p^2 + p^3)` Cholesky for `p < 16`, `O(k m p)`
//! CGLS for `p >= 16`), charged against the fit budget by the caller.

use nalgebra::{Cholesky, DMatrix, DVector};

use crate::problem::Problem;
use crate::tape::{Bin, Op, Program, Un};

/// Relative affinity tolerance at each pseudo-random probe point.
/// Genuine link-affine residuals measured on the coupled designs are
/// ~1e-16 (tanh: 2.7e-16 at p=32 through the real tapes), so 1e-10
/// keeps six orders of margin below the old 1e-8 while still rejecting
/// every non-affine link measured (>= 5e-3 on the coupled designs).
const AFFINITY_TOL: f64 = 1e-10;
/// Affinity-probe counts (see `affinity_probe_count`): the full count
/// at/above `LIN_INIT_PROBES_FULL_P` parameters (and always on the
/// legacy black-box path), the low count below it on the gated path.
const AFFINITY_PROBES_FULL: usize = crate::constants::LIN_INIT_PROBES_FULL;
const AFFINITY_PROBES_LOW: usize = crate::constants::LIN_INIT_PROBES_LOW;

/// Number of sequential pseudo-random affinity probes for this call.
/// Driver (structurally gated) fits use the low count below
/// `LIN_INIT_PROBES_FULL_P` and the full count at/above it — the
/// structural gate has already rejected every non-link-shaped program
/// before any probe is spent, so extra probes within the gated path
/// are defence in depth whose fixed cost fell disproportionately on
/// p=32 fits (see `constants`). The black-box `Any` path has no
/// structural gate, so it keeps the full count at every `p`.
fn affinity_probe_count(p: usize, gate: LinkGate) -> usize {
    match gate {
        LinkGate::Any | LinkGate::NoLink => AFFINITY_PROBES_FULL,
        LinkGate::Only(_) if p >= crate::constants::LIN_INIT_PROBES_FULL_P => AFFINITY_PROBES_FULL,
        LinkGate::Only(_) => AFFINITY_PROBES_LOW,
    }
}
/// Truncated-SVD rank threshold, relative to the largest singular value.
const SVD_RANK_REL: f64 = 1e-12;
/// Cholesky pivot guard: fall back to SVD when the squared ratio of the
/// smallest to largest Cholesky diagonal (a condition proxy for the Gram
/// matrix) drops below this.
const PIVOT_RATIO_SQ_MIN: f64 = 1e-12;
/// Fixed seed for the pseudo-random affinity probe (nonzero xorshift state).
const PROBE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// Smallest `p` solved by CGLS (see `solve_ls_cgls`); below it the Gram +
/// Cholesky path is used. Measured crossover on the coupled_tanh cos
/// design at `m = 4p` (`cglsbench`): CGLS loses at `p = 8` (0.0008 vs
/// 0.0005 ms), wins from `p = 16` (0.0021 vs 0.0024 ms), is ~2x faster at
/// `p = 32` (0.0074 vs 0.0151 ms) and 5.5x faster by `p = 99` (0.07 vs
/// 0.39 ms). The threshold sits at the measured crossover and matches the
/// driver's `LIN_INIT_MIN_P` gate, so no in-class fit pays the small-p
/// CGLS overhead.
const CGLS_MIN_P: usize = 16;
/// CGLS stopping tolerance: relative normal-equations residual
/// `||A^T (b - A theta)|| / ||A^T b||`.
const CGLS_TOL_REL: f64 = 1e-12;
/// CGLS iteration cap is `min(4p, CGLS_MAX_ITER_CAP)`.
const CGLS_MAX_ITER_CAP: usize = 200;
/// Stagnation: an iteration improving the normal residual by less than
/// `1 - CGLS_STAGNATION_RATIO` counts as stagnant; this many consecutive
/// stagnant iterations abort to the Cholesky/SVD fallback.
const CGLS_STAGNATION_RATIO: f64 = 0.999;
const CGLS_STAGNATION_LIMIT: usize = 8;

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Link {
    Identity,
    Tanh,
    Sin,
    Exp,
    Sigmoid,
}

/// Which links a caller permits the probe to try. `Any` is the legacy
/// black-box behaviour of [`linearised_start`] (no program available);
/// the driver uses [`structural_gate`] on the compiled `f` program and
/// passes `Only(..)`/`NoLink`, so a model whose output register is not
/// literally a link of an affine argument never produces a candidate.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkGate {
    Any,
    NoLink,
    Only(Link),
}

fn unary_link(u: Un) -> Option<Link> {
    match u {
        Un::Tanh => Some(Link::Tanh),
        Un::Sin => Some(Link::Sin),
        Un::Exp => Some(Link::Exp),
        _ => None,
    }
}

/// `(link, arg)` if register `r` is `Un(link, arg)` or `Neg(Un(link, arg))`.
fn link_arg(prog: &Program, r: u32) -> Option<(Link, u32)> {
    match prog.ops[r as usize] {
        Op::Un(Un::Neg, inner) => match prog.ops[inner as usize] {
            Op::Un(u, a) => unary_link(u).map(|link| (link, a)),
            _ => None,
        },
        Op::Un(u, a) => unary_link(u).map(|link| (link, a)),
        _ => None,
    }
}

fn const_value(prog: &Program, r: u32) -> Option<f64> {
    match prog.ops.get(r as usize) {
        Some(Op::Const(c)) => Some(*c),
        _ => None,
    }
}

fn is_one(prog: &Program, r: u32) -> bool {
    const_value(prog, r) == Some(1.0)
}

/// If `den` is `1 + exp(arg)` (either operand order), the `exp` argument.
fn sigmoid_exp_arg(prog: &Program, den: u32) -> Option<u32> {
    let Op::Bin(Bin::Add, x, y) = prog.ops.get(den as usize)? else {
        return None;
    };
    for (one_side, exp_side) in [(x, y), (y, x)] {
        if is_one(prog, *one_side) {
            if let Op::Un(Un::Exp, arg) = prog.ops[*exp_side as usize] {
                return Some(arg);
            }
        }
    }
    None
}

/// Dependence class of a binary op from its operands' classes;
/// `pow_const` is the exponent operand's constant value (only `Bin::Pow`
/// reads it, so computing it eagerly for other ops is inert).
fn bin_state(b: Bin, sa: u8, sb: u8, pow_const: Option<f64>) -> u8 {
    const STATIC: u8 = 0;
    const AFFINE: u8 = 1;
    const OTHER: u8 = 2;
    match b {
        Bin::Add | Bin::Sub => match (sa, sb) {
            (OTHER, _) | (_, OTHER) => OTHER,
            (AFFINE, _) | (_, AFFINE) => AFFINE,
            _ => STATIC,
        },
        Bin::Mul | Bin::MulZ => match (sa, sb) {
            (STATIC, STATIC) => STATIC,
            (STATIC, AFFINE) | (AFFINE, STATIC) => AFFINE,
            _ => OTHER,
        },
        Bin::Div => match (sa, sb) {
            (STATIC, STATIC) => STATIC,
            (AFFINE, STATIC) => AFFINE,
            _ => OTHER,
        },
        Bin::Pow => match pow_const {
            Some(0.0) => STATIC,
            Some(1.0) if sa == AFFINE && sb == STATIC => AFFINE,
            _ if sa == STATIC && sb == STATIC => STATIC,
            _ => OTHER,
        },
        _ => {
            if sa == STATIC && sb == STATIC {
                STATIC
            } else {
                OTHER
            }
        }
    }
}

/// Per-register dependence class over the `f` program, in SSA order:
/// 0 = parameter-independent, 1 = affine in the parameters (at most
/// linear, with parameter-free coefficients), 2 = anything else.
/// `Add`/`Sub` of affine is affine; `Mul`/`MulZ`/`Div` keep affinity
/// only against a static operand; `Neg` preserves the class; `PowI`
/// only exponent 1 (0 collapses to static); every other unary/binary
/// op on a parameter-dependent operand is non-affine.
fn affine_states(prog: &Program) -> Vec<u8> {
    const STATIC: u8 = 0;
    const AFFINE: u8 = 1;
    const OTHER: u8 = 2;
    let mut st = vec![STATIC; prog.ops.len()];
    for (i, op) in prog.ops.iter().enumerate() {
        // Operands refer to earlier registers by construction; anything
        // else is treated as non-affine rather than trusted.
        let at = |r: u32| {
            if (r as usize) < i {
                st[r as usize]
            } else {
                OTHER
            }
        };
        st[i] = match *op {
            Op::Const(_) | Op::Var(_) => STATIC,
            Op::Param(_) => AFFINE,
            Op::Un(Un::Neg, a) => at(a),
            Op::Un(_, a) => {
                if at(a) == STATIC {
                    STATIC
                } else {
                    OTHER
                }
            }
            Op::PowI(a, n) => match (at(a), n) {
                (_, 0) => STATIC,
                (STATIC, _) => STATIC,
                (AFFINE, 1) => AFFINE,
                _ => OTHER,
            },
            Op::Bin(b, a, c) => {
                let (sa, sb) = (at(a), at(c));
                bin_state(b, sa, sb, const_value(prog, c))
            }
        };
    }
    st
}

/// Structural link gate from the compiled `f` program (the driver's
/// primary hardening; see the module docs for the measured false
/// accept it prevents). Returns `Only(link)` when the single output
/// register is literally a link applied to an affine-in-parameters
/// argument — `Un(Tanh|Sin|Exp, arg)`, its negation, the sigmoid
/// composite `1/(1+exp(arg))` (or `(1+exp(arg))^-1`), or a wholly
/// affine program (`Identity`) — and `NoLink` otherwise (including
/// row-wise/multi-output programs). `#[doc(hidden)]` `pub` so the
/// driver and the `linprobe` bench bin can use it.
#[doc(hidden)]
pub fn structural_gate(prog: &Program) -> LinkGate {
    if prog.outputs.len() != 1 {
        return LinkGate::NoLink;
    }
    let [out] = prog.outputs[0].as_slice() else {
        return LinkGate::NoLink;
    };
    let Some(&out_op) = prog.ops.get(*out as usize) else {
        return LinkGate::NoLink;
    };
    let states = affine_states(prog);
    let affine = |r: u32| states.get(r as usize).copied() == Some(1);
    if let Some((link, arg)) = link_arg(prog, *out) {
        return if affine(arg) {
            LinkGate::Only(link)
        } else {
            LinkGate::NoLink
        };
    }
    let sigmoid_arg = match out_op {
        Op::Bin(Bin::Div, num, den) if is_one(prog, num) => sigmoid_exp_arg(prog, den),
        Op::PowI(den, -1) => sigmoid_exp_arg(prog, den),
        _ => None,
    };
    if let Some(arg) = sigmoid_arg {
        return if affine(arg) {
            LinkGate::Only(Link::Sigmoid)
        } else {
            LinkGate::NoLink
        };
    }
    if affine(*out) {
        LinkGate::Only(Link::Identity)
    } else {
        LinkGate::NoLink
    }
}

/// Candidate links in trial order. Identity first: an exactly affine model
/// is the degenerate case and needs no clipping; for a genuinely coupled
/// `g(D theta)` model its affinity residual is O(nonlinearity), far above
/// the tolerance, so it cannot shadow the real link.
const LINKS: [Link; 5] = [
    Link::Identity,
    Link::Tanh,
    Link::Sin,
    Link::Exp,
    Link::Sigmoid,
];

/// `g^{-1}(v)` for one element; `None` outside the link's domain.
fn invert(link: Link, v: f64) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    let z = match link {
        Link::Identity => v,
        Link::Tanh => v.clamp(-0.999, 0.999).atanh(),
        Link::Sin => v.clamp(-1.0, 1.0).asin(),
        Link::Exp => {
            if v <= 0.0 {
                return None;
            }
            v.ln()
        }
        Link::Sigmoid => {
            let c = v.clamp(0.001, 0.999);
            (c / (1.0 - c)).ln()
        }
    };
    z.is_finite().then_some(z)
}

/// `g'(z)` at a link-space point `z` (from `invert`): the row scale between
/// the Jacobian at `0` and the design `A` for link-affine models.
fn link_deriv(link: Link, z: f64) -> f64 {
    match link {
        Link::Identity => 1.0,
        Link::Tanh => {
            let t = z.tanh();
            1.0 - t * t
        }
        Link::Sin => z.cos(),
        Link::Exp => z.exp(),
        Link::Sigmoid => {
            let s = 1.0 / (1.0 + (-z).exp());
            s * (1.0 - s)
        }
    }
}

/// Deterministic xorshift64* stream mapped to `[0, 1)` (the generator shape
/// used by the exploration bench bins).
struct ProbeRng(u64);

impl ProbeRng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Raw model values at `theta` from the bound problem's residuals:
/// `residual = w*f - y_eff`, so `f = (residual + y_eff) / w` row-wise
/// (zero-weight rows are unobserved and returned as 0; callers skip them
/// via the dead-row mask derived from the same weights).
fn eval_model(prob: &mut Problem, theta: &[f64], w: Option<&[f64]>, dead: &[bool]) -> Vec<f64> {
    let mut out = vec![0.0; prob.m];
    prob.residual(theta, &mut out);
    for i in 0..prob.m {
        out[i] = if dead[i] {
            0.0
        } else {
            let wi = w.map_or(1.0, |w| w[i]);
            (out[i] + prob.y_eff[i]) / wi
        };
    }
    out
}

/// `invert_slice` with dead (zero-weight) rows pinned to 0 without
/// inverting them (their raw values are unobservable by construction).
fn invert_masked(link: Link, src: &[f64], dead: &[bool]) -> Option<Vec<f64>> {
    src.iter()
        .zip(dead)
        .map(|(&v, &d)| if d { Some(0.0) } else { invert(link, v) })
        .collect()
}

/// Least squares `a theta ~= b` (`a` already row-weighted by the caller):
/// normal equations + Cholesky when the Gram matrix passes the pivot
/// guard, truncated SVD otherwise. `None` on any failure/non-finite result.
/// This is the pre-CGLS path, kept for small `p` and as the fallback when
/// CGLS does not converge; `#[doc(hidden)]` `pub` so `cglsbench` can time
/// it against `solve_ls_cgls` directly.
#[doc(hidden)]
pub fn solve_ls_chol(a: &DMatrix<f64>, b: &[f64]) -> Option<Vec<f64>> {
    let p = a.ncols();
    if p == 0 || b.len() != a.nrows() {
        return None;
    }
    let bv = DVector::from_vec(b.to_vec());
    let gram = a.tr_mul(a);
    let rhs = a.tr_mul(&bv);
    if gram.iter().all(|v| v.is_finite()) && rhs.iter().all(|v| v.is_finite()) {
        if let Some(chol) = Cholesky::new(gram) {
            let l = chol.l();
            let (mut dmin, mut dmax) = (f64::INFINITY, 0.0f64);
            for j in 0..p {
                let d = l[(j, j)];
                dmin = dmin.min(d);
                dmax = dmax.max(d);
            }
            let pivot_ok =
                dmax > 0.0 && dmin > 0.0 && (dmin / dmax) * (dmin / dmax) >= PIVOT_RATIO_SQ_MIN;
            if pivot_ok {
                let theta: Vec<f64> = chol.solve(&rhs).iter().copied().collect();
                if theta.iter().all(|v| v.is_finite()) {
                    return Some(theta);
                }
            }
        }
    }
    // Truncated-SVD fallback (rank-deficient or ill-conditioned Gram).
    let svd = a.clone().svd(true, true);
    let smax = svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
    if !smax.is_finite() || smax <= 0.0 {
        return None;
    }
    let theta: Vec<f64> = svd
        .solve(&bv, smax * SVD_RANK_REL)
        .ok()?
        .iter()
        .copied()
        .collect();
    theta.iter().all(|v| v.is_finite()).then_some(theta)
}

/// Converged CGLS result: the solution plus the diagnostics `cglsbench`
/// reports (iterations taken, final relative normal-equations residual).
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct CglsOutcome {
    pub theta: Vec<f64>,
    pub iterations: usize,
    pub rel_normal_residual: f64,
}

/// `out = a x` (column-major `a`, the `DMatrix` storage: column `j` is the
/// contiguous slice `s[j*m..(j+1)*m]`).
fn gemv(a: &DMatrix<f64>, x: &[f64], out: &mut [f64]) {
    let m = a.nrows();
    let s = a.as_slice();
    out.fill(0.0);
    for (j, &xj) in x.iter().enumerate() {
        if xj == 0.0 {
            continue;
        }
        let col = &s[j * m..(j + 1) * m];
        for i in 0..m {
            out[i] += col[i] * xj;
        }
    }
}

/// `out = a^T r` (column-major `a`). Four accumulators per dot: a single
/// floating-point reduction chain is latency-bound (measured in
/// `cglsbench`); the reassociation error is comparable to the sequential
/// sum's and the normal residual is recomputed from the true residual
/// every iteration regardless.
fn gemv_tr(a: &DMatrix<f64>, r: &[f64], out: &mut [f64]) {
    let m = a.nrows();
    let s = a.as_slice();
    for (j, o) in out.iter_mut().enumerate() {
        let col = &s[j * m..(j + 1) * m];
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (cols, col_rem) = col.as_chunks::<4>();
        let (rs, r_rem) = r.as_chunks::<4>();
        for (c, v) in cols.iter().zip(rs) {
            a0 += c[0] * v[0];
            a1 += c[1] * v[1];
            a2 += c[2] * v[2];
            a3 += c[3] * v[3];
        }
        let mut tail = (a0 + a1) + (a2 + a3);
        for (&av, &rv) in col_rem.iter().zip(r_rem) {
            tail += av * rv;
        }
        *o = tail;
    }
}

fn norm_sq(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum()
}

/// Matrix-free CGLS for `min ||a theta - b||`: conjugate gradient on the
/// normal equations starting at `theta = 0`, using only `gemv`/`gemv_tr`
/// through the stored `a` (never forming `a^T a`). The normal residual
/// `s = a^T (b - a theta)` is recomputed from the true residual every
/// iteration (same `O(m p)` cost as the recurrence, better behaved in
/// floating point). Stops when `||s|| / ||a^T b|| <= CGLS_TOL_REL`, after
/// `min(4p, 200)` iterations, or early on stagnation (normal-residual
/// improvement below 0.1% for `CGLS_STAGNATION_LIMIT` consecutive
/// iterations). `None` — signalling the Cholesky/SVD fallback in
/// `solve_ls` — on non-convergence, stagnation, a zero/non-finite search
/// direction, or any non-finite iterate. `#[doc(hidden)]` `pub` so
/// `cglsbench` can time it against `solve_ls_chol` directly.
#[doc(hidden)]
// One CG loop whose iterations share theta/residual/direction state.
#[allow(clippy::too_many_lines)]
pub fn solve_ls_cgls(a: &DMatrix<f64>, b: &[f64]) -> Option<CglsOutcome> {
    let (m, p) = (a.nrows(), a.ncols());
    if p == 0 || b.len() != m {
        return None;
    }
    // No up-front finiteness scan of `a`/`b` (that would cost a matvec):
    // non-finite inputs surface as non-finite `gamma`/`qq`/`alpha` below
    // and abort to the fallback.
    let mut theta = vec![0.0; p];
    let mut r = b.to_vec();
    let mut s = vec![0.0; p];
    gemv_tr(a, &r, &mut s);
    let mut gamma = norm_sq(&s);
    if !gamma.is_finite() {
        return None;
    }
    if gamma == 0.0 {
        return Some(CglsOutcome {
            theta,
            iterations: 0,
            rel_normal_residual: 0.0,
        });
    }
    let s0_norm = gamma.sqrt();
    let mut dir = s.clone();
    let mut q = vec![0.0; m];
    let mut s_new = vec![0.0; p];
    let mut prev_norm = s0_norm;
    let mut stagnant = 0usize;
    let max_iter = (4 * p).min(CGLS_MAX_ITER_CAP);
    for iter in 1..=max_iter {
        gemv(a, &dir, &mut q);
        let qq = norm_sq(&q);
        if !qq.is_finite() || qq == 0.0 {
            return None;
        }
        let alpha = gamma / qq;
        if !alpha.is_finite() {
            return None;
        }
        for j in 0..p {
            theta[j] += alpha * dir[j];
        }
        for i in 0..m {
            r[i] -= alpha * q[i];
        }
        if theta.iter().any(|v| !v.is_finite()) || r.iter().any(|v| !v.is_finite()) {
            return None;
        }
        gemv_tr(a, &r, &mut s_new);
        let gamma_new = norm_sq(&s_new);
        if !gamma_new.is_finite() {
            return None;
        }
        let norm_new = gamma_new.sqrt();
        let rel = norm_new / s0_norm;
        if rel <= CGLS_TOL_REL {
            return Some(CglsOutcome {
                theta,
                iterations: iter,
                rel_normal_residual: rel,
            });
        }
        if norm_new > CGLS_STAGNATION_RATIO * prev_norm {
            stagnant += 1;
            if stagnant >= CGLS_STAGNATION_LIMIT {
                return None;
            }
        } else {
            stagnant = 0;
        }
        let beta = gamma_new / gamma;
        if !beta.is_finite() {
            return None;
        }
        for j in 0..p {
            dir[j] = s_new[j] + beta * dir[j];
        }
        if dir.iter().any(|v| !v.is_finite()) {
            return None;
        }
        std::mem::swap(&mut s, &mut s_new);
        gamma = gamma_new;
        prev_norm = norm_new;
    }
    None
}

/// Least squares dispatcher: CGLS for `p >= CGLS_MIN_P` (its `O(k m p)`
/// beats the `O(m p^2)` Gram formation there), the unchanged
/// Cholesky/SVD path (`solve_ls_chol`) for smaller `p` and whenever CGLS
/// fails to converge or returns non-finite values.
fn solve_ls(a: &DMatrix<f64>, b: &[f64]) -> Option<Vec<f64>> {
    if a.ncols() >= CGLS_MIN_P {
        if let Some(out) = solve_ls_cgls(a, b) {
            return Some(out.theta);
        }
    }
    solve_ls_chol(a, b)
}

/// Candidate start from the black-box linearisation, or `None` when no link
/// passes the affinity check (the caller then keeps its own start).
/// Probes go through the already-bound fitting problem itself (one tape
/// bind total); `y`/`w` are the raw targets/weights (the caller retains
/// them before moving the data into the problem). Rows with weight 0 are
/// unobserved: excluded from the affinity check and zeroed in the solve.
///
/// Legacy black-box entry point (no structural information available
/// from a bound [`Problem`] alone, so every link is tried subject to
/// the multi-probe affinity check and the degenerate-design guard).
/// The driver does NOT use this entry point: it calls
/// [`linearised_start_gated`] with [`structural_gate`] of the compiled
/// `f` program, which is what makes a false accept on a non-link-affine
/// model (the measured `sin_mixture` p=32 sigmoid collapse, where every
/// probe residual is exactly 0.0) impossible on the fit path.
pub fn linearised_start(prob: &mut Problem, y: &[f64], w: Option<&[f64]>) -> Option<Vec<f64>> {
    linearised_start_gated(prob, y, w, LinkGate::Any)
}

/// Design `A[:, j] = J[:, j] / g'(z0)` row-wise from the Jacobian at 0.
/// `None` on a non-finite/zero derivative, a non-finite entry, or a
/// zero/non-finite squared norm: a degenerate (zero-norm) design makes
/// the affinity residual meaningless (see the caller).
fn design_from_jacobian(link: Link, z0: &[f64], jac0: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let (m, p) = (jac0.nrows(), jac0.ncols());
    let mut a = DMatrix::<f64>::zeros(m, p);
    let mut a_norm_sq = 0.0f64;
    for i in 0..m {
        let gp = link_deriv(link, z0[i]);
        if !gp.is_finite() || gp == 0.0 {
            return None;
        }
        for j in 0..p {
            let v = jac0[(i, j)] / gp;
            if !v.is_finite() {
                return None;
            }
            a[(i, j)] = v;
            a_norm_sq += v * v;
        }
    }
    if !a_norm_sq.is_finite() || a_norm_sq == 0.0 {
        return None;
    }
    Some(a)
}

/// Whether `z(theta) = z0 + A theta` reproduces every probe's inverted
/// link values to [`AFFINITY_TOL`] (unweighted; dead rows skipped).
fn probes_affine(
    link: Link,
    probes: &[(Vec<f64>, Vec<f64>)],
    a: &DMatrix<f64>,
    z0: &[f64],
    dead: &[bool],
) -> bool {
    let (m, p) = (a.nrows(), a.ncols());
    for (theta_probe, f_probe) in probes {
        let Some(z_probe) = invert_masked(link, f_probe, dead) else {
            return false;
        };
        let (mut diff_sq, mut norm_sq) = (0.0f64, 0.0f64);
        for i in 0..m {
            if dead[i] {
                continue;
            }
            let pred: f64 = (0..p).map(|j| a[(i, j)] * theta_probe[j]).sum::<f64>() + z0[i];
            let d = z_probe[i] - pred;
            diff_sq += d * d;
            norm_sq += z_probe[i] * z_probe[i];
        }
        if !diff_sq.is_finite() || diff_sq.sqrt() / (1.0 + norm_sq.sqrt()) >= AFFINITY_TOL {
            return false;
        }
    }
    true
}

/// Divide the weighted Jacobian rows back to raw rows (dead rows stay 0).
fn unweight_jacobian_rows(jac0: &mut DMatrix<f64>, w: &[f64], dead: &[bool]) {
    let (m, p) = (jac0.nrows(), jac0.ncols());
    for i in 0..m {
        if !dead[i] {
            for j in 0..p {
                jac0[(i, j)] /= w[i];
            }
        }
    }
}

/// Scale the design rows and right-hand side by the fit weights.
fn weight_design_and_rhs(a: &mut DMatrix<f64>, b: &mut [f64], w: &[f64]) {
    let (m, p) = (a.nrows(), a.ncols());
    for i in 0..m {
        for j in 0..p {
            a[(i, j)] *= w[i];
        }
        b[i] *= w[i];
    }
}

/// [`linearised_start`] restricted to a [`LinkGate`]: `NoLink` returns
/// `None` without spending any probe evaluations, `Only(link)` tries
/// only that link, `Any` tries all links in the legacy order. The
/// affinity check (every probe from [`affinity_probe_count`] below
/// [`AFFINITY_TOL`]) and the zero-norm design guard apply in every case.
/// A purely linear problem (no nonlinear parameters) also returns `None`
/// before any probe: the fit routes it to one exact linear solve whose
/// result does not depend on the start, and the structural gate would
/// pass it as `Only(Identity)` — probing only re-derives that solve at
/// extra cost (measured 3.62x slower on purely linear PSTR problems).
/// The driver applies the same skip earlier (`lin_init_eligible`); this
/// is the same guard for direct callers.
#[doc(hidden)]
pub fn linearised_start_gated(
    prob: &mut Problem,
    y: &[f64],
    w: Option<&[f64]>,
    gate: LinkGate,
) -> Option<Vec<f64>> {
    if gate == LinkGate::NoLink {
        return None;
    }
    let (p, m) = (prob.p, prob.m);
    if p == 0 || m == 0 || y.len() != m || prob.nonlin.is_empty() {
        return None;
    }
    let weights = w.filter(|w| w.len() == m && w.iter().all(|v| v.is_finite()));
    let dead: Vec<bool> = weights.map_or_else(
        || vec![false; m],
        |w| w.iter().map(|&wi| wi == 0.0).collect(),
    );

    let zero = vec![0.0; p];
    let f0 = eval_model(prob, &zero, weights, &dead);
    let mut jac0 = DMatrix::<f64>::zeros(m, p);
    prob.jacobian(&zero, &mut jac0);
    // Unweight Jacobian rows (weighted tape output), dead rows stay 0.
    if let Some(w) = weights {
        unweight_jacobian_rows(&mut jac0, w, &dead);
    }
    // Sequential probes from one RNG stream (probe 0 is the historical
    // single probe; the count is adaptive in `p` on the gated path,
    // see `affinity_probe_count`). NOTE: multi-probe alone would not
    // have caught the measured sin_mixture sigmoid false accept
    // (probes 1-2 also score exactly 0.0 there) — it is defence in
    // depth under the structural gate and the degenerate-design
    // guard, not the primary defence.
    let mut rng = ProbeRng(PROBE_SEED);
    let probes: Vec<(Vec<f64>, Vec<f64>)> = (0..affinity_probe_count(p, gate))
        .map(|_| {
            let theta: Vec<f64> = (0..p).map(|_| 2.0 * rng.unit() - 1.0).collect();
            let f = eval_model(prob, &theta, weights, &dead);
            (theta, f)
        })
        .collect();

    for link in LINKS {
        if let LinkGate::Only(only) = gate {
            if link != only {
                continue;
            }
        }
        let Some(z0) = invert_masked(link, &f0, &dead) else {
            continue;
        };
        // Design from the Jacobian at 0 (degenerate zero/non-finite
        // designs are rejected inside: with A=0 the affinity residual is
        // meaningless, the measured sin_mixture false accept).
        let Some(mut a) = design_from_jacobian(link, &z0, &jac0) else {
            continue;
        };
        // Affinity at every pseudo-random probe (unweighted, raw link
        // space; zero-weight rows skipped — they constrain nothing).
        if !probes_affine(link, &probes, &a, &z0, &dead) {
            continue;
        }
        let Some(z_data) = invert_masked(link, y, &dead) else {
            continue;
        };
        let mut b: Vec<f64> = z_data.iter().zip(&z0).map(|(&zd, &z)| zd - z).collect();
        if let Some(w) = weights {
            weight_design_and_rhs(&mut a, &mut b, w);
        }
        if let Some(theta) = solve_ls(&a, &b) {
            return Some(theta);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{compile, Data, FitOptions};
    use crate::expr::Compiled;

    fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n)
            .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
            .collect()
    }

    /// `link(sum_k t_k cos(k pi x) / sqrt(p))` with the bin-suite spacing.
    fn coupled(link: &str, truth: &[f64]) -> (Compiled, Vec<f64>, Vec<f64>) {
        let p = truth.len();
        let m = 64usize.max(4 * p);
        let x = linspace(m, 0.0, 1.0);
        let pi = std::f64::consts::PI;
        let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
        let terms: Vec<String> = (0..p)
            .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
            .collect();
        let inner = format!("({})/{:.17e}", terms.join("+"), (p as f64).sqrt());
        let expr = match link {
            "sigmoid" => format!("1/(1+exp(-{inner}))"),
            _ => format!("{link}({inner})"),
        };
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let z: f64 = (0..p)
                    .map(|k| truth[k] * (pi * k as f64 * xi).cos() / (p as f64).sqrt())
                    .sum();
                match link {
                    "tanh" => z.tanh(),
                    "sin" => z.sin(),
                    "exp" => z.exp(),
                    _ => 1.0 / (1.0 + (-z).exp()),
                }
            })
            .collect();
        let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
        (model, x, y)
    }

    fn candidate(model: &Compiled, x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
        let mut prob = Problem::new(model, vec![x.to_vec()], y.to_vec(), None).unwrap();
        // The driver path: structural gate from the compiled f program.
        linearised_start_gated(&mut prob, y, None, structural_gate(&model.f))
    }

    fn max_err(got: &[f64], want: &[f64]) -> f64 {
        got.iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f64, f64::max)
    }

    #[test]
    fn coupled_tanh_candidate_recovers_theta() {
        // tanh(D theta) with known theta: atanh inverts it exactly (no row
        // saturates past the 0.999 clip here), so the probe candidate must
        // land on the truth to ~1e-6 before any LM polish.
        let truth = [0.4, -1.1, 0.9, 0.2, -0.6];
        let (model, x, y) = coupled("tanh", &truth);
        let cand = candidate(&model, &x, &y).expect("tanh link passes affinity");
        assert!(max_err(&cand, &truth) < 1e-6, "cand {cand:?} vs {truth:?}");

        // End-to-end through the driver from a far start: the accepted
        // candidate converges essentially immediately.
        let r = model
            .fit(
                Data {
                    x: vec![x],
                    y,
                    w: None,
                    p0: Some(vec![1.5; truth.len()]),
                },
                &FitOptions {
                    budget_ms: 1000.0,
                    linear_init: true,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        assert!(max_err(&r.params, &truth) < 1e-6, "{r:?}");
    }

    #[test]
    fn sin_exp_and_sigmoid_candidates_recover_theta() {
        // Same static design under the other links: sin stays on the
        // principal branch at this truth scale, exp/sigmoid are exact.
        for (link, truth) in [
            ("sin", &[0.4, -1.1, 0.9, 0.2, -0.6][..]),
            ("exp", &[0.4, -1.1, 0.9, 0.2, -0.6][..]),
            ("sigmoid", &[0.4, -1.1, 0.9, 0.2, -0.6][..]),
        ] {
            let (model, x, y) = coupled(link, truth);
            let cand = candidate(&model, &x, &y)
                .unwrap_or_else(|| panic!("{link} link must pass affinity"));
            assert!(
                max_err(&cand, truth) < 1e-6,
                "{link}: {cand:?} vs {truth:?}"
            );
        }
    }

    #[test]
    fn weighted_candidate_recovers_theta() {
        // Weights (including one zero-weight row) must unweight cleanly:
        // residuals/Jacobian rows are divided back, dead rows excluded,
        // and exact data still gives the exact candidate.
        let truth = [0.4, -1.1, 0.9, 0.2, -0.6];
        let (model, x, y) = coupled("tanh", &truth);
        let w: Vec<f64> = (0..y.len())
            .map(|i| {
                if i == 7 {
                    0.0
                } else {
                    0.5 + (i % 5) as f64 * 0.31
                }
            })
            .collect();
        let mut prob = Problem::new(&model, vec![x], y.clone(), Some(w.clone())).unwrap();
        let cand = linearised_start_gated(&mut prob, &y, Some(&w), structural_gate(&model.f))
            .expect("weighted tanh candidate");
        assert!(max_err(&cand, &truth) < 1e-6, "cand {cand:?} vs {truth:?}");
    }

    // Long single multivariate case (setup, candidate, end-to-end fit).
    #[allow(clippy::too_many_lines)]
    #[test]
    fn multivariate_tanh_candidate_recovers_theta() {
        // p=16 (>= LIN_INIT_MIN_P) with three variable columns: the probe
        // must recover theta through Problem::residual/jacobian on all
        // columns (no single-column assumption), and the driver with
        // linear_init on must accept it end-to-end from a far start.
        let p = 16usize;
        let m = 128usize;
        let triples: Vec<(f64, f64, f64)> = (0..p)
            .map(|k| {
                (
                    (k % 4 + 1) as f64,
                    ((k / 4) % 3 + 1) as f64,
                    ((k / 12) % 2 + 1) as f64,
                )
            })
            .collect();
        let mut rng = ProbeRng(0xC0FF_EE12_3456_789A);
        let cols: Vec<Vec<f64>> = (0..3)
            .map(|_| (0..m).map(|_| rng.unit()).collect())
            .collect();
        let truth: Vec<f64> = (0..p).map(|_| 1.6 * rng.unit() - 0.8).collect();
        let sqrtp = (p as f64).sqrt();
        let terms: Vec<String> = (0..p)
            .map(|k| {
                let (a, b, c) = triples[k];
                format!("t{k}*cos({a:.17e}*x+{b:.17e}*y+{c:.17e}*z)")
            })
            .collect();
        let expr = format!("tanh(({}) / {sqrtp:.17e})", terms.join("+"));
        let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
        let y: Vec<f64> = (0..m)
            .map(|i| {
                let z: f64 = (0..p)
                    .map(|k| {
                        let (a, b, c) = triples[k];
                        truth[k] * (a * cols[0][i] + b * cols[1][i] + c * cols[2][i]).cos()
                    })
                    .sum::<f64>()
                    / sqrtp;
                z.tanh()
            })
            .collect();
        let model = compile(
            &expr,
            &["x".to_string(), "y".to_string(), "z".to_string()],
            Some(&names),
        )
        .unwrap();
        let mut prob = Problem::new(&model, cols.clone(), y.clone(), None).unwrap();
        let cand = linearised_start_gated(&mut prob, &y, None, structural_gate(&model.f))
            .expect("multivariate tanh link passes affinity");
        assert!(max_err(&cand, &truth) < 1e-6, "cand {cand:?} vs {truth:?}");

        let r = model
            .fit(
                Data {
                    x: cols,
                    y,
                    w: None,
                    p0: Some(vec![1.5; p]),
                },
                &FitOptions {
                    budget_ms: 1000.0,
                    linear_init: true,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        assert!(max_err(&r.params, &truth) < 1e-6, "{r:?}");
    }

    #[test]
    fn non_affine_model_is_rejected() {
        // Damped oscillation: exp(-a x) sin(b x) + c is not g(affine) for
        // any candidate link, so every affinity check must fail and the
        // caller keeps its start (verified end-to-end below).
        let model = compile("exp(-a*x)*sin(b*x)+c", &["x".to_string()], None).unwrap();
        let x = linspace(200, 0.0, 10.0);
        let truth = [0.8, 2.3, 0.4];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| (-truth[0] * xi).exp() * (truth[1] * xi).sin() + truth[2])
            .collect();
        assert!(candidate(&model, &x, &y).is_none());

        let r = model
            .fit(
                Data {
                    x: vec![x],
                    y,
                    w: None,
                    p0: Some(vec![0.5, 1.5, 0.0]),
                },
                &FitOptions {
                    budget_ms: 1000.0,
                    linear_init: true,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        assert!(max_err(&r.params, &truth) < 1e-6, "{r:?}");
    }

    #[test]
    fn cgls_candidate_recovers_large_coupled_tanh() {
        // p=64 >= CGLS_MIN_P: the candidate solve takes the CGLS branch
        // of `solve_ls`, and must still land on the truth to ~1e-6.
        let p = 64usize;
        let truth: Vec<f64> = (0..p)
            .map(|k| ((k % 5) as f64 - 2.0) * 0.4 + if k % 3 == 0 { 0.15 } else { -0.05 })
            .collect();
        let (model, x, y) = coupled("tanh", &truth);
        let cand = candidate(&model, &x, &y).expect("tanh link passes affinity at p=64");
        assert!(max_err(&cand, &truth) < 1e-6, "cand max err vs truth");
    }

    #[test]
    fn cgls_helper_matches_cholesky_on_cos_design() {
        // Direct LS check at p=40 (> threshold): CGLS converges within the
        // iteration cap/ tolerance and agrees with the Cholesky path and
        // with the known solution of the noiseless system.
        let p = 40usize;
        let m = 4 * p;
        let x = linspace(m, 0.0, 1.0);
        let pi = std::f64::consts::PI;
        let sqrtp = (p as f64).sqrt();
        let a = DMatrix::<f64>::from_fn(m, p, |i, k| (pi * k as f64 * x[i]).cos() / sqrtp);
        let truth: Vec<f64> = (0..p).map(|k| ((k % 7) as f64 - 3.0) * 0.3).collect();
        let b: Vec<f64> = (0..m)
            .map(|i| (0..p).map(|k| a[(i, k)] * truth[k]).sum())
            .collect();
        let out = solve_ls_cgls(&a, &b).expect("CGLS converges on the cos design");
        assert!(
            out.iterations <= (4 * p).min(CGLS_MAX_ITER_CAP),
            "iters {}",
            out.iterations
        );
        assert!(
            out.rel_normal_residual <= CGLS_TOL_REL,
            "rel {}",
            out.rel_normal_residual
        );
        assert!(max_err(&out.theta, &truth) < 1e-8, "CGLS theta vs truth");
        let chol = solve_ls_chol(&a, &b).expect("Cholesky path solves");
        assert!(
            max_err(&out.theta, &chol) < 1e-8,
            "CGLS theta vs Cholesky theta"
        );
        let dispatched = solve_ls(&a, &b).expect("dispatcher solves");
        assert!(
            max_err(&dispatched, &truth) < 1e-8,
            "dispatched theta vs truth"
        );
    }

    #[test]
    fn dispatcher_uses_cgls_at_p16() {
        // p = CGLS_MIN_P is the first CGLS-dispatched size (the driver gate
        // `LIN_INIT_MIN_P` is also 16): the dispatched result must be the
        // CGLS result bit-for-bit and still recover the known solution.
        let p = CGLS_MIN_P;
        let m = 4 * p;
        let x = linspace(m, 0.0, 1.0);
        let pi = std::f64::consts::PI;
        let sqrtp = (p as f64).sqrt();
        let a = DMatrix::<f64>::from_fn(m, p, |i, k| (pi * k as f64 * x[i]).cos() / sqrtp);
        let truth: Vec<f64> = (0..p).map(|k| ((k % 7) as f64 - 3.0) * 0.3).collect();
        let b: Vec<f64> = (0..m)
            .map(|i| (0..p).map(|k| a[(i, k)] * truth[k]).sum())
            .collect();
        let dispatched = solve_ls(&a, &b).expect("dispatcher solves at p=16");
        let cgls = solve_ls_cgls(&a, &b).expect("CGLS converges at p=16");
        assert_eq!(
            dispatched, cgls.theta,
            "p=16 dispatch must take the CGLS branch"
        );
        assert!(
            max_err(&dispatched, &truth) < 1e-8,
            "dispatched theta vs truth at p=16"
        );
    }

    /// Suite-shape sin mixture (layout [a0..a15, b0..b15]) compiled model.
    fn sin_mixture_p32() -> Compiled {
        let k = 16usize;
        let names: Vec<String> = (0..k)
            .map(|i| format!("a{i}"))
            .chain((0..k).map(|i| format!("b{i}")))
            .collect();
        let terms: Vec<String> = (0..k).map(|i| format!("a{i}*sin(b{i}*x)")).collect();
        compile(&terms.join("+"), &["x".to_string()], Some(&names)).unwrap()
    }

    #[test]
    fn structural_gate_classifies_root_links() {
        // Literal link roots with affine arguments pass as their link.
        for (link, want) in [
            ("tanh", Link::Tanh),
            ("sin", Link::Sin),
            ("exp", Link::Exp),
            ("sigmoid", Link::Sigmoid),
        ] {
            let (model, _, _) = coupled(link, &[0.4, -1.1, 0.9, 0.2, -0.6]);
            assert_eq!(structural_gate(&model.f), LinkGate::Only(want), "{link}");
        }
        // Wholly affine program: identity.
        let affine = compile("a*x+b", &["x".to_string()], None).unwrap();
        assert_eq!(structural_gate(&affine.f), LinkGate::Only(Link::Identity));
        // Sum of sines (the measured false-accept shape): root is Add.
        assert_eq!(structural_gate(&sin_mixture_p32().f), LinkGate::NoLink);
        // Link root whose argument is not affine in the parameters.
        let nested = compile("tanh(a*sin(b*x))", &["x".to_string()], None).unwrap();
        assert_eq!(structural_gate(&nested.f), LinkGate::NoLink);
        // Damped oscillation: root Add of nonlinear terms.
        let damped = compile("exp(-a*x)*sin(b*x)+c", &["x".to_string()], None).unwrap();
        assert_eq!(structural_gate(&damped.f), LinkGate::NoLink);
    }

    #[test]
    fn probe_count_policy_is_adaptive() {
        // Gated driver path: low count below the full-probe threshold,
        // full count at/above it. Black-box `Any` (no structural gate)
        // always pays the full count; `NoLink` never probes at all.
        use crate::constants::{LIN_INIT_PROBES_FULL, LIN_INIT_PROBES_FULL_P, LIN_INIT_PROBES_LOW};
        assert_eq!(LIN_INIT_PROBES_FULL_P, 64);
        assert_eq!(LIN_INIT_PROBES_LOW, 1);
        assert_eq!(LIN_INIT_PROBES_FULL, 3);
        for p in [16usize, 32, 63] {
            assert_eq!(
                affinity_probe_count(p, LinkGate::Only(Link::Tanh)),
                LIN_INIT_PROBES_LOW,
                "p={p} gated must use the low probe count"
            );
        }
        for p in [64usize, 99] {
            assert_eq!(
                affinity_probe_count(p, LinkGate::Only(Link::Tanh)),
                LIN_INIT_PROBES_FULL,
                "p={p} gated must use the full probe count"
            );
        }
        for p in [16usize, 32, 99] {
            assert_eq!(
                affinity_probe_count(p, LinkGate::Any),
                LIN_INIT_PROBES_FULL,
                "p={p} black-box must always use the full probe count"
            );
        }
    }

    #[test]
    fn purely_linear_model_never_probes() {
        // p=16 purely linear polynomial: the structural gate passes it as
        // Identity, but the fit's linear route already solves it exactly
        // from any start, so no candidate may be produced (probing
        // measured 3.62x slower on purely linear PSTR problems).
        let p = 16usize;
        let names: Vec<String> = (0..p).map(|j| format!("t{j}")).collect();
        let expr = names
            .iter()
            .enumerate()
            .map(|(j, n)| {
                if j == 0 {
                    n.clone()
                } else {
                    format!("{n}*x^{j}")
                }
            })
            .collect::<Vec<_>>()
            .join(" + ");
        let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
        assert_eq!(model.linear.len(), p);
        assert_eq!(structural_gate(&model.f), LinkGate::Only(Link::Identity));
        let x = linspace(64, 0.0, 1.0);
        let y: Vec<f64> = x.iter().map(|&xi| 1.0 + 2.0 * xi - xi * xi).collect();
        let mut prob = Problem::new(&model, vec![x], y.clone(), None).unwrap();
        assert!(prob.nonlin.is_empty());
        assert!(
            linearised_start_gated(&mut prob, &y, None, structural_gate(&model.f)).is_none(),
            "purely linear gated probe must be skipped"
        );
        assert!(
            linearised_start(&mut prob, &y, None).is_none(),
            "purely linear black-box probe must be skipped"
        );
    }

    #[test]
    fn sin_mixture_p32_false_accept_is_rejected() {
        // Regression for the suite loss: on sin_mixture p=32 the black-box
        // sigmoid affinity residual is exactly 0.0 (J(0)=0 exactly, every
        // probe value <= 0.001 clamped to logit(0.001) = z0), the LS
        // candidate was the zero vector, and the old strict-loss guard
        // accepted it whenever loss(far) > loss(0) — 9 strict solves lost.
        // The structural gate (driver path) and the zero-norm design
        // guard (black-box path) must both reject, and the driver fit
        // from a far start must still solve strictly.
        let p = 32usize;
        let k = 16usize;
        let model = sin_mixture_p32();
        let m = 128usize;
        let x = linspace(m, 0.0, 1.0);
        let pi = std::f64::consts::PI;
        let mut truth: Vec<f64> = Vec::with_capacity(p);
        for i in 0..k {
            let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
            truth.push(sign * (0.55 + 0.06 * i as f64));
        }
        for i in 0..k {
            truth.push(1.0 + (4.0 * pi - 1.0) * (i as f64 + 0.5) / k as f64);
        }
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                (0..k)
                    .map(|i| truth[i] * (truth[k + i] * xi).sin())
                    .sum::<f64>()
            })
            .collect();
        let mut prob = Problem::new(&model, vec![x.clone()], y.clone(), None).unwrap();
        assert_eq!(structural_gate(&model.f), LinkGate::NoLink);
        assert!(
            linearised_start_gated(&mut prob, &y, None, structural_gate(&model.f)).is_none(),
            "structural gate must reject sin_mixture"
        );
        assert!(
            linearised_start(&mut prob, &y, None).is_none(),
            "zero-norm design guard must reject the J(0)=0 sigmoid collapse"
        );

        // Deterministic far start from the suite boxes.
        let mut rng = ProbeRng(0x51AB_3C9D_77E0_1234);
        let mut far: Vec<f64> = (0..k).map(|_| 3.0 * rng.unit() - 1.5).collect();
        far.extend((0..k).map(|_| 1.0 + (4.0 * pi - 1.0) * rng.unit()));
        let r = model
            .fit(
                Data {
                    x: vec![x],
                    y,
                    w: None,
                    p0: Some(far),
                },
                &FitOptions {
                    budget_ms: 1000.0,
                    linear_init: true,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        // Strict-loss solve is the suite criterion (the pre-hardening
        // zero-vector candidate stalled at loss = mean(y^2), ~O(1)).
        // Ordered parameter recovery is not asserted: this stratified
        // design has near-collinear columns and aliasing optima with
        // equally tiny loss.
        assert!(r.loss < 1e-20, "{r:?}");
    }
}
