//! Param-SIMD idea probe: vectorising across Jacobian outputs instead of rows.
//!
//! Question: the tape evaluator (`src/tape.rs`) vectorises ACROSS ROWS (one
//! value per observation, SIMD over m). For small m (20..128) the row vectors
//! are short (m=20 -> 10 NEON f64x2 iterations) while p is 3-4 and the
//! Jacobian has p+1 outputs sharing identical subexpressions per row. Would
//! packing the p+1 outputs into SIMD lanes (vectorise across the m*p output
//! block) beat the per-output row passes at small m?
//!
//! Two mechanisms must be separated before any layout can win:
//!   1. CSE sharing: if `exp(-b*x)` is already computed once per eval and
//!      reused by f, d/da and d/db, a transposed layout that "computes the
//!      shared subexpression once" saves exactly zero transcendental work.
//!   2. Loop overhead: at m=20 a per-op pass is ~10 vector iterations, so
//!      per-pass setup is a large share; one flat pass over (p+1)*m lanes
//!      amortises setup (but recomputes shared transcendentals per lane,
//!      unless it gathers them, which costs index arithmetic).
//!
//! This bin measures both. Layouts (hand-written fj computations, endpoint =
//! output slots, no output-copy pass except where labelled):
//!   perop   baseline: one explicit m-length pass per tape op (tape shape;
//!           fusion.rs established clean slices == split_at_mut tape loops),
//!           shared registers reused across outputs exactly as in the tape.
//!   fused   one m-length loop, shared subexpressions in registers, outputs
//!           written to separate columns. This is the sharing+fusion ceiling
//!           (round-3 `fuse-trivial` direction), NOT param-SIMD.
//!   flat    transposed/flat block layout: buffers of length N=(p+1)*m,
//!           x replicated block-wise at bind time (amortised like Bound's
//!           static hoisting), one pass per stage over N with per-lane
//!           coefficient arrays. Shared transcendentals are RECOMPUTED per
//!           output lane (W x work) - the honest cost of "same op, all
//!           outputs at once" when the op is not actually shared per lane.
//!   flatg   flat-gather: shared transcendentals computed once over m, then
//!           one flat pass over N gathers per lane (block=i/m, row=i-b*m).
//!   inter   interleaved layout [row][output]: fused per-row compute with
//!           strided-by-output stores (one vector lane per output is
//!           impossible without per-lane different ops, so this is the
//!           literal packing; scatter/index cost included in the loop).
//!   realtape the real compiled fj Bound (libm) + output_into copies, and
//!           real f-tape, as ground-truth anchors (libm only).
//!   ovh     overhead probe: 8 scalar-op passes vs the same 8 ops fused in
//!           one loop - prices per-pass loop setup at these m.
//!
//! Models (x = sorted linspace [0,10], monotonic like real fits):
//!   E (p=3): f = a*exp(-b*x)+c;        outputs [f, d/da, d/db, d/dc], W=4.
//!   S (p=4): f = a*exp(-b*x)*sin(d*x)+c; outputs [f, d/da, d/db, d/dd, d/dc], W=5.
//! Variants: libm (f64::exp/sin/cos, platform) vs branchless kernels copied
//! from src/fastmath.rs (exp deg-12 Cody-Waite) and src/trig.rs (Taylor
//! sin/cos pair). Per-op kernel sin/cos each compute the pair and discard
//! half, exactly like trig::sin_eval/cos_eval; fused/flat kernel use the
//! pair once.
//!
//! The compiled-program section uses the REAL compiler: this micro crate has
//! no symbfitrs dependency and only this file may be created, so the genuine
//! src/tape.rs + src/expr.rs (+ special/trig/fastmath/constants) sources are
//! included via #[path] and `expr::compile` builds real f/fj Programs whose
//! public `ops` are counted here (shared TJ ops vs the naive sum over
//! per-output reachable subgraphs).
//!
//! 2x criterion, class = small-m Full-route fits (m<=128, p=3-4; Full route
//! per src/solvers/core.rs evaluates fj once per iteration plus >=1 f eval
//! per trial, then factorises). Fit speedup from a tape speedup s with fj
//! share phi of fit wall is 1/(1-phi+phi/s): 2x fit needs phi>0.5 and
//! s >= phi/(phi-0.5) (phi=0.75 -> s>=3; phi=0.6 -> s>=6). Measured below.
//!
//! Machine: Apple M5 Pro (sysctl), generic aarch64 release (NEON 2xf64).

#![allow(dead_code, unexpected_cfgs)]

#[path = "../../../../../src/constants.rs"]
pub mod constants;
#[path = "../../../../../src/fastmath.rs"]
pub mod fastmath;
#[path = "../../../../../src/tape.rs"]
pub mod tape;
#[path = "../../../../../src/trig.rs"]
pub mod trig;
#[path = "../../../../../src/special.rs"]
pub mod special;
#[path = "../../../../../src/expr.rs"]
pub mod expr;

use std::hint::black_box;
use std::time::Instant;

use tape::{Bin, Bound, Op, Program, Un};

// ------------------------------------------------------------------ kernels
// Copied from fusion.rs == src/fastmath.rs exp_kernel + src/trig.rs pair.

const MAGIC: f64 = 6755399441055744.0;
const INV_PIO2: f64 = 0.6366197723675814;
const PIO2_HI: f64 = 1.57079632673412561417e00;
const PIO2_LO: f64 = 6.07710050650619224932e-11;
const INV_LOG2E: f64 = 1.4426950408889634;
const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;

#[inline(always)]
fn nearest(y: f64) -> f64 {
    (y + MAGIC) - MAGIC
}
#[inline(always)]
fn blend(cond: bool, a: f64, b: f64) -> f64 {
    let m = 0u64.wrapping_sub(cond as u64);
    f64::from_bits((a.to_bits() & m) | (b.to_bits() & !m))
}
#[inline(always)]
fn quad(k: f64, sr: f64, cr: f64) -> (f64, f64) {
    let ki = k as i64;
    let swap = ki & 1 != 0;
    let neg = ki & 2 != 0;
    let s = blend(swap, cr, sr);
    let c = blend(swap, -sr, cr);
    (blend(neg, -s, s), blend(neg, -c, c))
}
#[inline(always)]
fn sin_poly7(r: f64) -> f64 {
    let z = r * r;
    let mut p: f64 = -1.0 / 1307674368000.0;
    p = f64::mul_add(1.0 / 6227020800.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 39916800.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 362880.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 5040.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 120.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 6.0, 1.0, p * z);
    p = f64::mul_add(1.0, 1.0, p * z);
    r * p
}
#[inline(always)]
fn cos_poly8(r: f64) -> f64 {
    let z = r * r;
    let mut p: f64 = 1.0 / 20922789888000.0;
    p = f64::mul_add(-1.0 / 87178291200.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 479001600.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 3628800.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 40320.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 720.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 24.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 2.0, 1.0, p * z);
    p = f64::mul_add(1.0, 1.0, p * z);
    p
}
#[inline(always)]
fn sincos_k(x: f64) -> (f64, f64) {
    let k = nearest(x * INV_PIO2);
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    quad(k, sin_poly7(r), cos_poly8(r))
}
#[inline(always)]
fn sin_k(x: f64) -> f64 {
    sincos_k(x).0
}
#[inline(always)]
fn cos_k(x: f64) -> f64 {
    sincos_k(x).1
}
#[inline(always)]
fn exp_k(x: f64) -> f64 {
    let k = nearest(x * INV_LOG2E).clamp(-1022.0, 1023.0);
    let r = (-k).mul_add(LN2_HI, x);
    let r = (-k).mul_add(LN2_LO, r);
    let mut p = 1.0 / 479001600.0;
    p = f64::mul_add(1.0 / 39916800.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 3628800.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 362880.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 40320.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 5040.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 720.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 120.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 24.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 6.0, 1.0, p * r);
    p = f64::mul_add(0.5, 1.0, p * r);
    p = f64::mul_add(1.0, 1.0, p * r);
    p = f64::mul_add(1.0, 1.0, p * r);
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    p * scale
}
#[inline(always)]
fn exp_sel<const K: bool>(x: f64) -> f64 {
    if K { exp_k(x) } else { x.exp() }
}
#[inline(always)]
fn sin_sel<const K: bool>(x: f64) -> f64 {
    if K { sin_k(x) } else { x.sin() }
}
#[inline(always)]
fn cos_sel<const K: bool>(x: f64) -> f64 {
    if K { cos_k(x) } else { x.cos() }
}
#[inline(always)]
fn sincos_sel<const K: bool>(x: f64) -> (f64, f64) {
    if K { sincos_k(x) } else { x.sin_cos() }
}

// ------------------------------------------------------------------- models
const EA: f64 = 1.7;
const EB: f64 = 0.3;
const EC: f64 = 0.4;
const SA: f64 = 1.7;
const SB: f64 = 0.3;
const SD: f64 = 2.0;
const SC: f64 = 0.4;
const ETH: [f64; 3] = [EA, EB, EC];
const STH: [f64; 4] = [SA, SB, SD, SC];

// Model E per-op: 7 passes over m (compiler fj has 6 vector passes: the
// scalar Neg(b) and static Neg(x) fold two of these). t ends holding E
// (= ga output register, the tape alias convention: no copy pass for ga).
#[inline(never)]
fn e_perop<const K: bool>(xs: &[f64], t: &mut [f64], ae: &mut [f64], f: &mut [f64], gb: &mut [f64], gc: &mut [f64]) {
    for (d, &x) in t.iter_mut().zip(xs) {
        *d = -EB * x;
    }
    for v in t.iter_mut() {
        *v = exp_sel::<K>(*v);
    }
    for (d, &e) in ae.iter_mut().zip(t.iter()) {
        *d = EA * e;
    }
    for (d, &v) in f.iter_mut().zip(ae.iter()) {
        *d = v + EC;
    }
    for ((d, &x), &v) in gb.iter_mut().zip(xs.iter()).zip(ae.iter()) {
        *d = x * v;
    }
    for v in gb.iter_mut() {
        *v = -*v;
    }
    gc.fill(1.0);
}

#[inline(never)]
fn e_fused<const K: bool>(xs: &[f64], f: &mut [f64], ga: &mut [f64], gb: &mut [f64], gc: &mut [f64]) {
    for ((((d1, d2), d3), d4), &x) in f
        .iter_mut()
        .zip(ga.iter_mut())
        .zip(gb.iter_mut())
        .zip(gc.iter_mut())
        .zip(xs.iter())
    {
        let e = exp_sel::<K>(-EB * x);
        let ae = EA * e;
        *d1 = ae + EC;
        *d2 = e;
        *d3 = -x * ae;
        *d4 = 1.0;
    }
}

// Flat E: N=4m lanes, block-major. out = alpha*E + beta*(x*E) + gamma with
// alpha=[a,1,0,0], beta=[0,0,-a,0], gamma=[c,0,0,1] per block. exp runs on
// all 4m lanes (4x redundant vs perop's m).
#[inline(never)]
fn e_flat<const K: bool>(xf: &[f64], t: &mut [f64], p: &mut [f64], out: &mut [f64], alpha: &[f64], beta: &[f64], gamma: &[f64]) {
    for (d, &x) in t.iter_mut().zip(xf) {
        *d = -EB * x;
    }
    for v in t.iter_mut() {
        *v = exp_sel::<K>(*v);
    }
    for ((d, &x), &e) in p.iter_mut().zip(xf.iter()).zip(t.iter()) {
        *d = x * e;
    }
    for i in 0..out.len() {
        out[i] = alpha[i] * t[i] + beta[i] * p[i] + gamma[i];
    }
}

#[inline(never)]
fn e_inter<const K: bool>(xs: &[f64], out: &mut [f64]) {
    for (d, &x) in out.chunks_exact_mut(4).zip(xs.iter()) {
        let e = exp_sel::<K>(-EB * x);
        let ae = EA * e;
        d[0] = ae + EC;
        d[1] = e;
        d[2] = -x * ae;
        d[3] = 1.0;
    }
}

// Model S per-op: 15 passes over m (compiler fj: 14 vector passes; t holds E).
#[inline(never)]
fn s_perop<const K: bool>(
    xs: &[f64],
    t: &mut [f64],
    ae: &mut [f64],
    dx: &mut [f64],
    sv: &mut [f64],
    cv: &mut [f64],
    tmp: &mut [f64],
    f: &mut [f64],
    ga: &mut [f64],
    gb: &mut [f64],
    gd: &mut [f64],
    gc: &mut [f64],
) {
    for (d, &x) in t.iter_mut().zip(xs) {
        *d = -SB * x;
    }
    for v in t.iter_mut() {
        *v = exp_sel::<K>(*v);
    }
    for (d, &e) in ae.iter_mut().zip(t.iter()) {
        *d = SA * e;
    }
    for (d, &x) in dx.iter_mut().zip(xs) {
        *d = SD * x;
    }
    for (d, &v) in sv.iter_mut().zip(dx.iter()) {
        *d = sin_sel::<K>(v);
    }
    for (d, &v) in cv.iter_mut().zip(dx.iter()) {
        *d = cos_sel::<K>(v);
    }
    for ((d, &v), &s) in f.iter_mut().zip(ae.iter()).zip(sv.iter()) {
        *d = v * s;
    }
    for v in f.iter_mut() {
        *v += SC;
    }
    for ((d, &e), &s) in ga.iter_mut().zip(t.iter()).zip(sv.iter()) {
        *d = e * s;
    }
    for ((d, &x), &v) in tmp.iter_mut().zip(xs.iter()).zip(ae.iter()) {
        *d = x * v;
    }
    for (d, &s) in tmp.iter_mut().zip(sv.iter()) {
        *d *= s;
    }
    for (d, &v) in gb.iter_mut().zip(tmp.iter()) {
        *d = -v;
    }
    for ((d, &v), &c) in tmp.iter_mut().zip(ae.iter()).zip(cv.iter()) {
        *d = v * c;
    }
    for ((d, &v), &x) in gd.iter_mut().zip(tmp.iter()).zip(xs.iter()) {
        *d = v * x;
    }
    gc.fill(1.0);
}

#[inline(never)]
fn s_fused<const K: bool>(xs: &[f64], f: &mut [f64], ga: &mut [f64], gb: &mut [f64], gd: &mut [f64], gc: &mut [f64]) {
    for (((((d1, d2), d3), d4), d5), &x) in f
        .iter_mut()
        .zip(ga.iter_mut())
        .zip(gb.iter_mut())
        .zip(gd.iter_mut())
        .zip(gc.iter_mut())
        .zip(xs.iter())
    {
        let e = exp_sel::<K>(-SB * x);
        let ae = SA * e;
        let (s, c) = sincos_sel::<K>(SD * x);
        let aes = ae * s;
        *d1 = aes + SC;
        *d2 = e * s;
        *d3 = -x * aes;
        *d4 = ae * x * c;
        *d5 = 1.0;
    }
}

// Flat S: N=5m lanes. P=E*S, Q=E*C.
// out = alpha*P + beta*(x*P) + delta*(x*Q) + gamma,
// alpha=[a,1,0,0,0], beta=[0,0,-a,0,0], delta=[0,0,0,a,0], gamma=[c,0,0,0,1].
// exp and sin/cos run on all 5m lanes (5x redundant vs perop).
#[inline(never)]
fn s_flat<const K: bool>(
    xf: &[f64],
    t1: &mut [f64],
    t2: &mut [f64],
    sv: &mut [f64],
    cv: &mut [f64],
    p: &mut [f64],
    q: &mut [f64],
    out: &mut [f64],
    alpha: &[f64],
    beta: &[f64],
    delta: &[f64],
    gamma: &[f64],
) {
    for (d, &x) in t1.iter_mut().zip(xf) {
        *d = -SB * x;
    }
    for v in t1.iter_mut() {
        *v = exp_sel::<K>(*v);
    }
    for (d, &x) in t2.iter_mut().zip(xf) {
        *d = SD * x;
    }
    if K {
        for ((ds, dc), &v) in sv.iter_mut().zip(cv.iter_mut()).zip(t2.iter()) {
            let (s, c) = sincos_k(v);
            *ds = s;
            *dc = c;
        }
    } else {
        for (d, &v) in sv.iter_mut().zip(t2.iter()) {
            *d = v.sin();
        }
        for (d, &v) in cv.iter_mut().zip(t2.iter()) {
            *d = v.cos();
        }
    }
    for ((d, &e), &s) in p.iter_mut().zip(t1.iter()).zip(sv.iter()) {
        *d = e * s;
    }
    for ((d, &e), &c) in q.iter_mut().zip(t1.iter()).zip(cv.iter()) {
        *d = e * c;
    }
    for i in 0..out.len() {
        out[i] = alpha[i] * p[i] + beta[i] * (xf[i] * p[i]) + delta[i] * (xf[i] * q[i]) + gamma[i];
    }
}

// Flat-gather variants: shared transcendentals computed ONCE over m (row
// passes), then ONE flat pass over N=(p+1)*m gathers them per lane via
// block = i/m, row = i-block*m (index arithmetic + per-lane branch, priced
// in). This is the "flat vector with per-op gather/scatter" shape.
#[inline(never)]
fn e_flatg<const K: bool>(xs: &[f64], t: &mut [f64], out: &mut [f64]) {
    let m = xs.len();
    for (d, &x) in t.iter_mut().zip(xs) {
        *d = -EB * x;
    }
    for v in t.iter_mut() {
        *v = exp_sel::<K>(*v);
    }
    for i in 0..out.len() {
        let b = i / m;
        let e = t[i - b * m];
        out[i] = match b {
            0 => EA * e + EC,
            1 => e,
            2 => -EA * xs[i - b * m] * e,
            _ => 1.0,
        };
    }
}
#[inline(never)]
fn s_flatg<const K: bool>(xs: &[f64], t: &mut [f64], sv: &mut [f64], cv: &mut [f64], tmp: &mut [f64], out: &mut [f64]) {
    let m = xs.len();
    for (d, &x) in t.iter_mut().zip(xs) {
        *d = -SB * x;
    }
    for v in t.iter_mut() {
        *v = exp_sel::<K>(*v);
    }
    for (d, &x) in tmp.iter_mut().zip(xs) {
        *d = SD * x;
    }
    for (d, &v) in sv.iter_mut().zip(tmp.iter()) {
        *d = sin_sel::<K>(v);
    }
    for (d, &v) in cv.iter_mut().zip(tmp.iter()) {
        *d = cos_sel::<K>(v);
    }
    for i in 0..out.len() {
        let b = i / m;
        let j = i - b * m;
        let (e, s, c) = (t[j], sv[j], cv[j]);
        out[i] = match b {
            0 => SA * e * s + SC,
            1 => e * s,
            2 => -SA * xs[j] * e * s,
            3 => SA * e * xs[j] * c,
            _ => 1.0,
        };
    }
}

#[inline(never)]
fn s_inter<const K: bool>(xs: &[f64], out: &mut [f64]) {
    for (d, &x) in out.chunks_exact_mut(5).zip(xs.iter()) {
        let e = exp_sel::<K>(-SB * x);
        let ae = SA * e;
        let (s, c) = sincos_sel::<K>(SD * x);
        let aes = ae * s;
        d[0] = aes + SC;
        d[1] = e * s;
        d[2] = -x * aes;
        d[3] = ae * x * c;
        d[4] = 1.0;
    }
}

// ------------------------------------------------------------ overhead probe
// 8 scalar ops: per-op (8 passes) vs fused (1 pass, ops chained in-register).
#[inline(never)]
fn ovh_perop(xs: &[f64], buf: &mut [f64]) {
    for (d, &x) in buf.iter_mut().zip(xs) {
        *d = x * 1.01;
    }
    for v in buf.iter_mut() {
        *v *= 0.99;
    }
    for v in buf.iter_mut() {
        *v += 0.03;
    }
    for v in buf.iter_mut() {
        *v *= 1.02;
    }
    for v in buf.iter_mut() {
        *v -= 0.01;
    }
    for v in buf.iter_mut() {
        *v *= 0.98;
    }
    for v in buf.iter_mut() {
        *v += 0.02;
    }
    for v in buf.iter_mut() {
        *v *= -1.01;
    }
}
#[inline(never)]
fn ovh_fused(xs: &[f64], out: &mut [f64]) {
    for (d, &x) in out.iter_mut().zip(xs) {
        let mut y = x * 1.01;
        y *= 0.99;
        y += 0.03;
        y *= 1.02;
        y -= 0.01;
        y *= 0.98;
        y += 0.02;
        y *= -1.01;
        *d = y;
    }
}

// ------------------------------------------------------------- op counting
fn op_args(op: &Op) -> [Option<u32>; 2] {
    match *op {
        Op::Bin(_, a, b) => [Some(a), Some(b)],
        Op::Un(_, a) | Op::PowI(a, _) => [Some(a), None],
        _ => [None, None],
    }
}
fn fmt_op(op: &Op) -> String {
    match *op {
        Op::Const(c) => format!("Const({c})"),
        Op::Var(j) => format!("Var({j})"),
        Op::Param(j) => format!("Param({j})"),
        Op::Un(u, a) => format!("{u:?}({a})"),
        Op::Bin(b, a, c) => format!("{b:?}({a},{c})"),
        Op::PowI(a, n) => format!("PowI({a},{n})"),
    }
}
#[derive(Default, Clone, Copy)]
struct Kinds {
    total: usize,
    exp: usize,
    sin: usize,
    cos: usize,
    mul: usize,
    add: usize,
    neg: usize,
    leaf: usize,
}
fn count_kinds(prog: &Program, only: Option<&[bool]>) -> Kinds {
    let mut k = Kinds::default();
    for (i, op) in prog.ops.iter().enumerate() {
        if let Some(only) = only {
            if !only[i] {
                continue;
            }
        }
        k.total += 1;
        match *op {
            Op::Un(Un::Exp, _) => k.exp += 1,
            Op::Un(Un::Sin, _) => k.sin += 1,
            Op::Un(Un::Cos, _) => k.cos += 1,
            Op::Un(Un::Neg, _) => k.neg += 1,
            Op::Bin(Bin::Mul, _, _) => k.mul += 1,
            Op::Bin(Bin::Add, _, _) => k.add += 1,
            Op::Const(_) | Op::Var(_) | Op::Param(_) => k.leaf += 1,
            _ => {}
        }
    }
    k
}
fn reachable(prog: &Program, out: u32) -> Vec<bool> {
    let mut seen = vec![false; prog.ops.len()];
    let mut stack = vec![out];
    while let Some(i) = stack.pop() {
        let i = i as usize;
        if std::mem::replace(&mut seen[i], true) {
            continue;
        }
        for a in op_args(&prog.ops[i]).into_iter().flatten() {
            stack.push(a);
        }
    }
    seen
}
fn naive_counts(prog: &Program) -> Kinds {
    // Sum over outputs of each output's own reachable subgraph: what separate
    // per-output programs (no cross-output sharing) would execute in total.
    let mut acc = Kinds::default();
    for outs in &prog.outputs {
        for &r in outs {
            let seen = reachable(prog, r);
            let k = count_kinds(prog, Some(&seen));
            acc.total += k.total;
            acc.exp += k.exp;
            acc.sin += k.sin;
            acc.cos += k.cos;
            acc.mul += k.mul;
            acc.add += k.add;
            acc.neg += k.neg;
            acc.leaf += k.leaf;
        }
    }
    acc
}
fn show_prog(label: &str, prog: &Program) {
    let outs: Vec<u32> = prog.outputs.iter().flatten().copied().collect();
    println!("{label}: {} ops, {} outputs {outs:?}", prog.ops.len(), prog.outputs.len());
    for (i, op) in prog.ops.iter().enumerate() {
        let mark = if outs.contains(&(i as u32)) { " <= output" } else { "" };
        println!("  {i:2} {}{mark}", fmt_op(op));
    }
}

// ------------------------------------------------------------------ harness
#[derive(Clone)]
struct Row {
    model: String,
    m: usize,
    layout: String,
    variant: String,
    ns_eval: f64,
}
fn bench<F: FnMut() -> f64>(rows: &mut Vec<Row>, model: &str, m: usize, layout: &str, variant: &str, mut f: F) {
    let mut sink = 0.0f64;
    sink += f();
    sink += f();
    let mut reps = 1usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..reps {
            sink += f();
        }
        if t0.elapsed().as_secs_f64() >= 0.020 || reps >= (1 << 22) {
            break;
        }
        reps *= 2;
    }
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..reps {
            sink += f();
        }
        best = best.min(t0.elapsed().as_secs_f64());
    }
    black_box(sink);
    let ns = best * 1e9 / reps as f64;
    println!("{model:3} m={m:<4} {layout:9} {variant:5} {ns:10.1} ns/eval");
    rows.push(Row {
        model: model.to_string(),
        m,
        layout: layout.to_string(),
        variant: variant.to_string(),
        ns_eval: ns,
    });
}
fn cs(v: &[f64]) -> f64 {
    v[0] + v[v.len() / 2] + v[v.len() - 1]
}
fn make_xs(m: usize) -> Vec<f64> {
    if m == 1 {
        return vec![0.0];
    }
    (0..m).map(|i| 10.0 * i as f64 / (m - 1) as f64).collect()
}
fn max_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x.iter().zip(y.iter()).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max))
        .fold(0.0f64, f64::max)
}
fn blocks(v: &[f64], w: usize, m: usize) -> Vec<Vec<f64>> {
    (0..w).map(|b| v[b * m..(b + 1) * m].to_vec()).collect()
}
fn deinter(v: &[f64], w: usize, m: usize) -> Vec<Vec<f64>> {
    (0..w).map(|b| (0..m).map(|i| v[i * w + b]).collect()).collect()
}
fn diff_loc(a: &[Vec<f64>], b: &[Vec<f64>]) -> (f64, usize, usize, f64, f64) {
    let (mut bd, mut bo, mut bi, mut ba, mut bb) = (0.0f64, 0usize, 0usize, 0.0f64, 0.0f64);
    for (o, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        for (i, (&u, &v)) in x.iter().zip(y.iter()).enumerate() {
            let d = (u - v).abs();
            if d > bd {
                bd = d;
                bo = o;
                bi = i;
                ba = u;
                bb = v;
            }
        }
    }
    (bd, bo, bi, ba, bb)
}

// ---------------------------------------------------------------------- main
fn main() {
    println!("param-SIMD probe: vectorise across outputs vs rows, small m");
    println!("machine: Apple M5 Pro, generic aarch64 release (NEON 2xf64)");
    println!("class for the 2x bar: small-m Full-route fits, m<=128, p=3-4");
    println!();

    // ---- (a) CSE / op-count evidence from the real compiler ----
    let vars = vec!["x".to_string()];
    let ce = expr::compile("a*exp(-b*x)+c", &vars, None).unwrap();
    let cs_ = expr::compile("a*exp(-b*x)*sin(d*x)+c", &vars, None).unwrap();
    for (name, c) in [("E a*exp(-b*x)+c", &ce), ("S a*exp(-b*x)*sin(d*x)+c", &cs_)] {
        println!("== compiled {name} params={:?} linear={:?} ==", c.params, c.linear);
        for (plab, prog) in [("f", &c.f), ("fj", &c.fj)] {
            let k = count_kinds(prog, None);
            let nv = naive_counts(prog);
            println!(
                "{plab}: ops={} (exp={} sin={} cos={} mul={} add={} neg={} leaf={})",
                k.total, k.exp, k.sin, k.cos, k.mul, k.add, k.neg, k.leaf
            );
            if plab == "fj" {
                println!(
                    "{plab} naive-per-output (shared ops counted per output): ops={} (exp={} sin={} cos={} mul={} add={} neg={} leaf={})",
                    nv.total, nv.exp, nv.sin, nv.cos, nv.mul, nv.add, nv.neg, nv.leaf
                );
                println!(
                    "{plab} transcendental executions per eval: actual exp={} sin={} cos={} (x m rows) vs naive exp={} sin={} cos={}",
                    k.exp, k.sin, k.cos, nv.exp, nv.sin, nv.cos
                );
            }
        }
    }
    show_prog("E fj ops", &ce.fj);
    show_prog("S fj ops", &cs_.fj);
    {
        let xs20 = make_xs(20);
        for (name, prog, p) in [("E fj", &ce.fj, 3usize), ("S fj", &cs_.fj, 4usize)] {
            let b = Bound::new(prog.clone(), std::slice::from_ref(&xs20), 20, p).unwrap();
            println!("{name} Bound@20 dynamic ops = {} outputs = {}", b.n_dynamic_ops(), b.n_outputs());
        }
    }
    println!();

    // ---- correctness spot-checks at m=128 ----
    {
        // kernel accuracy on the argument ranges used below
        let (mut me, mut ms, mut mc) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..4001 {
            let xe = -4.0 + 8.0 * i as f64 / 4000.0;
            me = me.max(((exp_k(xe) - xe.exp()) / xe.exp()).abs());
            let xs2 = 25.0 * i as f64 / 4000.0;
            ms = ms.max((sin_k(xs2) - xs2.sin()).abs());
            mc = mc.max((cos_k(xs2) - xs2.cos()).abs());
        }
        println!("check kern accuracy: exp rel {me:.3e} sin abs {ms:.3e} cos abs {mc:.3e} (grids [-4,4], [0,25])");
        let m = 128usize;
        let xs = make_xs(m);
        // E reference: perop libm
        let (mut t, mut ae, mut f, mut gb, mut gc) = (
            vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m],
        );
        e_perop::<false>(&xs, &mut t, &mut ae, &mut f, &mut gb, &mut gc);
        let eref: Vec<Vec<f64>> = vec![f.clone(), t.clone(), gb.clone(), gc.clone()];
        let mut ga = vec![0.0; m];
        let mut f2 = vec![0.0; m];
        let mut gb2 = vec![0.0; m];
        let mut gc2 = vec![0.0; m];
        e_fused::<false>(&xs, &mut f2, &mut ga, &mut gb2, &mut gc2);
        println!("check E fused-libm vs perop {:e}", max_diff(&[f2.clone(), ga.clone(), gb2.clone(), gc2.clone()], &eref));
        e_fused::<true>(&xs, &mut f2, &mut ga, &mut gb2, &mut gc2);
        println!("check E fused-kern vs perop-libm {:e}", max_diff(&[f2.clone(), ga.clone(), gb2.clone(), gc2.clone()], &eref));
        let (xf, alpha, beta, gamma) = e_bind(&xs, m);
        let (mut tf, mut pf, mut of) = (vec![0.0; 4 * m], vec![0.0; 4 * m], vec![0.0; 4 * m]);
        e_flat::<false>(&xf, &mut tf, &mut pf, &mut of, &alpha, &beta, &gamma);
        println!("check E flat-libm vs perop {:e}", max_diff(&blocks(&of, 4, m), &eref));
        let mut oi = vec![0.0; 4 * m];
        e_inter::<false>(&xs, &mut oi);
        println!("check E inter-libm vs perop {:e}", max_diff(&deinter(&oi, 4, m), &eref));
        let (mut tg, mut og) = (vec![0.0; m], vec![0.0; 4 * m]);
        e_flatg::<false>(&xs, &mut tg, &mut og);
        println!("check E flatg-libm vs perop {:e}", max_diff(&blocks(&og, 4, m), &eref));
        // S reference: perop libm
        let sbuf = |n: usize| vec![0.0f64; n];
        let (mut st, mut sae, mut sdx, mut ssv, mut scv, mut stmp) =
            (sbuf(m), sbuf(m), sbuf(m), sbuf(m), sbuf(m), sbuf(m));
        let (mut sf, mut sga, mut sgb, mut sgd, mut sgc) = (sbuf(m), sbuf(m), sbuf(m), sbuf(m), sbuf(m));
        s_perop::<false>(&xs, &mut st, &mut sae, &mut sdx, &mut ssv, &mut scv, &mut stmp, &mut sf, &mut sga, &mut sgb, &mut sgd, &mut sgc);
        let sref: Vec<Vec<f64>> = vec![sf.clone(), sga.clone(), sgb.clone(), sgd.clone(), sgc.clone()];
        let (mut f3, mut ga3, mut gb3, mut gd3, mut gc3) = (sbuf(m), sbuf(m), sbuf(m), sbuf(m), sbuf(m));
        s_fused::<false>(&xs, &mut f3, &mut ga3, &mut gb3, &mut gd3, &mut gc3);
        println!("check S fused-libm vs perop {:e}", max_diff(&[f3.clone(), ga3.clone(), gb3.clone(), gd3.clone(), gc3.clone()], &sref));
        s_fused::<true>(&xs, &mut f3, &mut ga3, &mut gb3, &mut gd3, &mut gc3);
        {
            let got: Vec<Vec<f64>> = vec![f3.clone(), ga3.clone(), gb3.clone(), gd3.clone(), gc3.clone()];
            let (d, o, i, a, b) = diff_loc(&got, &sref);
            println!("check S fused-kern vs perop-libm {d:e} at out{o} row{i} x={:.4} got={a} ref={b}", xs[i]);
        }
        let (sxf, salpha, sbeta, sdelta, sgamma) = s_bind(&xs, m);
        let n5 = 5 * m;
        let (mut t1, mut t2, mut sv5, mut cv5, mut p5, mut q5, mut o5) =
            (sbuf(n5), sbuf(n5), sbuf(n5), sbuf(n5), sbuf(n5), sbuf(n5), sbuf(n5));
        s_flat::<false>(&sxf, &mut t1, &mut t2, &mut sv5, &mut cv5, &mut p5, &mut q5, &mut o5, &salpha, &sbeta, &sdelta, &sgamma);
        println!("check S flat-libm vs perop {:e}", max_diff(&blocks(&o5, 5, m), &sref));
        s_flat::<true>(&sxf, &mut t1, &mut t2, &mut sv5, &mut cv5, &mut p5, &mut q5, &mut o5, &salpha, &sbeta, &sdelta, &sgamma);
        println!("check S flat-kern vs perop-libm {:e}", max_diff(&blocks(&o5, 5, m), &sref));
        let mut oi5 = vec![0.0; 5 * m];
        s_inter::<false>(&xs, &mut oi5);
        println!("check S inter-libm vs perop {:e}", max_diff(&deinter(&oi5, 5, m), &sref));
        let (mut tg5, mut og5) = (sbuf(m), vec![0.0; 5 * m]);
        s_flatg::<false>(&xs, &mut tg5, &mut ssv, &mut scv, &mut stmp, &mut og5);
        println!("check S flatg-libm vs perop {:e}", max_diff(&blocks(&og5, 5, m), &sref));
        println!();
    }

    let mut rows: Vec<Row> = Vec::new();
    for &m in &[20usize, 42, 96, 128] {
        let xs = make_xs(m);
        // ---------- Model E ----------
        {
            let (mut t, mut ae, mut f, mut gb, mut gc) =
                (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]);
            bench(&mut rows, "E", m, "perop", "libm", || {
                e_perop::<false>(&xs, &mut t, &mut ae, &mut f, &mut gb, &mut gc);
                black_box(cs(&f) + cs(&t) + cs(&gb) + cs(&gc))
            });
            bench(&mut rows, "E", m, "perop", "kern", || {
                e_perop::<true>(&xs, &mut t, &mut ae, &mut f, &mut gb, &mut gc);
                black_box(cs(&f) + cs(&t) + cs(&gb) + cs(&gc))
            });
            let (mut f2, mut ga, mut gb2, mut gc2) = (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]);
            bench(&mut rows, "E", m, "fused", "libm", || {
                e_fused::<false>(&xs, &mut f2, &mut ga, &mut gb2, &mut gc2);
                black_box(cs(&f2) + cs(&ga) + cs(&gb2) + cs(&gc2))
            });
            bench(&mut rows, "E", m, "fused", "kern", || {
                e_fused::<true>(&xs, &mut f2, &mut ga, &mut gb2, &mut gc2);
                black_box(cs(&f2) + cs(&ga) + cs(&gb2) + cs(&gc2))
            });
            let (xf, alpha, beta, gamma) = e_bind(&xs, m);
            let n4 = 4 * m;
            let (mut tf, mut pf, mut of) = (vec![0.0; n4], vec![0.0; n4], vec![0.0; n4]);
            bench(&mut rows, "E", m, "flat", "libm", || {
                e_flat::<false>(&xf, &mut tf, &mut pf, &mut of, &alpha, &beta, &gamma);
                black_box(cs(&of))
            });
            bench(&mut rows, "E", m, "flat", "kern", || {
                e_flat::<true>(&xf, &mut tf, &mut pf, &mut of, &alpha, &beta, &gamma);
                black_box(cs(&of))
            });
            let mut oi = vec![0.0; n4];
            bench(&mut rows, "E", m, "inter", "libm", || {
                e_inter::<false>(&xs, &mut oi);
                black_box(cs(&oi))
            });
            bench(&mut rows, "E", m, "inter", "kern", || {
                e_inter::<true>(&xs, &mut oi);
                black_box(cs(&oi))
            });
            let (mut tg, mut og) = (vec![0.0; m], vec![0.0; n4]);
            bench(&mut rows, "E", m, "flatg", "libm", || {
                e_flatg::<false>(&xs, &mut tg, &mut og);
                black_box(cs(&og))
            });
            bench(&mut rows, "E", m, "flatg", "kern", || {
                e_flatg::<true>(&xs, &mut tg, &mut og);
                black_box(cs(&og))
            });
            // real tape anchors (libm, incl output_into copies)
            let mut bound = Bound::new(ce.fj.clone(), std::slice::from_ref(&xs), m, 3).unwrap();
            let mut scratch = vec![0.0; m];
            bench(&mut rows, "E", m, "realtape", "libm", || {
                bound.eval(&ETH);
                let mut s = 0.0;
                for k in 0..bound.n_outputs() {
                    bound.output_into(k, &mut scratch);
                    s += cs(&scratch);
                }
                black_box(s)
            });
            let mut bount_f = Bound::new(ce.f.clone(), std::slice::from_ref(&xs), m, 3).unwrap();
            bench(&mut rows, "E", m, "ftape", "libm", || {
                bount_f.eval(&ETH);
                bount_f.output_into(0, &mut scratch);
                black_box(cs(&scratch))
            });
        }
        // ---------- Model S ----------
        {
            let mk = |n: usize| vec![0.0f64; n];
            let (mut t, mut ae, mut dx, mut sv, mut cv, mut tmp) = (mk(m), mk(m), mk(m), mk(m), mk(m), mk(m));
            let (mut f, mut ga, mut gb, mut gd, mut gc) = (mk(m), mk(m), mk(m), mk(m), mk(m));
            bench(&mut rows, "S", m, "perop", "libm", || {
                s_perop::<false>(&xs, &mut t, &mut ae, &mut dx, &mut sv, &mut cv, &mut tmp, &mut f, &mut ga, &mut gb, &mut gd, &mut gc);
                black_box(cs(&f) + cs(&ga) + cs(&gb) + cs(&gd) + cs(&gc))
            });
            bench(&mut rows, "S", m, "perop", "kern", || {
                s_perop::<true>(&xs, &mut t, &mut ae, &mut dx, &mut sv, &mut cv, &mut tmp, &mut f, &mut ga, &mut gb, &mut gd, &mut gc);
                black_box(cs(&f) + cs(&ga) + cs(&gb) + cs(&gd) + cs(&gc))
            });
            let (mut f2, mut ga2, mut gb2, mut gd2, mut gc2) = (mk(m), mk(m), mk(m), mk(m), mk(m));
            bench(&mut rows, "S", m, "fused", "libm", || {
                s_fused::<false>(&xs, &mut f2, &mut ga2, &mut gb2, &mut gd2, &mut gc2);
                black_box(cs(&f2) + cs(&ga2) + cs(&gb2) + cs(&gd2) + cs(&gc2))
            });
            bench(&mut rows, "S", m, "fused", "kern", || {
                s_fused::<true>(&xs, &mut f2, &mut ga2, &mut gb2, &mut gd2, &mut gc2);
                black_box(cs(&f2) + cs(&ga2) + cs(&gb2) + cs(&gd2) + cs(&gc2))
            });
            let (xf, alpha, beta, delta, gamma) = s_bind(&xs, m);
            let n5 = 5 * m;
            let (mut t1, mut t2, mut sv5, mut cv5, mut p5, mut q5, mut o5) =
                (mk(n5), mk(n5), mk(n5), mk(n5), mk(n5), mk(n5), mk(n5));
            bench(&mut rows, "S", m, "flat", "libm", || {
                s_flat::<false>(&xf, &mut t1, &mut t2, &mut sv5, &mut cv5, &mut p5, &mut q5, &mut o5, &alpha, &beta, &delta, &gamma);
                black_box(cs(&o5))
            });
            bench(&mut rows, "S", m, "flat", "kern", || {
                s_flat::<true>(&xf, &mut t1, &mut t2, &mut sv5, &mut cv5, &mut p5, &mut q5, &mut o5, &alpha, &beta, &delta, &gamma);
                black_box(cs(&o5))
            });
            let mut oi = vec![0.0; n5];
            bench(&mut rows, "S", m, "inter", "libm", || {
                s_inter::<false>(&xs, &mut oi);
                black_box(cs(&oi))
            });
            bench(&mut rows, "S", m, "inter", "kern", || {
                s_inter::<true>(&xs, &mut oi);
                black_box(cs(&oi))
            });
            let (mut tg5, mut sv5g, mut cv5g, mut tmp5g, mut og5) =
                (mk(m), mk(m), mk(m), mk(m), mk(n5));
            bench(&mut rows, "S", m, "flatg", "libm", || {
                s_flatg::<false>(&xs, &mut tg5, &mut sv5g, &mut cv5g, &mut tmp5g, &mut og5);
                black_box(cs(&og5))
            });
            bench(&mut rows, "S", m, "flatg", "kern", || {
                s_flatg::<true>(&xs, &mut tg5, &mut sv5g, &mut cv5g, &mut tmp5g, &mut og5);
                black_box(cs(&og5))
            });
            let mut bound = Bound::new(cs_.fj.clone(), std::slice::from_ref(&xs), m, 4).unwrap();
            let mut scratch = vec![0.0; m];
            bench(&mut rows, "S", m, "realtape", "libm", || {
                bound.eval(&STH);
                let mut s = 0.0;
                for k in 0..bound.n_outputs() {
                    bound.output_into(k, &mut scratch);
                    s += cs(&scratch);
                }
                black_box(s)
            });
            let mut bount_f = Bound::new(cs_.f.clone(), std::slice::from_ref(&xs), m, 4).unwrap();
            bench(&mut rows, "S", m, "ftape", "libm", || {
                bount_f.eval(&STH);
                bount_f.output_into(0, &mut scratch);
                black_box(cs(&scratch))
            });
        }
        // ---------- overhead probe ----------
        {
            let mut buf = vec![0.0; m];
            let mut out = vec![0.0; m];
            bench(&mut rows, "OVH", m, "perop", "-", || {
                ovh_perop(&xs, &mut buf);
                black_box(cs(&buf))
            });
            bench(&mut rows, "OVH", m, "fused", "-", || {
                ovh_fused(&xs, &mut out);
                black_box(cs(&out))
            });
        }
        println!();
    }

    // ---- ratios + fit-level ceiling scenarios ----
    let lookup = |model: &str, m: usize, layout: &str, variant: &str| -> Option<f64> {
        rows.iter()
            .find(|r| r.model == model && r.m == m && r.layout == layout && r.variant == variant)
            .map(|r| r.ns_eval)
    };
    println!("== ratios vs perop (same variant; >1 = layout faster) ==");
    let mut best_flat = 0.0f64;
    let mut best_flatg = 0.0f64;
    let mut best_inter = 0.0f64;
    let mut best_fused = 0.0f64;
    for model in ["E", "S"] {
        for &m in &[20usize, 42, 96, 128] {
            for var in ["libm", "kern"] {
                if let Some(base) = lookup(model, m, "perop", var) {
                    let fu = lookup(model, m, "fused", var).map_or(f64::NAN, |v| base / v);
                    let fl = lookup(model, m, "flat", var).map_or(f64::NAN, |v| base / v);
                    let fg = lookup(model, m, "flatg", var).map_or(f64::NAN, |v| base / v);
                    let it = lookup(model, m, "inter", var).map_or(f64::NAN, |v| base / v);
                    best_flat = best_flat.max(fl);
                    best_flatg = best_flatg.max(fg);
                    best_inter = best_inter.max(it);
                    best_fused = best_fused.max(fu);
                    let rt_s = lookup(model, m, "realtape", var)
                        .map_or("\u{2014}".to_string(), |v| format!("{:.3}", base / v));
                    println!(
                        "{model} m={m:<4} {var:5} fused={fu:.3} flat={fl:.3} flatg={fg:.3} inter={it:.3} perop={base:.1}ns realtapeSpeedup={rt_s}"
                    );
                }
            }
        }
    }
    for &m in &[20usize, 42, 96, 128] {
        if let (Some(a), Some(b)) = (lookup("OVH", m, "perop", "-"), lookup("OVH", m, "fused", "-")) {
            println!("OVH m={m:<4} perop={a:.1}ns fused={b:.1}ns diff={:.1}ns (~{:.1}ns per extra pass)", a - b, (a - b) / 7.0);
        }
    }
    println!();
    println!("best observed speedups vs perop: fused={best_fused:.3} flat={best_flat:.3} flatg={best_flatg:.3} inter={best_inter:.3}");
    println!("fit-level speedup = 1/(1-phi + phi/s), phi = fj share of fit wall:");
    for (label, s) in [("flat(best)", best_flat), ("flatg(best)", best_flatg), ("inter(best)", best_inter), ("fused(best)", best_fused)] {
        for phi in [0.25f64, 0.5, 0.75] {
            println!("  {label:12} s={s:.3} phi={phi:.2} -> fit {:.3}x", 1.0 / ((1.0 - phi) + phi / s));
        }
    }
    println!("2x fit needs phi>0.5 and s>=phi/(phi-0.5): phi=0.75 needs s>=3.00, phi=0.6 needs s>=6.00");
    black_box(&rows);
}

fn e_bind(xs: &[f64], m: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n4 = 4 * m;
    let mut xf = Vec::with_capacity(n4);
    for _ in 0..4 {
        xf.extend_from_slice(xs);
    }
    let mut alpha = vec![0.0; n4];
    let mut beta = vec![0.0; n4];
    let mut gamma = vec![0.0; n4];
    alpha[0..m].fill(EA);
    alpha[m..2 * m].fill(1.0);
    beta[2 * m..3 * m].fill(-EA);
    gamma[0..m].fill(EC);
    gamma[3 * m..4 * m].fill(1.0);
    (xf, alpha, beta, gamma)
}

fn s_bind(xs: &[f64], m: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n5 = 5 * m;
    let mut xf = Vec::with_capacity(n5);
    for _ in 0..5 {
        xf.extend_from_slice(xs);
    }
    let mut alpha = vec![0.0; n5];
    let mut beta = vec![0.0; n5];
    let mut delta = vec![0.0; n5];
    let mut gamma = vec![0.0; n5];
    alpha[0..m].fill(SA);
    alpha[m..2 * m].fill(1.0);
    beta[2 * m..3 * m].fill(-SA);
    delta[3 * m..4 * m].fill(SA);
    gamma[0..m].fill(SC);
    gamma[4 * m..5 * m].fill(1.0);
    (xf, alpha, beta, delta, gamma)
}

