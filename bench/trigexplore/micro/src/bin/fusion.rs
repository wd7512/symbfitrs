//! Fusion vs per-op tape passes: memory-traffic hypothesis test.
//!
//! Question: does fusing consecutive tape ops into a block (one pass over the
//! elements, intermediates in registers) beat the current execution model in
//! `src/tape.rs` (one full pass per op over a shared buffer, slot reuse for
//! dead registers), at realistic tape shapes? The hypothesis is that per-op
//! passes are bandwidth-bound at large m, so fusion should win there.
//!
//! Method: three tape shapes at m = 100 / 500 / 5000 / 50000, each measured
//! as {per-op, fused} x {libm, branchless kernel} (2x2), plus a clean
//! disjoint-slice per-op variant to price the tape's split_at_mut/input()
//! indirection. Endpoint convention: outputs are the output *slots* (no
//! `output_into` copy pass added to either side; tape.rs would add one copy
//! pass per output to both designs equally).
//!
//! Shapes (x sorted linspace [0,10], monotonic like real fits):
//! - A damped-osc fj-like: e=A*exp(-a*x); u=b*x; f=e*sin(u); df=e*cos(u)*x.
//!   10 vector passes per-op (ax, neg, exp, A*e, bx, sin, cos, f, e*cos, *x).
//! - B sinmix sep-like: acc = sum_{i<25} sin(b_i x). Per-op: 2 + 24*3 passes
//!   (mul, sin, add per term after the first). Fused-row: elements outer,
//!   terms inner, acc in a register. Fused-term: terms outer (passes over
//!   acc buffer, no temporaries).
//! - C arithmetic chain: 20 alternating scalar mul/add ops on x.
//!   No transcendentals, so libm/kernel collapse to one variant.
//!
//! Per-op-tape copies src/tape.rs execution structure faithfully: a mini
//! `Bound` with the same width/dynamic propagation, the same slot-reuse
//! offset allocator (`offsets`), the same Instr decode (tag/out/a/b with
//! SCALAR bit), the same `run_one` dispatch and the copied `unary`/`binary`/
//! `input` split_at_mut helpers.
//!
//! Kernels (copied, not imported): branchless Taylor sin/cos pair (alias.rs /
//! src/trig.rs pattern; sin-only and cos-only each compute the full pair and
//! discard half, exactly like src/trig.rs sin_eval/cos_eval) and the
//! degree-12 Cody-Waite exp (src/fastmath.rs). Fused libm uses
//! `f64::sin_cos`; fused kernel computes the pair once.
//!
//! Cache assumptions (measured on this machine, `sysctl`): Apple M5 Pro,
//! L1D = 64 KB, L2 = 8 MB. So per register: m=100 -> 0.8 KB, 500 -> 4 KB,
//! 5000 -> 40 KB, 50000 -> 400 KB. Working sets: A tape ~4 slots, B tape
//! ~4 slots, C tape ~3 slots; at m=50000 those are 1.2-1.6 MB = L2-resident
//! on M5, NOT DRAM. A labelled extra probe at m=500000 (4 MB/register,
//! working sets > L2) tests the actual DRAM regime for shapes A and C.
//! Gate x86 differs: L1D 32-48 KB, per-core L2 typically 1-2 MB, generic
//! SSE2 target with no FMA contraction (mul_add = mul+add).

use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------- kernels

const INV_PIO2: f64 = 0.6366197723675814;
const PIO2_HI: f64 = 1.57079632673412561417e00;
const PIO2_LO: f64 = 6.07710050650619224932e-11;
const MAGIC: f64 = 6755399441055744.0;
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
/// Degree-12 Cody-Waite exp (src/fastmath.rs exp_kernel).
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
fn sin_sel<const K: bool>(x: f64) -> f64 {
    if K { sin_k(x) } else { x.sin() }
}
#[inline(always)]
fn cos_sel<const K: bool>(x: f64) -> f64 {
    if K { cos_k(x) } else { x.cos() }
}
#[inline(always)]
fn exp_sel<const K: bool>(x: f64) -> f64 {
    if K { exp_k(x) } else { x.exp() }
}
#[inline(always)]
fn sincos_sel<const K: bool>(x: f64) -> (f64, f64) {
    if K { sincos_k(x) } else { x.sin_cos() }
}

// ------------------------------------------------------- tape.rs replicas
// input/unary/binary copied from src/tape.rs:147-203 (verbatim structure).

const SCALAR_BIT: u32 = 1 << 31;

fn encode_loc(abs: usize, width: usize) -> u32 {
    abs as u32 | (SCALAR_BIT * u32::from(width == 1))
}
fn decode_loc(loc: u32, m: usize) -> (usize, usize) {
    let abs = (loc & !SCALAR_BIT) as usize;
    let w = if loc & SCALAR_BIT != 0 { 1 } else { m };
    (abs, w)
}

#[inline(always)]
fn input<'a>(
    pre: &'a [f64],
    post: &'a [f64],
    output_width: usize,
    (offset, width): (usize, usize),
) -> &'a [f64] {
    if offset < pre.len() {
        &pre[offset..offset + width]
    } else {
        let start = offset - pre.len() - output_width;
        &post[start..start + width]
    }
}

#[inline(always)]
fn unary(buf: &mut [f64], out: usize, a: usize, w: usize, f: impl Fn(f64) -> f64) {
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    for (d, &s) in dst.iter_mut().zip(input(pre, post, w, (a, w))) {
        *d = f(s);
    }
}

#[inline(always)]
fn binary(
    buf: &mut [f64],
    out: usize,
    [(a, wa), (b, wb)]: [(usize, usize); 2],
    w: usize,
    f: impl Fn(f64, f64) -> f64,
) {
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    let a = input(pre, post, w, (a, wa));
    let b = input(pre, post, w, (b, wb));
    match (wa == 1, wb == 1) {
        (true, true) => dst[0] = f(a[0], b[0]),
        (true, false) => {
            let x = a[0];
            for (d, &y) in dst.iter_mut().zip(b) {
                *d = f(x, y);
            }
        }
        (false, true) => {
            let y = b[0];
            for (d, &x) in dst.iter_mut().zip(a) {
                *d = f(x, y);
            }
        }
        (false, false) => {
            for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
                *d = f(x, y);
            }
        }
    }
}

// ------------------------------------------------------------ mini tape

// Tags use src/tape.rs numbering: Param=1, Neg=3, Exp=5, Sin=7, Cos=8,
// Add=22, Mul=24.
const T_PARAM: u8 = 1;
const T_NEG: u8 = 3;
const T_EXP: u8 = 5;
const T_SIN: u8 = 7;
const T_COS: u8 = 8;
const T_ADD: u8 = 22;
const T_MUL: u8 = 24;

#[derive(Clone, Copy, Debug)]
enum TOp {
    Var,
    Param(u32),
    Un(u8, u32),
    Bin(u8, u32, u32),
}
impl TOp {
    fn args(&self) -> [Option<u32>; 2] {
        match *self {
            Self::Bin(_, a, b) => [Some(a), (a != b).then_some(b)],
            Self::Un(_, a) => [Some(a), None],
            _ => [None, None],
        }
    }
}

#[derive(Default)]
struct Builder {
    ops: Vec<TOp>,
    theta: Vec<f64>,
}
impl Builder {
    fn push(&mut self, op: TOp) -> u32 {
        self.ops.push(op);
        (self.ops.len() - 1) as u32
    }
    fn var(&mut self) -> u32 {
        self.push(TOp::Var)
    }
    fn param(&mut self, v: f64) -> u32 {
        let j = self.theta.len() as u32;
        self.theta.push(v);
        self.push(TOp::Param(j))
    }
    fn un(&mut self, tag: u8, a: u32) -> u32 {
        self.push(TOp::Un(tag, a))
    }
    fn bin(&mut self, tag: u8, a: u32, b: u32) -> u32 {
        self.push(TOp::Bin(tag, a, b))
    }
}

#[derive(Clone, Copy, Default)]
struct Instr {
    tag: u8,
    out: u32,
    a: u32,
    b: u32,
}

struct MiniBound {
    off: Vec<usize>,
    instrs: Vec<Instr>,
    buf: Vec<f64>,
    m: usize,
}

/// Slot-reuse offset allocator copied from src/tape.rs `offsets`.
fn compute_offsets(
    ops: &[TOp],
    width: &[usize],
    dynamic: &[bool],
    outputs: &[u32],
) -> (Vec<usize>, usize) {
    let args = |op: &TOp| op.args().into_iter().flatten().map(|r| r as usize);
    let mut last = vec![usize::MAX; width.len()];
    for (i, op) in ops.iter().enumerate() {
        for r in args(op) {
            last[r] = i;
        }
    }
    for &r in outputs {
        last[r as usize] = usize::MAX;
    }
    let pool = |i| usize::from(width[i] != 1);
    let mut free = [usize::MAX; 2];
    let mut off = Vec::with_capacity(width.len());
    let mut total = 0usize;
    for (i, op) in ops.iter().enumerate() {
        let head = &mut free[pool(i)];
        if dynamic[i] && *head != usize::MAX {
            off.push(off[*head]);
            *head = last[*head];
        } else {
            off.push(total);
            total = total.saturating_add(width[i]);
        }
        for r in args(op) {
            if dynamic[r] && last[r] == i {
                last[r] = std::mem::replace(&mut free[pool(r)], r);
            }
        }
    }
    (off, total)
}

impl MiniBound {
    fn new(b: Builder, xs: &[f64], m: usize, outputs: &[u32]) -> (Self, Vec<f64>) {
        let n = b.ops.len();
        let mut width = vec![1usize; n];
        let mut dynamic = vec![false; n];
        for (i, op) in b.ops.iter().enumerate() {
            match *op {
                TOp::Var => width[i] = m,
                TOp::Param(_) => dynamic[i] = true,
                _ => {
                    for r in op.args().into_iter().flatten() {
                        width[i] = width[i].max(width[r as usize]);
                        dynamic[i] |= dynamic[r as usize];
                    }
                }
            }
        }
        let (off, total) = compute_offsets(&b.ops, &width, &dynamic, outputs);
        let mut buf = vec![0.0f64; total];
        for (i, op) in b.ops.iter().enumerate() {
            if let TOp::Var = op {
                let o = off[i];
                buf[o..o + m].copy_from_slice(&xs[..m]);
            }
        }
        let mut instrs = Vec::new();
        for (i, op) in b.ops.iter().enumerate() {
            if !dynamic[i] {
                continue;
            }
            let mut ins = Instr {
                out: off[i] as u32,
                ..Default::default()
            };
            match *op {
                TOp::Param(j) => {
                    ins.tag = T_PARAM;
                    ins.a = j;
                }
                TOp::Un(tag, a) => {
                    ins.tag = tag;
                    ins.a = encode_loc(off[a as usize], width[a as usize]);
                }
                TOp::Bin(tag, a, c) => {
                    ins.tag = tag;
                    ins.a = encode_loc(off[a as usize], width[a as usize]);
                    ins.b = encode_loc(off[c as usize], width[c as usize]);
                }
                TOp::Var => unreachable!(),
            }
            instrs.push(ins);
        }
        (
            MiniBound {
                off,
                instrs,
                buf,
                m,
            },
            b.theta,
        )
    }

    #[inline(never)]
    fn eval<const K: bool>(&mut self, theta: &[f64]) {
        let m = self.m;
        for ins in &self.instrs {
            run_one::<K>(&mut self.buf, *ins, theta, m);
        }
    }

    fn output(&self, reg: u32) -> &[f64] {
        let o = self.off[reg as usize];
        &self.buf[o..o + self.m]
    }
    fn buf_len(&self) -> usize {
        self.buf.len()
    }
}

/// run_one copied from src/tape.rs (subset of tags used by these shapes).
#[inline(always)]
fn run_one<const K: bool>(buf: &mut [f64], ins: Instr, theta: &[f64], m: usize) {
    let out = ins.out as usize;
    let (a, wa) = decode_loc(ins.a, m);
    let (b, wb) = decode_loc(ins.b, m);
    let args = [(a, wa), (b, wb)];
    let w = wa.max(wb);
    match ins.tag {
        1 => buf[out] = theta[a],
        3 => unary(buf, out, a, wa, |x| -x),
        5 => unary(buf, out, a, wa, exp_sel::<K>),
        7 => unary(buf, out, a, wa, sin_sel::<K>),
        8 => unary(buf, out, a, wa, cos_sel::<K>),
        22 => binary(buf, out, args, w, |x, y| x + y),
        24 => binary(buf, out, args, w, |x, y| x * y),
        _ => unreachable!(),
    }
}

// ------------------------------------------------------------ constants

const A_AMP: f64 = 1.7;
const A_DECAY: f64 = 0.3;
const A_FREQ: f64 = 2.0;

const FREQS: [f64; 25] = {
    let mut a = [0.0f64; 25];
    let mut i = 0;
    while i < 25 {
        a[i] = 0.4 + 0.31 * i as f64;
        i += 1;
    }
    a
};

/// 20 alternating ops: even k = mul by scalar, odd k = add scalar.
const CHAIN: [(bool, f64); 20] = {
    let muls = [0.98, 1.015, 0.99, 1.02, 0.985, 1.01, 0.995, 1.005, 0.98, 1.01];
    let mut a = [(true, 1.0f64); 20];
    let mut k = 0;
    while k < 20 {
        if k % 2 == 0 {
            a[k] = (true, muls[k / 2]);
        } else {
            a[k] = (false, -0.04 + 0.01 * (k / 2) as f64);
        }
        k += 1;
    }
    a
};

// ------------------------------------------------------------ tape shapes

fn build_a(xs: &[f64], m: usize) -> (MiniBound, Vec<f64>, u32, u32) {
    let mut b = Builder::default();
    let amp = b.param(A_AMP);
    let decay = b.param(A_DECAY);
    let freq = b.param(A_FREQ);
    let x = b.var();
    let ax = b.bin(T_MUL, decay, x);
    let neg = b.un(T_NEG, ax);
    let e0 = b.un(T_EXP, neg);
    let amp_e = b.bin(T_MUL, amp, e0);
    let u = b.bin(T_MUL, freq, x);
    let s = b.un(T_SIN, u);
    let c = b.un(T_COS, u);
    let f = b.bin(T_MUL, amp_e, s);
    let g = b.bin(T_MUL, amp_e, c);
    let df = b.bin(T_MUL, g, x);
    let (bound, theta) = MiniBound::new(b, xs, m, &[f, df]);
    (bound, theta, f, df)
}

fn build_b(xs: &[f64], m: usize) -> (MiniBound, Vec<f64>, u32) {
    let mut b = Builder::default();
    let x = b.var();
    let f0 = b.param(FREQS[0]);
    let t0 = b.bin(T_MUL, f0, x);
    let s0 = b.un(T_SIN, t0);
    let mut acc = s0;
    for &fr in &FREQS[1..] {
        let fp = b.param(fr);
        let t = b.bin(T_MUL, fp, x);
        let s = b.un(T_SIN, t);
        acc = b.bin(T_ADD, acc, s);
    }
    let (bound, theta) = MiniBound::new(b, xs, m, &[acc]);
    (bound, theta, acc)
}

fn build_c(xs: &[f64], m: usize) -> (MiniBound, Vec<f64>, u32) {
    let mut b = Builder::default();
    let x = b.var();
    let mut prev = x;
    for &(is_mul, v) in &CHAIN {
        let p = b.param(v);
        prev = if is_mul {
            b.bin(T_MUL, prev, p)
        } else {
            b.bin(T_ADD, prev, p)
        };
    }
    let (bound, theta) = MiniBound::new(b, xs, m, &[prev]);
    (bound, theta, prev)
}

// ------------------------------------------------- clean per-op variants
// Same ops, same pass count, same logical slot reuse; only the loop shape
// differs (disjoint named slices, no split_at_mut/input indirection).

#[inline(never)]
fn a_clean<const K: bool>(
    xs: &[f64],
    e1: &mut [f64],
    u: &mut [f64],
    s: &mut [f64],
    out_f: &mut [f64],
    out_df: &mut [f64],
) {
    for (d, &x) in e1.iter_mut().zip(xs) {
        *d = A_DECAY * x;
    }
    for v in e1.iter_mut() {
        *v = -*v;
    }
    for v in e1.iter_mut() {
        *v = exp_sel::<K>(*v);
    }
    for v in e1.iter_mut() {
        *v = A_AMP * *v;
    }
    for (d, &x) in u.iter_mut().zip(xs) {
        *d = A_FREQ * x;
    }
    for (d, &x) in s.iter_mut().zip(u.iter()) {
        *d = sin_sel::<K>(x);
    }
    for ((d, &e), &sv) in out_f.iter_mut().zip(e1.iter()).zip(s.iter()) {
        *d = e * sv;
    }
    for v in u.iter_mut() {
        *v = cos_sel::<K>(*v);
    }
    // s no longer needed after f: reuse it for g = e*cos.
    for ((d, &e), &cv) in s.iter_mut().zip(e1.iter()).zip(u.iter()) {
        *d = e * cv;
    }
    for ((d, &g), &x) in out_df.iter_mut().zip(s.iter()).zip(xs) {
        *d = g * x;
    }
}

#[inline(never)]
fn b_clean<const K: bool>(xs: &[f64], acc: &mut [f64], tmp: &mut [f64]) {
    for (d, &x) in acc.iter_mut().zip(xs) {
        *d = FREQS[0] * x;
    }
    for v in acc.iter_mut() {
        *v = sin_sel::<K>(*v);
    }
    for &fr in &FREQS[1..] {
        for (d, &x) in tmp.iter_mut().zip(xs) {
            *d = fr * x;
        }
        for v in tmp.iter_mut() {
            *v = sin_sel::<K>(*v);
        }
        for (d, &a) in acc.iter_mut().zip(tmp.iter()) {
            *d += a;
        }
    }
}

#[inline(never)]
fn c_clean(xs: &[f64], buf1: &mut [f64], out: &mut [f64]) {
    let mut res: &mut [f64] = buf1;
    let mut other: &mut [f64] = out;
    {
        let &(is_mul, v) = &CHAIN[0];
        debug_assert!(is_mul);
        for (d, &x) in res.iter_mut().zip(xs) {
            *d = x * v;
        }
    }
    for &(is_mul, v) in &CHAIN[1..] {
        if is_mul {
            for (d, &s) in other.iter_mut().zip(res.iter()) {
                *d = s * v;
            }
        } else {
            for (d, &s) in other.iter_mut().zip(res.iter()) {
                *d = s + v;
            }
        }
        std::mem::swap(&mut res, &mut other);
    }
    // After 20 ops (index 19 last written to `other` then swapped into
    // `res`), the result lives in whichever slice `other`'s partner was;
    // the caller reads `out`, so ensure parity by construction: op19
    // writes to the slice that is `out` after the final swap. Guard with
    // a copy only if needed - instead handle by swapping roles upfront if
    // parity is wrong. CHAIN has 20 entries: writes alternate
    // buf1,out,buf1,... op19 -> out-slice. `res` now points at out-slice.
    let _ = res;
}

// ------------------------------------------------------- fused variants

#[inline(never)]
fn a_fused<const K: bool>(xs: &[f64], out_f: &mut [f64], out_df: &mut [f64]) {
    for ((d1, d2), &x) in out_f
        .iter_mut()
        .zip(out_df.iter_mut())
        .zip(xs.iter())
    {
        let ax = A_DECAY * x;
        let e = A_AMP * exp_sel::<K>(-ax);
        let u = A_FREQ * x;
        let (s, c) = sincos_sel::<K>(u);
        *d1 = e * s;
        *d2 = (e * c) * x;
    }
}

#[inline(never)]
fn b_fused_row<const K: bool>(xs: &[f64], out: &mut [f64]) {
    for (d, &x) in out.iter_mut().zip(xs) {
        let mut acc = sin_sel::<K>(FREQS[0] * x);
        for j in 1..25 {
            acc += sin_sel::<K>(FREQS[j] * x);
        }
        *d = acc;
    }
}

#[inline(never)]
fn b_fused_term<const K: bool>(xs: &[f64], acc: &mut [f64]) {
    for (d, &x) in acc.iter_mut().zip(xs) {
        *d = sin_sel::<K>(FREQS[0] * x);
    }
    for j in 1..25 {
        let fr = FREQS[j];
        for (d, &x) in acc.iter_mut().zip(xs) {
            *d = *d + sin_sel::<K>(fr * x);
        }
    }
}

#[inline(never)]
fn c_fused(xs: &[f64], out: &mut [f64]) {
    for (d, &x) in out.iter_mut().zip(xs) {
        let mut y = x;
        for k in 0..20 {
            let (is_mul, v) = CHAIN[k];
            if is_mul {
                y *= v;
            } else {
                y += v;
            }
        }
        *d = y;
    }
}

// ------------------------------------------------------ indirection tax

// Concrete kernels (no fn-pointer parameter: an indirect call per element
// would scalarise both sides and hide the loop-shape effect being priced).
#[inline(never)]
fn tax_tape_sin(buf: &mut [f64], m: usize) {
    unary(buf, m, 0, m, sin_k);
}
#[inline(never)]
fn tax_clean_zip_sin(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = sin_k(s);
    }
}
#[inline(never)]
fn tax_clean_idx_sin(xs: &[f64], out: &mut [f64]) {
    for i in 0..xs.len() {
        out[i] = sin_k(xs[i]);
    }
}
#[inline(never)]
fn tax_tape_exp(buf: &mut [f64], m: usize) {
    unary(buf, m, 0, m, exp_k);
}
#[inline(never)]
fn tax_clean_zip_exp(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = exp_k(s);
    }
}
#[inline(never)]
fn tax_clean_idx_exp(xs: &[f64], out: &mut [f64]) {
    for i in 0..xs.len() {
        out[i] = exp_k(xs[i]);
    }
}
#[inline(never)]
fn tax_tape_mul(buf: &mut [f64], m: usize) {
    // layout: slot0 xs (m), slot m dst (m), scalar at 2m
    binary(buf, m, [(0, m), (2 * m, 1)], m, |x, y| x * y);
}
#[inline(never)]
fn tax_clean_zip_mul(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = s * 1.7;
    }
}
#[inline(never)]
fn tax_clean_idx_mul(xs: &[f64], out: &mut [f64]) {
    for i in 0..xs.len() {
        out[i] = xs[i] * 1.7;
    }
}
#[inline(never)]
fn tax_tape_add(buf: &mut [f64], m: usize) {
    binary(buf, 2 * m, [(0, m), (m, m)], m, |x, y| x + y);
}
#[inline(never)]
fn tax_clean_zip_add(xs: &[f64], ys: &[f64], out: &mut [f64]) {
    for ((d, &x), &y) in out.iter_mut().zip(xs).zip(ys) {
        *d = x + y;
    }
}
#[inline(never)]
fn tax_clean_idx_add(xs: &[f64], ys: &[f64], out: &mut [f64]) {
    for i in 0..xs.len() {
        out[i] = xs[i] + ys[i];
    }
}

// ---------------------------------------------------------------- harness

#[derive(Clone)]
struct Row {
    shape: String,
    m: usize,
    strategy: String,
    variant: String,
    ns_per_row: f64,
}

fn bench<F: FnMut() -> f64>(
    rows: &mut Vec<Row>,
    shape: &str,
    m: usize,
    strategy: &str,
    variant: &str,
    mut f: F,
) {
    let mut sink = 0.0f64;
    sink += f();
    sink += f();
    // Calibrate reps so one timed round takes >= 30 ms.
    let mut reps = 1usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..reps {
            sink += f();
        }
        let el = t0.elapsed().as_secs_f64();
        if el >= 0.030 || reps >= (1 << 22) {
            break;
        }
        reps *= 2;
    }
    let mut best = f64::INFINITY;
    for _ in 0..4 {
        let t0 = Instant::now();
        for _ in 0..reps {
            sink += f();
        }
        best = best.min(t0.elapsed().as_secs_f64());
    }
    black_box(sink);
    let ns = best * 1e9 / (reps as f64 * m as f64);
    println!("{shape:10} m={m:<7} {strategy:14} {variant:7} {ns:9.3} ns/row");
    rows.push(Row {
        shape: shape.to_string(),
        m,
        strategy: strategy.to_string(),
        variant: variant.to_string(),
        ns_per_row: ns,
    });
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

fn make_xs(m: usize) -> Vec<f64> {
    if m == 1 {
        return vec![0.0];
    }
    (0..m).map(|i| 10.0 * i as f64 / (m - 1) as f64).collect()
}

fn checksum(v: &[f64]) -> f64 {
    v[0] + v[v.len() / 2] + v[v.len() - 1]
}

// ------------------------------------------------------------------- main

fn main() {
    println!("fusion vs per-op tape passes (src/tape.rs model)");
    println!("machine: Apple M5 Pro, L1D=64KB, L2=8MB (sysctl), generic aarch64 release");
    println!("x86 gate differs: L1D 32-48KB, smaller per-core L2, no FMA contraction");
    println!("ns/row = ns per observation (m rows per eval); B has 25 trig/row");
    println!();

    let sizes = [100usize, 500, 5000, 50000];
    let mut rows: Vec<Row> = Vec::new();

    // ---- correctness spot-checks at m=500
    {
        let m = 500;
        let xs = make_xs(m);
        // A
        let (mut tape, theta, fr, dr) = build_a(&xs, m);
        tape.eval::<false>(&theta);
        let mut of = vec![0.0; m];
        let mut od = vec![0.0; m];
        a_fused::<false>(&xs, &mut of, &mut od);
        let d_libm = max_diff(&of, tape.output(fr)).max(max_diff(&od, tape.output(dr)));
        tape.eval::<true>(&theta);
        let tf: Vec<f64> = tape.output(fr).to_vec();
        let td: Vec<f64> = tape.output(dr).to_vec();
        let mut ofk = vec![0.0; m];
        let mut odk = vec![0.0; m];
        a_fused::<true>(&xs, &mut ofk, &mut odk);
        let d_kern = max_diff(&ofk, &tf).max(max_diff(&odk, &td));
        let d_kvl = max_diff(&ofk, &of).max(max_diff(&odk, &od));
        println!("check A libm fused-vs-perop {d_libm:.3e}  kern fused-vs-perop {d_kern:.3e}  kern-vs-libm {d_kvl:.3e}");
        {
            let mut e1 = vec![0.0; m];
            let mut uu = vec![0.0; m];
            let mut ss = vec![0.0; m];
            let mut ocf = vec![0.0; m];
            let mut ocd = vec![0.0; m];
            a_clean::<true>(&xs, &mut e1, &mut uu, &mut ss, &mut ocf, &mut ocd);
            let d = max_diff(&ocf, &tf).max(max_diff(&ocd, &td));
            println!("check A clean-vs-perop kern {d:.3e}");
        }
        // B
        let (mut tapeb, thetab, accr) = build_b(&xs, m);
        tapeb.eval::<false>(&thetab);
        let mut orow = vec![0.0; m];
        let mut oterm = vec![0.0; m];
        b_fused_row::<false>(&xs, &mut orow);
        b_fused_term::<false>(&xs, &mut oterm);
        let db_libm = max_diff(&orow, tapeb.output(accr)).max(max_diff(&oterm, tapeb.output(accr)));
        tapeb.eval::<true>(&thetab);
        let tb: Vec<f64> = tapeb.output(accr).to_vec();
        b_fused_row::<true>(&xs, &mut orow);
        b_fused_term::<true>(&xs, &mut oterm);
        let db_kern = max_diff(&orow, &tb).max(max_diff(&oterm, &tb));
        println!("check B libm fused-vs-perop {db_libm:.3e}  kern fused-vs-perop {db_kern:.3e}");
        {
            let mut accc = vec![0.0; m];
            let mut tmpc = vec![0.0; m];
            b_clean::<true>(&xs, &mut accc, &mut tmpc);
            println!("check B clean-vs-perop kern {:.3e}", max_diff(&accc, &tb));
        }
        // C
        let (mut tapec, thetac, outr) = build_c(&xs, m);
        tapec.eval::<false>(&thetac);
        let mut oc = vec![0.0; m];
        c_fused(&xs, &mut oc);
        let dc = max_diff(&oc, tapec.output(outr));
        println!("check C fused-vs-perop {dc:.3e}");
        {
            let mut b1 = vec![0.0; m];
            let mut oclean = vec![0.0; m];
            c_clean(&xs, &mut b1, &mut oclean);
            println!("check C clean-vs-perop {:.3e}", max_diff(&oclean, tapec.output(outr)));
        }
        println!();
    }

    // ---- main grid
    for &m in &sizes {
        let xs = make_xs(m);
        // Shape A
        {
            let (mut tape, theta, fr, dr) = build_a(&xs, m);
            println!(
                "-- A m={m} tape buf {} slots ({:.0} KB) instrs {}",
                tape.buf_len() / m,
                tape.buf_len() as f64 * 8.0 / 1024.0,
                tape.instrs.len()
            );
            bench(&mut rows, "A", m, "perop-tape", "libm", || {
                tape.eval::<false>(&theta);
                black_box(checksum(tape.output(fr)) + checksum(tape.output(dr)))
            });
            bench(&mut rows, "A", m, "perop-tape", "kern", || {
                tape.eval::<true>(&theta);
                black_box(checksum(tape.output(fr)) + checksum(tape.output(dr)))
            });
            let mut e1 = vec![0.0; m];
            let mut u = vec![0.0; m];
            let mut s = vec![0.0; m];
            let mut of = vec![0.0; m];
            let mut od = vec![0.0; m];
            bench(&mut rows, "A", m, "perop-clean", "libm", || {
                a_clean::<false>(&xs, &mut e1, &mut u, &mut s, &mut of, &mut od);
                black_box(checksum(&of) + checksum(&od))
            });
            bench(&mut rows, "A", m, "perop-clean", "kern", || {
                a_clean::<true>(&xs, &mut e1, &mut u, &mut s, &mut of, &mut od);
                black_box(checksum(&of) + checksum(&od))
            });
            bench(&mut rows, "A", m, "fused", "libm", || {
                a_fused::<false>(&xs, &mut of, &mut od);
                black_box(checksum(&of) + checksum(&od))
            });
            bench(&mut rows, "A", m, "fused", "kern", || {
                a_fused::<true>(&xs, &mut of, &mut od);
                black_box(checksum(&of) + checksum(&od))
            });
        }
        // Shape B
        {
            let (mut tape, theta, accr) = build_b(&xs, m);
            println!(
                "-- B m={m} tape buf {} slots ({:.0} KB) instrs {}",
                tape.buf_len() / m,
                tape.buf_len() as f64 * 8.0 / 1024.0,
                tape.instrs.len()
            );
            bench(&mut rows, "B", m, "perop-tape", "libm", || {
                tape.eval::<false>(&theta);
                black_box(checksum(tape.output(accr)))
            });
            bench(&mut rows, "B", m, "perop-tape", "kern", || {
                tape.eval::<true>(&theta);
                black_box(checksum(tape.output(accr)))
            });
            let mut acc = vec![0.0; m];
            let mut tmp = vec![0.0; m];
            bench(&mut rows, "B", m, "perop-clean", "libm", || {
                b_clean::<false>(&xs, &mut acc, &mut tmp);
                black_box(checksum(&acc))
            });
            bench(&mut rows, "B", m, "perop-clean", "kern", || {
                b_clean::<true>(&xs, &mut acc, &mut tmp);
                black_box(checksum(&acc))
            });
            bench(&mut rows, "B", m, "fused-row", "libm", || {
                b_fused_row::<false>(&xs, &mut acc);
                black_box(checksum(&acc))
            });
            bench(&mut rows, "B", m, "fused-row", "kern", || {
                b_fused_row::<true>(&xs, &mut acc);
                black_box(checksum(&acc))
            });
            bench(&mut rows, "B", m, "fused-term", "libm", || {
                b_fused_term::<false>(&xs, &mut acc);
                black_box(checksum(&acc))
            });
            bench(&mut rows, "B", m, "fused-term", "kern", || {
                b_fused_term::<true>(&xs, &mut acc);
                black_box(checksum(&acc))
            });
        }
        // Shape C
        {
            let (mut tape, theta, outr) = build_c(&xs, m);
            println!(
                "-- C m={m} tape buf {} slots ({:.0} KB) instrs {}",
                tape.buf_len() / m,
                tape.buf_len() as f64 * 8.0 / 1024.0,
                tape.instrs.len()
            );
            bench(&mut rows, "C", m, "perop-tape", "-", || {
                tape.eval::<false>(&theta);
                black_box(checksum(tape.output(outr)))
            });
            let mut b1 = vec![0.0; m];
            let mut oc = vec![0.0; m];
            bench(&mut rows, "C", m, "perop-clean", "-", || {
                c_clean(&xs, &mut b1, &mut oc);
                black_box(checksum(&oc))
            });
            bench(&mut rows, "C", m, "fused", "-", || {
                c_fused(&xs, &mut oc);
                black_box(checksum(&oc))
            });
        }
        println!();
    }

    // ---- indirection tax: single ops, tape vs clean
    println!("== indirection tax (single op per eval) ==");
    for &m in &sizes {
        let xs = make_xs(m);
        let ys: Vec<f64> = xs.iter().map(|x| x * 0.5 + 0.3).collect();
        let mut out = vec![0.0f64; m];
        // sin kernel unary
        let mut buf = vec![0.0f64; 2 * m];
        buf[..m].copy_from_slice(&xs);
        bench(&mut rows, "TAX-sin", m, "tape", "kern", || {
            tax_tape_sin(&mut buf, m);
            black_box(checksum(&buf[m..]))
        });
        bench(&mut rows, "TAX-sin", m, "clean-zip", "kern", || {
            tax_clean_zip_sin(&xs, &mut out);
            black_box(checksum(&out))
        });
        bench(&mut rows, "TAX-sin", m, "clean-idx", "kern", || {
            tax_clean_idx_sin(&xs, &mut out);
            black_box(checksum(&out))
        });
        // exp kernel unary
        bench(&mut rows, "TAX-exp", m, "tape", "kern", || {
            tax_tape_exp(&mut buf, m);
            black_box(checksum(&buf[m..]))
        });
        bench(&mut rows, "TAX-exp", m, "clean-zip", "kern", || {
            tax_clean_zip_exp(&xs, &mut out);
            black_box(checksum(&out))
        });
        bench(&mut rows, "TAX-exp", m, "clean-idx", "kern", || {
            tax_clean_idx_exp(&xs, &mut out);
            black_box(checksum(&out))
        });
        // mul by scalar
        let mut bufm = vec![0.0f64; 2 * m + 1];
        bufm[..m].copy_from_slice(&xs);
        bufm[2 * m] = 1.7;
        bench(&mut rows, "TAX-mul", m, "tape", "-", || {
            tax_tape_mul(&mut bufm, m);
            black_box(checksum(&bufm[m..2 * m]))
        });
        bench(&mut rows, "TAX-mul", m, "clean-zip", "-", || {
            tax_clean_zip_mul(&xs, &mut out);
            black_box(checksum(&out))
        });
        bench(&mut rows, "TAX-mul", m, "clean-idx", "-", || {
            tax_clean_idx_mul(&xs, &mut out);
            black_box(checksum(&out))
        });
        // add vec+vec
        let mut bufa = vec![0.0f64; 3 * m];
        bufa[..m].copy_from_slice(&xs);
        bufa[m..2 * m].copy_from_slice(&ys);
        bench(&mut rows, "TAX-add", m, "tape", "-", || {
            tax_tape_add(&mut bufa, m);
            black_box(checksum(&bufa[2 * m..]))
        });
        bench(&mut rows, "TAX-add", m, "clean-zip", "-", || {
            tax_clean_zip_add(&xs, &ys, &mut out);
            black_box(checksum(&out))
        });
        bench(&mut rows, "TAX-add", m, "clean-idx", "-", || {
            tax_clean_idx_add(&xs, &ys, &mut out);
            black_box(checksum(&out))
        });
        println!();
    }

    // ---- extra DRAM probe (m=500000: 4 MB/register, working sets > L2)
    println!("== DRAM probe m=500000 (extra, beyond the 100..50000 grid) ==");
    {
        let m = 500_000usize;
        let xs = make_xs(m);
        let (mut tape, theta, fr, dr) = build_a(&xs, m);
        println!(
            "-- A-DRAM tape buf {} slots ({:.0} KB)",
            tape.buf_len() / m,
            tape.buf_len() as f64 * 8.0 / 1024.0
        );
        let mut of = vec![0.0; m];
        let mut od = vec![0.0; m];
        bench(&mut rows, "A", m, "perop-tape", "libm", || {
            tape.eval::<false>(&theta);
            black_box(checksum(tape.output(fr)) + checksum(tape.output(dr)))
        });
        bench(&mut rows, "A", m, "fused", "libm", || {
            a_fused::<false>(&xs, &mut of, &mut od);
            black_box(checksum(&of) + checksum(&od))
        });
        bench(&mut rows, "A", m, "perop-tape", "kern", || {
            tape.eval::<true>(&theta);
            black_box(checksum(tape.output(fr)) + checksum(tape.output(dr)))
        });
        bench(&mut rows, "A", m, "fused", "kern", || {
            a_fused::<true>(&xs, &mut of, &mut od);
            black_box(checksum(&of) + checksum(&od))
        });
        let (mut tapec, thetac, outr) = build_c(&xs, m);
        println!(
            "-- C-DRAM tape buf {} slots ({:.0} KB)",
            tapec.buf_len() / m,
            tapec.buf_len() as f64 * 8.0 / 1024.0
        );
        let mut oc = vec![0.0; m];
        bench(&mut rows, "C", m, "perop-tape", "-", || {
            tapec.eval::<false>(&thetac);
            black_box(checksum(tapec.output(outr)))
        });
        bench(&mut rows, "C", m, "fused", "-", || {
            c_fused(&xs, &mut oc);
            black_box(checksum(&oc))
        });
        let (mut tapeb, thetab, accr) = build_b(&xs, m);
        println!(
            "-- B-DRAM tape buf {} slots ({:.0} KB)",
            tapeb.buf_len() / m,
            tapeb.buf_len() as f64 * 8.0 / 1024.0
        );
        let mut acc = vec![0.0; m];
        bench(&mut rows, "B", m, "perop-tape", "libm", || {
            tapeb.eval::<false>(&thetab);
            black_box(checksum(tapeb.output(accr)))
        });
        bench(&mut rows, "B", m, "fused-row", "libm", || {
            b_fused_row::<false>(&xs, &mut acc);
            black_box(checksum(&acc))
        });
        bench(&mut rows, "B", m, "fused-term", "libm", || {
            b_fused_term::<false>(&xs, &mut acc);
            black_box(checksum(&acc))
        });
        bench(&mut rows, "B", m, "perop-tape", "kern", || {
            tapeb.eval::<true>(&thetab);
            black_box(checksum(tapeb.output(accr)))
        });
        bench(&mut rows, "B", m, "fused-row", "kern", || {
            b_fused_row::<true>(&xs, &mut acc);
            black_box(checksum(&acc))
        });
        bench(&mut rows, "B", m, "fused-term", "kern", || {
            b_fused_term::<true>(&xs, &mut acc);
            black_box(checksum(&acc))
        });
    }

    // ---- ratios vs perop-tape (same variant)
    println!();
    println!("== ratios vs perop-tape (same variant; <1 fused/clean wins) ==");
    let lookup = |shape: &str, m: usize, strat: &str, var: &str| -> Option<f64> {
        rows.iter()
            .find(|r| r.shape == shape && r.m == m && r.strategy == strat && r.variant == var)
            .map(|r| r.ns_per_row)
    };
    for &m in &[100usize, 500, 5000, 50000, 500_000] {
        for var in ["libm", "kern"] {
            if let Some(base) = lookup("A", m, "perop-tape", var) {
                let f = lookup("A", m, "fused", var).unwrap_or(f64::NAN);
                let c = lookup("A", m, "perop-clean", var).unwrap_or(f64::NAN);
                println!(
                    "A m={m:<7} {var:5} fused/perop-tape {:.3}   clean/perop-tape {}",
                    f / base,
                    if c.is_nan() {
                        "-".to_string()
                    } else {
                        format!("{:.3}", c / base)
                    }
                );
            }
        }
        for var in ["libm", "kern"] {
            if let Some(base) = lookup("B", m, "perop-tape", var) {
                let fr = lookup("B", m, "fused-row", var).unwrap_or(f64::NAN);
                let ft = lookup("B", m, "fused-term", var).unwrap_or(f64::NAN);
                let c = lookup("B", m, "perop-clean", var).unwrap_or(f64::NAN);
                println!(
                    "B m={m:<7} {var:5} row/tape {:.3}  term/tape {:.3}  clean/tape {}",
                    fr / base,
                    ft / base,
                    if c.is_nan() {
                        "-".to_string()
                    } else {
                        format!("{:.3}", c / base)
                    }
                );
            }
        }
        if let Some(base) = lookup("C", m, "perop-tape", "-") {
            let f = lookup("C", m, "fused", "-").unwrap_or(f64::NAN);
            let c = lookup("C", m, "perop-clean", "-").unwrap_or(f64::NAN);
            println!(
                "C m={m:<7}       fused/tape {:.3}   clean/tape {}",
                f / base,
                if c.is_nan() {
                    "-".to_string()
                } else {
                    format!("{:.3}", c / base)
                }
            );
        }
    }
    for op in ["TAX-sin", "TAX-exp", "TAX-mul", "TAX-add"] {
        for &m in &sizes {
            let var = if op == "TAX-sin" || op == "TAX-exp" {
                "kern"
            } else {
                "-"
            };
            if let Some(base) = lookup(op, m, "tape", var) {
                let cz = lookup(op, m, "clean-zip", var).unwrap_or(f64::NAN);
                let ci = lookup(op, m, "clean-idx", var).unwrap_or(f64::NAN);
                println!(
                    "{op} m={m:<7} clean-zip/tape {:.3}  clean-idx/tape {:.3}",
                    cz / base,
                    ci / base
                );
            }
        }
    }
    black_box(&rows);
}
