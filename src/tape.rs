//! Vectorised expression tapes.
//!
//! A [`Program`] is a straight-line list of operations in SSA form (register `i` holds the
//! result of op `i`; operands always refer to earlier registers), exported from SymPy after
//! common-subexpression elimination. Registers are either scalars (no data dependence) or
//! vectors of length `m` (one value per observation).
//!
//! Binding a program to data ([`Bound`]) fixes widths and buffer offsets and evaluates every
//! parameter-independent register once (data columns, `cos(k*pi*x)`, constants), so each
//! evaluation only executes the parameter-dependent ops, over one contiguous buffer.
//!
//! Outputs are lists of registers: a single register (broadcast to `m` if scalar), or `m`
//! scalar registers, one per row (residual-vector problems such as MGH).

use std::sync::Arc;

use crate::expr::Graph;
use crate::special::{expwerfc, sign, step, wrap};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Un {
    Neg,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Tanh,
    Sinh,
    Cosh,
    Atan,
    Asin,
    Acos,
    Abs,
    Sign,
    Erf,
    Erfc,
    Step,
    Wrap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    /// a·b, but 0 wherever a is 0, even when b is not finite (0 · ∞ is 0 here).
    MulZ,
    Div,
    Pow,
    Max,
    Min,
    Atan2,
    ExpWErfc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op<C = f64> {
    Const(C),
    Var(u32),
    Param(u32),
    Un(Un, u32),
    Bin(Bin, u32, u32),
    PowI(u32, i32),
}

impl Op {
    fn args(&self) -> [Option<u32>; 2] {
        match *self {
            Self::Const(_) | Self::Var(_) | Self::Param(_) => [None, None],
            Self::Bin(_, a, b) => [Some(a), (a != b).then_some(b)],
            Self::Un(_, a) | Self::PowI(a, _) => [Some(a), None],
        }
    }
}

#[derive(Clone, Debug)]
pub struct Program {
    pub ops: Vec<Op>,
    pub outputs: Vec<Vec<u32>>,
}

impl Program {
    pub(crate) fn nonlinear_derivatives(
        g: &Graph,
        grads: &[u32],
        linear: &[usize],
    ) -> Option<Arc<Self>> {
        if linear.len() < 4 || linear.len() == grads.len() {
            return None;
        }
        let outputs: Vec<_> = grads
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(j, derivative)| (!linear.contains(&j)).then_some(derivative))
            .collect();
        Some(Arc::new(g.program(&outputs)))
    }
}

/// A program bound to data: widths, offsets and pre-evaluated static registers.
#[derive(Clone, Debug)]
pub struct Bound {
    program: Arc<Program>,
    off: Vec<usize>,
    width: Vec<usize>,
    instrs: Vec<Instr>, // parameter-dependent ops, pre-decoded, in order
    buf: Vec<f64>,
    m: usize,
    /// `order-policy` only: some Var column sampled non-monotonic at bind
    /// time (mono < `ORDER_POLICY_MONO_THRESHOLD`), so dynamic Sin/Cos/Exp
    /// instructions carry the use-kernel tag bit (see [`Instr`]).
    #[cfg(feature = "order-policy")]
    kernel_mode: bool,
    #[cfg(feature = "fuse-trivial")]
    plan: Vec<Plan>,
}

/// One parameter-dependent op, pre-decoded at bind time.
///
/// `tag` selects the operation: 0 Const, 1 Param, 2 PowI, 3..=21 Un and
/// 22..=31 Bin, both in enum declaration order, plus 32 = fused Log1p
/// (`fast-log` only: `Log(Add(Const(1.0), t))` decoded against t's register;
/// the Add instruction itself stays in the stream) and 33 = fused SinCos
/// (`fused-sincos` only: placed where the Sin was, `out` = sin slot, `b` =
/// cos slot raw offset, `a` = shared operand; the Cos instruction is
/// dropped). Bit 64 (`order-policy` only, Sin/Cos/Exp tags 7/8/5 of a
/// dynamic instruction on a shuffled bound) marks "run the branchless
/// kernel via `unary_selected`"; `run_one` matches `tag & 63` and reads
/// the bit for its per-op selection. It is never set on static
/// (parameter-independent) instructions, which stay exact libm at bind.
/// `out` is the destination
/// buffer offset; `a`/`b` are operand locations ([`encode_loc`]), except
/// that Param stores its theta index in `a` and PowI stores its exponent
/// bits in `b`; `c` holds a Const value.
#[derive(Clone, Copy, Debug, Default)]
struct Instr {
    tag: u8,
    out: u32,
    a: u32,
    b: u32,
    c: f64,
}

/// Top bit of an operand location: the operand is a scalar (width 1).
/// Otherwise its width is `m`; widths are only 1 or `m`, by propagation
/// in [`Bound::new`], so one bit recovers the width exactly.
const SCALAR: u32 = 1 << 31;
pub(crate) const MAX_SLOTS: usize = SCALAR as usize;

fn encode_loc(abs: usize, width: usize) -> u32 {
    debug_assert!(abs < SCALAR as usize);
    abs as u32 | (SCALAR * u32::from(width == 1))
}

fn decode_loc(loc: u32, m: usize) -> (usize, usize) {
    let abs = (loc & !SCALAR) as usize;
    let w = if loc & SCALAR != 0 { 1 } else { m };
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

/// Selected-impl form of [`unary`] for the fastmath ops. `use_kernel` is
/// the per-instruction selection point (today the compile-time fast-*
/// feature via `cfg!()` at the call site; a future per-Bound sortedness
/// bit computed at bind time would AND into this same argument — selection
/// is per instruction, never per element). Kernel mode: the branchless
/// kernel runs over every lane in a first loop of exactly `unary`'s shape
/// (same `split_at_mut` + `input` plumbing, so auto-vectorisation is
/// preserved — measured necessity in bench/trigexplore alias.rs), then a
/// scan recomputes only the lanes `needs` flags with the exact function.
/// The libm call lives in the scan, never in the kernel loop: a
/// per-element fallback branch there scalarises the whole loop.
/// Disjointness (dst vs src) comes from the same `split_at_mut` split
/// `unary` uses, so the scan can re-read inputs after the kernel pass
/// without any offset arithmetic. Exact mode is plain `unary(exact)`.
#[inline(always)]
// Mirrors unary's slice/operand layout plus the kernel/needs/exact selection triple on the hot path.
#[allow(clippy::too_many_arguments)]
fn unary_selected(
    buf: &mut [f64],
    out: usize,
    a: usize,
    w: usize,
    kernel: impl Fn(f64) -> f64,
    needs: impl Fn(f64) -> bool,
    exact: impl Fn(f64) -> f64,
    use_kernel: bool,
) {
    if !use_kernel {
        unary(buf, out, a, w, exact);
        return;
    }
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    let src = input(pre, post, w, (a, w));
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = kernel(s);
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        if needs(s) {
            *d = exact(s);
        }
    }
}

/// Selected-impl form of [`binary`] for pow, with the same two-loop
/// structure as [`unary_selected`]: every broadcast shape runs the
/// branchless kernel first, then the scan re-derives each lane's operands
/// from the retained input slices and recomputes flagged lanes exactly.
/// Exact mode is plain `binary(exact)`.
#[inline(always)]
// Mirrors binary's slice/operand layout plus the kernel/needs/exact selection triple on the hot path.
#[allow(clippy::too_many_arguments)]
fn binary_selected(
    buf: &mut [f64],
    out: usize,
    [(a, wa), (b, wb)]: [(usize, usize); 2],
    w: usize,
    kernel: impl Fn(f64, f64) -> f64,
    needs: impl Fn(f64, f64) -> bool,
    exact: impl Fn(f64, f64) -> f64,
    use_kernel: bool,
) {
    if !use_kernel {
        binary(buf, out, [(a, wa), (b, wb)], w, exact);
        return;
    }
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    let a = input(pre, post, w, (a, wa));
    let b = input(pre, post, w, (b, wb));
    match (wa == 1, wb == 1) {
        (true, true) => dst[0] = kernel(a[0], b[0]),
        (true, false) => {
            let x = a[0];
            for (d, &y) in dst.iter_mut().zip(b) {
                *d = kernel(x, y);
            }
        }
        (false, true) => {
            let y = b[0];
            for (d, &x) in dst.iter_mut().zip(a) {
                *d = kernel(x, y);
            }
        }
        (false, false) => {
            for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
                *d = kernel(x, y);
            }
        }
    }
    match (wa == 1, wb == 1) {
        (true, true) => {
            if needs(a[0], b[0]) {
                dst[0] = exact(a[0], b[0]);
            }
        }
        (true, false) => {
            let x = a[0];
            for (d, &y) in dst.iter_mut().zip(b) {
                if needs(x, y) {
                    *d = exact(x, y);
                }
            }
        }
        (false, true) => {
            let y = b[0];
            for (d, &x) in dst.iter_mut().zip(a) {
                if needs(x, y) {
                    *d = exact(x, y);
                }
            }
        }
        (false, false) => {
            for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
                if needs(x, y) {
                    *d = exact(x, y);
                }
            }
        }
    }
}

/// Fused SinCos over `w` lanes: compute the (sin, cos) pair once per lane
/// and write both output slots. All three segments (sin dst, cos dst,
/// operand src) have width `w` and are pairwise disjoint — the allocator
/// never assigns one offset to two simultaneously live registers, and the
/// pairing scan additionally requires the two output offsets to differ —
/// so a three-way `split_at_mut` in buffer order gives the same
/// provable-disjointness shape (hence vectorisation) as [`unary`].
#[inline(always)]
fn sincos(buf: &mut [f64], out_sin: usize, out_cos: usize, a: usize, w: usize) {
    if w == 0 {
        return;
    }
    debug_assert!(out_sin != out_cos && out_sin != a && out_cos != a);
    // The three segments in buffer order; kind: 0 sin, 1 cos, 2 operand.
    let mut order = [(out_sin, 0usize), (out_cos, 1usize), (a, 2usize)];
    order.sort_by_key(|&(p, _)| p);
    let (p0, p1, p2) = (order[0].0, order[1].0, order[2].0);
    let (_, tail) = buf.split_at_mut(p0);
    let (piece0, tail) = tail.split_at_mut(w);
    let (_, tail) = tail.split_at_mut(p1 - (p0 + w));
    let (piece1, tail) = tail.split_at_mut(w);
    let (_, tail) = tail.split_at_mut(p2 - (p1 + w));
    let (piece2, _) = tail.split_at_mut(w);
    let (dst_sin, dst_cos, src): (&mut [f64], &mut [f64], &[f64]) =
        match (order[0].1, order[1].1, order[2].1) {
            (0, 1, 2) => (piece0, piece1, piece2),
            (0, 2, 1) => (piece0, piece2, piece1),
            (1, 0, 2) => (piece1, piece0, piece2),
            (1, 2, 0) => (piece2, piece0, piece1),
            (2, 0, 1) => (piece1, piece2, piece0),
            (2, 1, 0) => (piece2, piece1, piece0),
            _ => unreachable!(),
        };
    for ((d_sin, d_cos), &x) in dst_sin.iter_mut().zip(dst_cos.iter_mut()).zip(src.iter()) {
        let (s, c) = crate::trig::sincos_eval(x);
        *d_sin = s;
        *d_cos = c;
    }
}

/// Decode-time fused SinCos pairing (`fused-sincos` feature; see [`Instr`]).
///
/// Scan of the decoded dynamic stream, left to right. A `Cos` instruction
/// pairs with the most recent unpaired earlier `Sin` whose encoded operand
/// location `a` is identical (same buffer offset and same scalar bit, hence
/// same width). Placement is at the Sin: that instruction becomes tag 33
/// writing both slots, and the Cos instruction is dropped. Placing it at
/// the Cos instead would starve any sin consumer between the two (the
/// common fj-tape shape: the f section consumes sin before the gradient
/// section computes cos).
///
/// Liveness/conservatism rule (identical offsets are kept; nothing is
/// renumbered). A pair is made only if ALL of:
/// - the two output offsets differ (fusing into one slot would leave only
///   one of the two values for their respective consumers);
/// - no instruction strictly between Sin and Cos writes the sin slot, the
///   cos slot, or the operand slot — otherwise the value written early at
///   the Sin would be clobbered before the Cos's consumers read it, or Cos
///   would read a different operand than Sin did. (A fused tag-33
///   instruction between them counts as writing both its slots.)
///
/// Pairing is greedy: most recent unpaired Sin for that operand wins, each
/// Sin/Cos joins at most one pair, and any failure leaves both instructions
/// untouched. On compiled fj tapes this condition often fails (an
/// intervening op is assigned the cos slot by the allocator), which is the
/// measured ceiling of the identical-offsets design.
#[cfg(feature = "fused-sincos")]
fn fuse_sincos(instrs: &mut Vec<Instr>) {
    /// An unpaired Sin awaiting a possible Cos partner.
    struct Cand {
        pos: usize,
        a: u32,
    }
    fn writes(ins: &Instr, loc: u32) -> bool {
        ins.out == loc || (ins.tag == 33 && ins.b == loc)
    }
    let mut drop = vec![false; instrs.len()];
    let mut cands: Vec<Cand> = Vec::new();
    for i in 0..instrs.len() {
        let ins = instrs[i];
        // Prune candidates this instruction's write has invalidated (their
        // sin slot or operand slot is overwritten); the authoritative check
        // is the between-scan at a Cos, this only keeps the list short.
        cands.retain(|c| {
            let cand = instrs[c.pos];
            !writes(&ins, cand.out) && !writes(&ins, cand.a & !SCALAR)
        });
        // Exact tag match (not masked): with `order-policy`, kernel-bit
        // Sin/Cos (71/72) deliberately do not pair — `sincos` would run
        // the compile-time policy, bypassing the per-bound kernel bit
        // and its fixup scan.
        match ins.tag {
            7 => cands.push(Cand { pos: i, a: ins.a }),
            8 => {
                let partner = cands.iter().rposition(|c| {
                    let sin = instrs[c.pos];
                    c.a == ins.a
                        && sin.out != ins.out
                        && (c.pos + 1..i).all(|k| {
                            let mid = instrs[k];
                            !writes(&mid, sin.out)
                                && !writes(&mid, ins.out)
                                && !writes(&mid, ins.a & !SCALAR)
                        })
                });
                if let Some(idx) = partner {
                    let cand = cands.remove(idx);
                    instrs[cand.pos].tag = 33;
                    instrs[cand.pos].b = ins.out;
                    drop[i] = true;
                }
            }
            _ => {}
        }
    }
    let mut kept = Vec::with_capacity(instrs.len() - drop.iter().filter(|&&d| d).count());
    for (ins, d) in instrs.drain(..).zip(drop) {
        if !d {
            kept.push(ins);
        }
    }
    *instrs = kept;
}

/// If op `i` is `Log(Add(Const(1.0), t))` (Const on either side), return
/// t's register — the operand the fused Log1p instruction (tag 32) reads.
/// Exactness is structural: the Const register's op must be `Const(1.0)`
/// bit-for-bit, so `log(1+t)` shapes from any other construction (a Param
/// that happens to hold 1, a computed 0.5+0.5, ...) never fuse.
#[cfg(feature = "fast-log")]
fn log1p_operand(prog: &Program, i: usize) -> Option<u32> {
    let Op::Un(Un::Log, add) = prog.ops[i] else {
        return None;
    };
    let Op::Bin(Bin::Add, a, b) = prog.ops[add as usize] else {
        return None;
    };
    let is_one =
        |r: u32| matches!(prog.ops[r as usize], Op::Const(c) if c.to_bits() == 1.0f64.to_bits());
    if is_one(a) {
        Some(b)
    } else if is_one(b) {
        Some(a)
    } else {
        None
    }
}

fn offsets(prog: &Program, width: &[usize], dynamic: &[bool]) -> (Vec<usize>, usize) {
    let args = |op: &Op| op.args().into_iter().flatten().map(|r| r as usize);
    let mut last = vec![usize::MAX; width.len()];
    for (i, op) in prog.ops.iter().enumerate() {
        for r in args(op) {
            last[r] = i;
        }
    }
    for &r in prog.outputs.iter().flatten() {
        last[r as usize] = usize::MAX;
    }
    // Fused Log1p (tag 32) reads t at the Log step, one op after t's last
    // *program* use (the Add). Extend t's live range to the Log so its slot
    // is neither recycled by an intervening instruction nor chosen as the
    // Log's own output slot (the eval-time-only alternative corrupts both
    // ways — see the interleaved case in the fused tape test). The Add
    // instruction and its register keep their ordinary last-use/release.
    #[cfg(feature = "fast-log")]
    for i in 0..prog.ops.len() {
        if let Some(t) = log1p_operand(prog, i) {
            let t = t as usize;
            if last[t] != usize::MAX && i > last[t] {
                last[t] = i;
            }
        }
    }
    let pool = |i| usize::from(width[i] != 1);
    // Each pool is a stack of dead registers. After the final use, last[r]
    // is available to store the next link. No separate free vectors are needed.
    let mut free = [usize::MAX; 2];
    let mut off = Vec::with_capacity(width.len());
    let mut total = 0usize;
    for (i, op) in prog.ops.iter().enumerate() {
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
        // Release the fused Log1p operand at the Log (its extended last use);
        // the program op does not list t as an argument, so the loop above
        // never releases it. Only fires at the final fused use.
        #[cfg(feature = "fast-log")]
        if let Some(t) = log1p_operand(prog, i) {
            let t = t as usize;
            if dynamic[t] && last[t] == i {
                last[t] = std::mem::replace(&mut free[pool(t)], t);
            }
        }
    }
    (off, total)
}

/// Decode op `i` into an [`Instr`] using the resolved `off`/`width`.
/// `_prog` is only consulted for the fused-Log1p pattern (`fast-log`).
/// `kernel_mode` (the bound's `order-policy` detection bit; `false` for
/// static instructions and without the feature) sets the use-kernel tag
/// bit on Sin/Cos/Exp only — selection stays per instruction, never per
/// element.
fn decode(
    _prog: &Program,
    op: &Op,
    i: usize,
    off_width: (&[usize], &[usize]),
    kernel_mode: bool,
) -> Instr {
    let (off, width) = off_width;
    let mut ins = Instr {
        out: off[i] as u32,
        ..Default::default()
    };
    match *op {
        Op::Const(c) => ins.c = c,
        // Var registers are copied into the buffer at bind time, never decoded.
        Op::Var(_) => panic!("Var registers are copied at bind time, not decoded"),
        Op::Param(j) => {
            ins.tag = 1;
            ins.a = j;
        }
        Op::Un(u, a) => {
            // Fused Log1p: same output slot, operand repointed at t; the Add
            // instruction stays in the stream and still computes 1+t into
            // its own slot for any other consumer (or nobody).
            #[cfg(feature = "fast-log")]
            if u == Un::Log {
                if let Some(t) = log1p_operand(_prog, i) {
                    ins.tag = 32;
                    ins.a = encode_loc(off[t as usize], width[t as usize]);
                    return ins;
                }
            }
            ins.tag = 3 + u as u8;
            #[cfg(feature = "order-policy")]
            if kernel_mode && matches!(u, Un::Sin | Un::Cos | Un::Exp) {
                ins.tag |= 64;
            }
            #[cfg(not(feature = "order-policy"))]
            let _ = kernel_mode;
            ins.a = encode_loc(off[a as usize], width[a as usize]);
        }
        Op::Bin(b, a, c) => {
            ins.tag = 22 + b as u8;
            ins.a = encode_loc(off[a as usize], width[a as usize]);
            ins.b = encode_loc(off[c as usize], width[c as usize]);
        }
        Op::PowI(a, n) => {
            ins.tag = 2;
            ins.a = encode_loc(off[a as usize], width[a as usize]);
            ins.b = n as u32;
        }
    }
    ins
}

/// Execute one pre-decoded instruction. Each arm applies exactly the
/// operation, to exactly the inputs, in exactly the per-element order
/// dev's `exec` did; only dispatch and operand resolution differ.
#[inline(always)]
// Tag dispatch mirroring decode's tag map; each arm applies one op to resolved operands.
#[allow(clippy::too_many_lines)]
fn run_one(buf: &mut [f64], ins: Instr, theta: &[f64], m: usize) {
    let out = ins.out as usize;
    let (a, wa) = decode_loc(ins.a, m);
    let (b, wb) = decode_loc(ins.b, m);
    let args = [(a, wa), (b, wb)];
    let w = wa.max(wb);
    // `order-policy` use-kernel bit (spare tag bit 64; only ever set on
    // tags 5/7/8, see `decode`): `run_one` matches the masked tag and
    // reads the bit per instruction for `unary_selected`'s selection.
    let kernel_bit = ins.tag & 64 != 0;
    match ins.tag & 63 {
        0 => buf[out] = ins.c,
        1 => buf[out] = theta[a],
        2 => match ins.b as i32 {
            2 => unary(buf, out, a, wa, |x| x * x),
            3 => unary(buf, out, a, wa, |x| x * x * x),
            -1 => unary(buf, out, a, wa, |x| 1.0 / x),
            -2 => unary(buf, out, a, wa, |x| 1.0 / (x * x)),
            n => unary(buf, out, a, wa, |x| x.powi(n)),
        },
        3 => unary(buf, out, a, wa, |x| -x),
        4 => unary(buf, out, a, wa, f64::sqrt),
        // Kernel selection is per instruction: `fast-exp` (compile time)
        // or the `order-policy` kernel bit (bind time). `exp_kernel_eval`
        // is the same kernel `exp_eval` selects under `fast-exp`, so the
        // fast-exp build is unchanged; with neither selection on,
        // `unary_selected` takes the exact `unary` path and never calls it.
        5 => unary_selected(
            buf,
            out,
            a,
            wa,
            crate::fastmath::exp_kernel_eval,
            crate::fastmath::exp_needs_fixup,
            f64::exp,
            cfg!(feature = "fast-exp") || kernel_bit,
        ),
        6 => unary_selected(
            buf,
            out,
            a,
            wa,
            crate::fastmath::ln_eval,
            crate::fastmath::ln_needs_fixup,
            f64::ln,
            cfg!(feature = "fast-log"),
        ),
        // Fused Log1p (`fast-log` decode only): `a` is t's register, the Add
        // already computed 1+t into its own slot earlier in the stream.
        32 => unary_selected(
            buf,
            out,
            a,
            wa,
            crate::fastmath::log1p_eval,
            crate::fastmath::log1p_needs_fixup,
            f64::ln_1p,
            cfg!(feature = "fast-log"),
        ),
        // `order-policy` kernel bit on a shuffled bound: branchless Taylor
        // kernel + fixup scan (flagged lanes |x| > 1e6 / non-finite are
        // recomputed exactly). Only when no compile-time `trig-*` policy
        // already owns these tags — under one, `sin_eval`/`cos_eval` keep
        // their existing behaviour (kernel everywhere, or libm) exactly.
        7 => {
            #[cfg(feature = "order-policy")]
            if kernel_bit
                && !cfg!(any(
                    feature = "trig-approx",
                    feature = "trig-cheap",
                    feature = "trig-bhaskara"
                ))
            {
                unary_selected(
                    buf,
                    out,
                    a,
                    wa,
                    crate::trig::sin_kernel,
                    crate::trig::trig_needs_fixup,
                    f64::sin,
                    true,
                );
            } else {
                #[allow(unreachable_code)]
                unary(buf, out, a, wa, crate::trig::sin_eval);
            }
            #[cfg(not(feature = "order-policy"))]
            unary(buf, out, a, wa, crate::trig::sin_eval);
        }
        8 => {
            #[cfg(feature = "order-policy")]
            if kernel_bit
                && !cfg!(any(
                    feature = "trig-approx",
                    feature = "trig-cheap",
                    feature = "trig-bhaskara"
                ))
            {
                unary_selected(
                    buf,
                    out,
                    a,
                    wa,
                    crate::trig::cos_kernel,
                    crate::trig::trig_needs_fixup,
                    f64::cos,
                    true,
                );
            } else {
                #[allow(unreachable_code)]
                unary(buf, out, a, wa, crate::trig::cos_eval);
            }
            #[cfg(not(feature = "order-policy"))]
            unary(buf, out, a, wa, crate::trig::cos_eval);
        }
        // Fused SinCos (`fused-sincos` decode only): `out` is the sin slot,
        // `b` the cos slot (raw offset, same width `wa` as the operand).
        33 => sincos(buf, out, ins.b as usize, a, wa),
        9 => unary(buf, out, a, wa, f64::tan),
        10 => unary_selected(
            buf,
            out,
            a,
            wa,
            crate::fastmath::tanh_eval,
            crate::fastmath::tanh_needs_fixup,
            f64::tanh,
            cfg!(feature = "fast-tanh"),
        ),
        11 => unary(buf, out, a, wa, f64::sinh),
        12 => unary(buf, out, a, wa, f64::cosh),
        13 => unary(buf, out, a, wa, f64::atan),
        14 => unary(buf, out, a, wa, f64::asin),
        15 => unary(buf, out, a, wa, f64::acos),
        16 => unary(buf, out, a, wa, f64::abs),
        17 => unary(buf, out, a, wa, sign),
        18 => unary_selected(
            buf,
            out,
            a,
            wa,
            crate::fastmath::erf_eval,
            crate::fastmath::erf_needs_fixup,
            libm::erf,
            cfg!(feature = "fast-erf"),
        ),
        19 => unary_selected(
            buf,
            out,
            a,
            wa,
            crate::fastmath::erfc_eval,
            crate::fastmath::erf_needs_fixup,
            libm::erfc,
            cfg!(feature = "fast-erf"),
        ),
        20 => unary(buf, out, a, wa, step),
        21 => unary(buf, out, a, wa, wrap),
        22 => binary(buf, out, args, w, |x, y| x + y),
        23 => binary(buf, out, args, w, |x, y| x - y),
        24 => binary(buf, out, args, w, |x, y| x * y),
        25 => binary(buf, out, args, w, |x, y| if x == 0.0 { 0.0 } else { x * y }),
        26 => binary(buf, out, args, w, |x, y| x / y),
        27 => binary_selected(
            buf,
            out,
            args,
            w,
            crate::fastmath::pow_eval,
            crate::fastmath::pow_needs_fixup,
            f64::powf,
            cfg!(feature = "fast-pow"),
        ),
        28 => binary(buf, out, args, w, f64::max),
        29 => binary(buf, out, args, w, f64::min),
        30 => binary(buf, out, args, w, f64::atan2),
        31 => binary(buf, out, args, w, expwerfc),
        _ => unreachable!(),
    }
}

// --- Tiled trivial-op fusion (feature `fuse-trivial`, prototype) --------
// A *run* is a maximal sequence of consecutive fusable instructions in the
// dynamic stream: tags 22..=26 (Add/Sub/Mul/MulZ/Div), 3 (Neg) and 2 (PowI
// with |n| <= 4), restricted to vector-output instructions. Scalar-output
// instructions (Param/Const loads and scalar arithmetic) break runs: they
// execute whole-buffer via `run_one` in program order, so no scalar slot is
// ever written inside a run. That makes tiling safe despite slot reuse —
// vector writes are confined to the current tile's slice of a slot, and a
// scalar operand read by any tile still holds its pre-run value for every
// tile because nothing in the run writes scalar slots. (Writing a scalar
// inside a tiled region would clobber that slot before later tiles read
// it; breaking runs at every scalar writer avoids the hazard by
// construction, at the cost of splitting at Param definitions whose slot
// was recycled from a just-died parameter.) A run is fused only with at
// least `MIN_FUSED_RUN` vector ops. Execution is tile-major, ops next,
// elements innermost: each op's inner loop has exactly `run_one`'s shape
// (same `split_at_mut`/`input` plumbing and closure), restricted to the
// tile slice, so vectorisation and per-element arithmetic order — hence
// every output bit — are preserved. Intermediates of one tile stay in L1
// while the whole columns may not fit.

/// Rows per fusion tile.
#[cfg(feature = "fuse-trivial")]
const FUSE_TILE: usize = 256;
/// Minimum vector ops in a run for it to be fused instead of per-op.
#[cfg(feature = "fuse-trivial")]
const MIN_FUSED_RUN: usize = 2;

/// Precomputed execution plan for [`Bound::eval`] under `fuse-trivial`:
/// either one whole-buffer instruction or a fused run `instrs[start..end]`.
#[cfg(feature = "fuse-trivial")]
#[derive(Clone, Copy, Debug)]
enum Plan {
    One(usize),
    Fused(usize, usize),
}

/// Whether instruction `ins` has a scalar (width-1) output, from the
/// SCALAR bits of its operand locations (Param/Const are always scalar).
#[cfg(feature = "fuse-trivial")]
fn instr_out_scalar(ins: Instr) -> bool {
    match ins.tag & 63 {
        22..=31 => ins.a & SCALAR != 0 && ins.b & SCALAR != 0,
        3..=21 | 32 => ins.a & SCALAR != 0,
        2 => ins.a & SCALAR != 0,
        _ => true,
    }
}

#[cfg(feature = "fuse-trivial")]
fn fusable(ins: Instr) -> bool {
    let trivial = match ins.tag & 63 {
        2 => (-4..=4).contains(&(ins.b as i32)),
        3 | 22 | 23 | 24 | 25 | 26 => true,
        _ => false,
    };
    trivial && !instr_out_scalar(ins)
}

#[cfg(feature = "fuse-trivial")]
fn build_plan(instrs: &[Instr], m: usize) -> Vec<Plan> {
    let mut plan = Vec::with_capacity(instrs.len());
    if m <= 1 {
        plan.extend((0..instrs.len()).map(Plan::One));
        return plan;
    }
    let mut i = 0;
    while i < instrs.len() {
        if fusable(instrs[i]) {
            let mut j = i + 1;
            while j < instrs.len() && fusable(instrs[j]) {
                j += 1;
            }
            if j - i >= MIN_FUSED_RUN {
                plan.push(Plan::Fused(i, j));
            } else {
                for k in i..j {
                    plan.push(Plan::One(k));
                }
            }
            i = j;
        } else {
            plan.push(Plan::One(i));
            i += 1;
        }
    }
    plan
}

/// Tile form of [`unary`]: identical loop and closure, over rows `[s, e)`.
/// The operand is a vector register (width == output width == `w`).
#[cfg(feature = "fuse-trivial")]
#[inline(always)]
fn unary_tile(
    buf: &mut [f64],
    out: usize,
    (a, w): (usize, usize),
    rows: std::ops::Range<usize>,
    f: impl Fn(f64) -> f64,
) {
    let (s, e) = (rows.start, rows.end);
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    let src = input(pre, post, w, (a, w));
    for (d, &v) in dst[s..e].iter_mut().zip(&src[s..e]) {
        *d = f(v);
    }
}

/// Tile form of [`binary`]: identical loop shapes and closure, over rows
/// `[s, e)`; scalar operands broadcast from their single slot.
#[cfg(feature = "fuse-trivial")]
#[inline(always)]
fn binary_tile(
    buf: &mut [f64],
    out: usize,
    [(a, wa), (b, wb)]: [(usize, usize); 2],
    rows: std::ops::Range<usize>,
    f: impl Fn(f64, f64) -> f64,
) {
    let w = wa.max(wb);
    let (s, e) = (rows.start, rows.end);
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    let dst = &mut dst[s..e];
    let a = input(pre, post, w, (a, wa));
    let b = input(pre, post, w, (b, wb));
    match (wa == 1, wb == 1) {
        (true, true) => dst[0] = f(a[0], b[0]),
        (true, false) => {
            let x = a[0];
            for (d, &y) in dst.iter_mut().zip(&b[s..e]) {
                *d = f(x, y);
            }
        }
        (false, true) => {
            let y = b[0];
            for (d, &x) in dst.iter_mut().zip(&a[s..e]) {
                *d = f(x, y);
            }
        }
        (false, false) => {
            for ((d, &x), &y) in dst.iter_mut().zip(&a[s..e]).zip(&b[s..e]) {
                *d = f(x, y);
            }
        }
    }
}

/// Execute one fusable instruction over rows `[s, e)` of its columns.
/// The PowI arms replicate `run_one`'s closure match exactly.
#[cfg(feature = "fuse-trivial")]
#[inline(always)]
fn run_trivial_tile(buf: &mut [f64], ins: Instr, m: usize, s: usize, e: usize) {
    let out = ins.out as usize;
    let (a, wa) = decode_loc(ins.a, m);
    let (b, wb) = decode_loc(ins.b, m);
    let args = [(a, wa), (b, wb)];
    match ins.tag & 63 {
        2 => match ins.b as i32 {
            2 => unary_tile(buf, out, (a, wa), s..e, |x| x * x),
            3 => unary_tile(buf, out, (a, wa), s..e, |x| x * x * x),
            -1 => unary_tile(buf, out, (a, wa), s..e, |x| 1.0 / x),
            -2 => unary_tile(buf, out, (a, wa), s..e, |x| 1.0 / (x * x)),
            n => unary_tile(buf, out, (a, wa), s..e, |x| x.powi(n)),
        },
        3 => unary_tile(buf, out, (a, wa), s..e, |x| -x),
        22 => binary_tile(buf, out, args, s..e, |x, y| x + y),
        23 => binary_tile(buf, out, args, s..e, |x, y| x - y),
        24 => binary_tile(buf, out, args, s..e, |x, y| x * y),
        25 => binary_tile(
            buf,
            out,
            args,
            s..e,
            |x, y| {
                if x == 0.0 {
                    0.0
                } else {
                    x * y
                }
            },
        ),
        26 => binary_tile(buf, out, args, s..e, |x, y| x / y),
        _ => unreachable!(),
    }
}

/// `order-policy` bind-time detection: does any Var column sample as
/// non-monotonic? At most `ORDER_POLICY_SAMPLE_PAIRS` strided adjacent pairs
/// per column (stride covers the whole column); mono is direction-invariant
/// (`max(ascents, descents)` over strict comparisons — ties neither help nor
/// hurt a direction, and an all-tie sample is trivially monotonic), so
/// descending columns (negative frequencies) stay on the exact libm path,
/// which is equally fast reversed. Columns below `ORDER_POLICY_MIN_M` rows
/// never trigger: the ~512-pair scan would not amortise over a tape that
/// small. Cost ~190 ns/column at k=512 (micro sortedness probe).
#[cfg(feature = "order-policy")]
fn order_kernel_mode(vars: &[Vec<f64>], m: usize) -> bool {
    use crate::constants::{
        ORDER_POLICY_MIN_M, ORDER_POLICY_MONO_THRESHOLD, ORDER_POLICY_SAMPLE_PAIRS,
    };
    if m < ORDER_POLICY_MIN_M {
        return false;
    }
    vars.iter().any(|col| {
        let col = &col[..col.len().min(m)];
        if col.len() < ORDER_POLICY_MIN_M {
            return false;
        }
        let stride = ((col.len() - 1) / ORDER_POLICY_SAMPLE_PAIRS).max(1);
        let (mut asc, mut desc, mut cnt) = (0usize, 0usize, 0usize);
        let mut i = 0usize;
        while i + 1 < col.len() && cnt < ORDER_POLICY_SAMPLE_PAIRS {
            asc += usize::from(col[i + 1] > col[i]);
            desc += usize::from(col[i + 1] < col[i]);
            cnt += 1;
            i += stride;
        }
        let strict = asc + desc;
        strict > 0 && (asc.max(desc) as f64 / strict as f64) < ORDER_POLICY_MONO_THRESHOLD
    })
}

/// Per-register widths and dynamic flags for [`Bound::new`]: Var registers
/// take width `m`, Param registers are dynamic, other registers inherit the
/// max width / dynamic flag of their operands.
fn bind_layout(
    prog: &Program,
    n_vars: usize,
    m: usize,
    n_params: usize,
) -> Result<(Vec<usize>, Vec<bool>), String> {
    let n = prog.ops.len();
    let mut width = vec![1usize; n];
    let mut is_dyn = vec![false; n];
    for (i, op) in prog.ops.iter().enumerate() {
        match *op {
            Op::Var(j) => {
                if j as usize >= n_vars {
                    return Err(format!("var {j} but only {n_vars} data columns"));
                }
                width[i] = m;
            }
            Op::Param(j) => {
                if j as usize >= n_params {
                    return Err(format!("param {j} out of range (p = {n_params})"));
                }
                is_dyn[i] = true;
            }
            _ => {
                for r in op.args().into_iter().flatten() {
                    width[i] = width[i].max(width[r as usize]);
                    is_dyn[i] |= is_dyn[r as usize];
                }
            }
        }
    }
    Ok((width, is_dyn))
}

impl Bound {
    /// Bind `prog` to data columns (each of length `m`); `n_params` checks parameter indices.
    pub fn new(
        prog: Arc<Program>,
        vars: &[Vec<f64>],
        m: usize,
        n_params: usize,
    ) -> Result<Bound, String> {
        let n = prog.ops.len();
        let (width, is_dyn) = bind_layout(&prog, vars.len(), m, n_params)?;
        let (off, total) = offsets(&prog, &width, &is_dyn);
        // Operand offsets use 31 bits. Reject oversized layouts before narrowing or allocating.
        if total > MAX_SLOTS {
            return Err("expression tape exceeds the 31-bit buffer limit".into());
        }
        // `order-policy`: one sampled monotonicity scan per Var column
        // (~512 pairs each), decided once at bind; dynamic Sin/Cos/Exp
        // instructions below carry the kernel bit iff this is set.
        #[cfg(feature = "order-policy")]
        let kernel_mode = order_kernel_mode(vars, m);
        let mut bound = Bound {
            program: prog,
            off,
            width,
            instrs: Vec::with_capacity(n),
            buf: vec![0.0; total],
            m,
            #[cfg(feature = "order-policy")]
            kernel_mode,
            #[cfg(feature = "fuse-trivial")]
            plan: Vec::new(),
        };
        for (i, &dynamic) in is_dyn.iter().enumerate() {
            // Decode in the same traversal that evaluates static registers.
            let op = &bound.program.ops[i];
            if dynamic {
                bound.instrs.push(decode(
                    &bound.program,
                    op,
                    i,
                    (&bound.off, &bound.width),
                    #[cfg(feature = "order-policy")]
                    kernel_mode,
                    #[cfg(not(feature = "order-policy"))]
                    false,
                ));
            } else {
                match *op {
                    Op::Var(j) => {
                        let o = bound.off[i];
                        bound.buf[o..o + m].copy_from_slice(&vars[j as usize][..m]);
                    }
                    op => {
                        // Static registers stay exact libm at bind: no
                        // kernel bit on a one-shot instruction.
                        let ins = decode(&bound.program, &op, i, (&bound.off, &bound.width), false);
                        run_one(&mut bound.buf, ins, &[], m);
                    }
                }
            }
        }
        #[cfg(feature = "fused-sincos")]
        fuse_sincos(&mut bound.instrs);
        #[cfg(feature = "fuse-trivial")]
        {
            bound.plan = build_plan(&bound.instrs, m);
        }
        bound.validate_outputs()?;
        Ok(bound)
    }

    fn validate_outputs(&self) -> Result<(), String> {
        for o in &self.program.outputs {
            let (n, m) = (o.len(), self.m);
            if n != 1 && n != m {
                return Err(format!("output has {n} registers, expected 1 or {m}"));
            }
            if o.len() > 1 && o.iter().any(|&r| self.width[r as usize] != 1) {
                return Err("row-wise outputs must be scalar registers".into());
            }
        }
        Ok(())
    }

    pub fn n_dynamic_ops(&self) -> usize {
        self.instrs.len()
    }

    /// Whether this bound sampled a non-monotonic Var column at bind time
    /// and therefore runs dynamic Sin/Cos/Exp instructions through the
    /// branchless kernels (`order-policy` feature only; always `false`
    /// without it, and on static instructions regardless).
    pub fn kernel_mode(&self) -> bool {
        #[cfg(feature = "order-policy")]
        {
            self.kernel_mode
        }
        #[cfg(not(feature = "order-policy"))]
        {
            false
        }
    }

    /// Run the parameter-dependent ops for `theta`, walking the
    /// pre-decoded instruction stream in program order.
    pub fn eval(&mut self, theta: &[f64]) {
        #[cfg(feature = "fuse-trivial")]
        self.eval_fused(theta);
        #[cfg(not(feature = "fuse-trivial"))]
        {
            let m = self.m;
            for ins in &self.instrs {
                run_one(&mut self.buf, *ins, theta, m);
            }
        }
    }

    /// Fused-trivial eval: plan segments in order; fused runs tile-major
    /// (rows outer per tile, ops next), each op over the tile slice.
    #[cfg(feature = "fuse-trivial")]
    fn eval_fused(&mut self, theta: &[f64]) {
        let m = self.m;
        let mut pi = 0;
        while pi < self.plan.len() {
            match self.plan[pi] {
                Plan::One(i) => {
                    let ins = self.instrs[i];
                    run_one(&mut self.buf, ins, theta, m);
                }
                Plan::Fused(start, end) => {
                    let mut s = 0;
                    while s < m {
                        let e = (s + FUSE_TILE).min(m);
                        let mut j = start;
                        while j < end {
                            let ins = self.instrs[j];
                            run_trivial_tile(&mut self.buf, ins, m, s, e);
                            j += 1;
                        }
                        s = e;
                    }
                }
            }
            pi += 1;
        }
    }

    /// Copy output `k` (after [`eval`](Self::eval)) into `dst` (length `m`), broadcasting scalars.
    pub fn output_into(&self, k: usize, dst: &mut [f64]) {
        let regs = &self.program.outputs[k];
        if regs.len() == 1 {
            let r = regs[0] as usize;
            let o = self.off[r];
            if self.width[r] == 1 {
                dst[..self.m].fill(self.buf[o]);
            } else {
                dst[..self.m].copy_from_slice(&self.buf[o..o + self.m]);
            }
        } else {
            for (d, &r) in dst.iter_mut().zip(regs) {
                *d = self.buf[self.off[r as usize]];
            }
        }
    }

    pub fn n_outputs(&self) -> usize {
        self.program.outputs.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_layout_is_rejected_before_allocation() {
        let p = Arc::new(Program {
            ops: vec![Op::Var(0), Op::Param(0), Op::Bin(Bin::Add, 0, 1)],
            outputs: vec![vec![2]],
        });
        for rows in [SCALAR as usize, usize::MAX] {
            let result = Bound::new(p.clone(), &[vec![]], rows, 1);
            assert!(matches!(result, Err(message) if message.contains("31-bit")));
        }
    }

    #[test]
    fn exp_decay_and_static_hoisting() {
        // f = b1 * exp(-b2 * x)
        let p = Program {
            ops: vec![
                Op::Param(0),
                Op::Param(1),
                Op::Var(0),
                Op::Bin(Bin::Mul, 1, 2),
                Op::Un(Un::Neg, 3),
                Op::Un(Un::Exp, 4),
                Op::Bin(Bin::Mul, 0, 5),
                Op::Const(2.0),
                Op::Var(0),
                Op::Bin(Bin::Mul, 7, 8),
            ],
            outputs: vec![vec![6], vec![9], vec![0]],
        };
        let x = vec![0.0, 1.0, 2.0];
        let mut b = Bound::new(Arc::new(p), std::slice::from_ref(&x), 3, 2).unwrap();
        b.eval(&[2.0, 0.5]);
        let mut out = vec![0.0; 3];
        b.output_into(0, &mut out);
        for (i, xi) in x.iter().enumerate() {
            assert!((out[i] - 2.0 * (-0.5 * xi).exp()).abs() < 1e-15);
        }
        b.output_into(1, &mut out); // static 2*x
        assert_eq!(out, vec![0.0, 2.0, 4.0]);
        b.output_into(2, &mut out); // scalar broadcast
        assert_eq!(out, vec![2.0; 3]);
        assert_eq!(b.n_dynamic_ops(), 6);
    }

    #[test]
    fn repeated_operand_releases_its_slot_only_once() {
        // After a*a the slot for a can hold b or c, never both.
        let program = Program {
            ops: vec![
                Op::Param(0),
                Op::Bin(Bin::Mul, 0, 0),
                Op::Param(1),
                Op::Param(2),
                Op::Bin(Bin::Sub, 2, 3),
            ],
            outputs: vec![vec![1], vec![4]],
        };
        assert_bit_identical(Arc::new(program), &[vec![0.0; 2]], &[&[2.0, 7.0, 3.0]]);
    }

    #[test]
    fn vector_chain_reuses_dead_registers() {
        let m = 100;
        let mut ops = vec![Op::Var(0), Op::Param(0), Op::Bin(Bin::Mul, 0, 1)];
        for i in 3..100 {
            ops.push(Op::Bin(Bin::Add, i - 1, 0));
        }
        let program = Program {
            ops,
            outputs: vec![vec![99]],
        };
        let mut tape = Bound::new(Arc::new(program), &[vec![2.0; m]], m, 1).unwrap();
        assert!(tape.buf.len() <= 3 * m + 1);
        let mut result = vec![0.0; m];
        for parameter in [2.0, 5.0] {
            tape.eval(&[parameter]);
            tape.output_into(0, &mut result);
            assert_eq!(result, vec![2.0 * (parameter + 97.0); m]);
        }
    }

    // --- Bit-identity reference -------------------------------------------------
    // A naive SSA interpreter (one Vec<f64> per register, no slot reuse) that
    // applies the tape operations directly, element by element. Bound eval
    // (via the decoded instruction stream) must match it bit for bit.

    fn apply_un(u: Un, x: f64) -> f64 {
        match u {
            Un::Neg => -x,
            Un::Sqrt => x.sqrt(),
            Un::Exp => x.exp(),
            Un::Log => x.ln(),
            Un::Sin => x.sin(),
            Un::Cos => x.cos(),
            Un::Tan => x.tan(),
            Un::Tanh => x.tanh(),
            Un::Sinh => x.sinh(),
            Un::Cosh => x.cosh(),
            Un::Atan => x.atan(),
            Un::Asin => x.asin(),
            Un::Acos => x.acos(),
            Un::Abs => x.abs(),
            Un::Sign => sign(x),
            Un::Erf => libm::erf(x),
            Un::Erfc => libm::erfc(x),
            Un::Step => step(x),
            Un::Wrap => wrap(x),
        }
    }

    fn apply_bin(b: Bin, x: f64, y: f64) -> f64 {
        match b {
            Bin::Add => x + y,
            Bin::Sub => x - y,
            Bin::Mul => x * y,
            Bin::MulZ => {
                if x == 0.0 {
                    0.0
                } else {
                    x * y
                }
            }
            Bin::Div => x / y,
            Bin::Pow => x.powf(y),
            Bin::Max => x.max(y),
            Bin::Min => x.min(y),
            Bin::Atan2 => x.atan2(y),
            Bin::ExpWErfc => expwerfc(x, y),
        }
    }

    fn apply_powi(x: f64, n: i32) -> f64 {
        match n {
            2 => x * x,
            3 => x * x * x,
            -1 => 1.0 / x,
            -2 => 1.0 / (x * x),
            _ => x.powi(n),
        }
    }

    fn reference(prog: &Program, vars: &[Vec<f64>], theta: &[f64]) -> Vec<Vec<f64>> {
        let m = vars.first().map_or(0, Vec::len);
        let mut width: Vec<usize> = Vec::with_capacity(prog.ops.len());
        let mut regs: Vec<Vec<f64>> = Vec::with_capacity(prog.ops.len());
        let at = |regs: &[Vec<f64>], r: u32, i: usize| {
            let v = &regs[r as usize];
            if v.len() == 1 {
                v[0]
            } else {
                v[i]
            }
        };
        for op in &prog.ops {
            match *op {
                Op::Const(c) => {
                    width.push(1);
                    regs.push(vec![c]);
                }
                Op::Var(j) => {
                    width.push(m);
                    regs.push(vars[j as usize][..m].to_vec());
                }
                Op::Param(j) => {
                    width.push(1);
                    regs.push(vec![theta[j as usize]]);
                }
                Op::Un(u, a) => {
                    width.push(width[a as usize]);
                    regs.push(regs[a as usize].iter().map(|&x| apply_un(u, x)).collect());
                }
                Op::PowI(a, n) => {
                    width.push(width[a as usize]);
                    regs.push(regs[a as usize].iter().map(|&x| apply_powi(x, n)).collect());
                }
                Op::Bin(b, a, c) => {
                    let w = width[a as usize].max(width[c as usize]);
                    width.push(w);
                    regs.push(
                        (0..w)
                            .map(|i| apply_bin(b, at(&regs, a, i), at(&regs, c, i)))
                            .collect(),
                    );
                }
            }
        }
        prog.outputs
            .iter()
            .map(|o| {
                if o.len() == 1 {
                    let v = &regs[o[0] as usize];
                    if v.len() == 1 {
                        vec![v[0]; m]
                    } else {
                        v[..m].to_vec()
                    }
                } else {
                    o.iter().map(|&r| regs[r as usize][0]).collect()
                }
            })
            .collect()
    }

    fn assert_bit_identical(prog: Arc<Program>, vars: &[Vec<f64>], thetas: &[&[f64]]) {
        let m = vars[0].len();
        let mut b = Bound::new(prog.clone(), vars, m, thetas[0].len()).unwrap();
        for theta in thetas {
            b.eval(theta);
            let expected = reference(&prog, vars, theta);
            for (k, exp) in expected.iter().enumerate() {
                let mut out = vec![0.0; m];
                b.output_into(k, &mut out);
                assert_eq!(out.len(), exp.len(), "output {k} length");
                for (i, (&a, &e)) in out.iter().zip(exp).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "output {k} row {i}: {a} vs {e}, theta={theta:?}"
                    );
                }
            }
        }
    }

    fn push_op(ops: &mut Vec<Op>, op: Op) -> u32 {
        ops.push(op);
        (ops.len() - 1) as u32
    }

    /// Enumerates every `Un`/`Bin` variant and `PowI` exponent, hence long.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn bit_identical_exhaustive_ops() {
        const UNS: [Un; 19] = [
            Un::Neg,
            Un::Sqrt,
            Un::Exp,
            Un::Log,
            Un::Sin,
            Un::Cos,
            Un::Tan,
            Un::Tanh,
            Un::Sinh,
            Un::Cosh,
            Un::Atan,
            Un::Asin,
            Un::Acos,
            Un::Abs,
            Un::Sign,
            Un::Erf,
            Un::Erfc,
            Un::Step,
            Un::Wrap,
        ];
        const BINS: [Bin; 10] = [
            Bin::Add,
            Bin::Sub,
            Bin::Mul,
            Bin::MulZ,
            Bin::Div,
            Bin::Pow,
            Bin::Max,
            Bin::Min,
            Bin::Atan2,
            Bin::ExpWErfc,
        ];
        let mut ops: Vec<Op> = Vec::new();
        let var = push_op(&mut ops, Op::Var(0));
        let c4 = push_op(&mut ops, Op::Const(4.0));
        let zero = push_op(&mut ops, Op::Const(0.0));
        let inf = push_op(&mut ops, Op::Const(f64::INFINITY));
        let param = push_op(&mut ops, Op::Param(0));
        // sv in (0, 0.5], ss in (0, 1) for the thetas below: inside every domain.
        let sv = push_op(&mut ops, Op::Bin(Bin::Div, var, c4));
        let ss = push_op(&mut ops, Op::Bin(Bin::Div, param, c4));
        let mut outputs: Vec<Vec<u32>> = Vec::new();
        for u in UNS {
            outputs.push(vec![push_op(&mut ops, Op::Un(u, sv))]);
            outputs.push(vec![push_op(&mut ops, Op::Un(u, ss))]);
        }
        for b in BINS {
            for (a, c) in [(sv, sv), (sv, ss), (ss, sv), (ss, ss)] {
                outputs.push(vec![push_op(&mut ops, Op::Bin(b, a, c))]);
            }
        }
        for n in [2, 3, -1, -2, 0, 1, 4, -3, 7] {
            outputs.push(vec![push_op(&mut ops, Op::PowI(sv, n))]);
            outputs.push(vec![push_op(&mut ops, Op::PowI(ss, n))]);
        }
        // MulZ edges in all four shapes: 0 * inf is 0, nonzero * inf is inf.
        let vec_zero = push_op(&mut ops, Op::Bin(Bin::Mul, sv, zero));
        let vec_inf = push_op(&mut ops, Op::Bin(Bin::Add, var, inf));
        outputs.push(vec![push_op(&mut ops, Op::Bin(Bin::MulZ, vec_zero, inf))]);
        outputs.push(vec![push_op(&mut ops, Op::Bin(Bin::MulZ, sv, inf))]);
        outputs.push(vec![push_op(&mut ops, Op::Bin(Bin::MulZ, zero, inf))]);
        outputs.push(vec![push_op(&mut ops, Op::Bin(Bin::MulZ, zero, vec_inf))]);
        outputs.push(vec![push_op(
            &mut ops,
            Op::Bin(Bin::MulZ, vec_zero, vec_inf),
        )]);
        outputs.push(vec![push_op(&mut ops, Op::Bin(Bin::MulZ, inf, vec_inf))]);
        // A reuse-heavy chain whose intermediate registers die immediately.
        let mut prev = sv;
        for _ in 0..24 {
            prev = push_op(&mut ops, Op::Bin(Bin::Add, prev, sv));
        }
        outputs.push(vec![prev]);
        // Row-wise (multi scalar register) output, length == m == 4.
        let mut rows = Vec::new();
        for i in 0..4 {
            let c = push_op(&mut ops, Op::Const(i as f64));
            let s = push_op(&mut ops, Op::Bin(Bin::Add, param, c));
            rows.push(push_op(&mut ops, Op::Bin(Bin::Mul, s, ss)));
        }
        outputs.push(rows);
        let prog = Arc::new(Program { ops, outputs });
        let vars: &[Vec<f64>] = &[vec![0.25, 0.5, 1.0, 2.0]];
        assert_bit_identical(prog.clone(), vars, &[&[0.8], &[2.4], &[3.2]]);
        // Negative and zero inputs: out-of-domain unary results (NaN),
        // division by zero and negative-base powers must still agree bit for bit.
        assert_bit_identical(prog, &[vec![-1.0, -0.25, 0.0, 0.5]], &[&[-0.8], &[0.0]]);
    }

    /// Fastmath fixup scan: flagged lanes must match libm bit for bit
    /// through Bound::eval (feature builds), in-domain lanes to kernel
    /// accuracy; with no fastmath features everything is exact libm and
    /// both assertions hold trivially.
    #[test]
    // Enumerates per-op lane tables (exp/tanh/erf/erfc/pow) sharing the lane check; splitting would duplicate it.
    #[allow(clippy::too_many_lines)]
    fn fastmath_fixup_lanes_match_libm_exactly() {
        fn eval_un(u: Un, xs: &[f64]) -> Vec<f64> {
            let p = Program {
                ops: vec![
                    Op::Var(0),
                    Op::Param(0),
                    Op::Bin(Bin::Mul, 0, 1),
                    Op::Un(u, 2),
                ],
                outputs: vec![vec![3]],
            };
            let mut b = Bound::new(Arc::new(p), &[xs.to_vec()], xs.len(), 1).unwrap();
            b.eval(&[1.0]);
            let mut out = vec![0.0; xs.len()];
            b.output_into(0, &mut out);
            out
        }
        fn check(
            got: &[f64],
            xs: &[f64],
            expected: &[f64],
            flagged: impl Fn(f64) -> bool,
            rel: bool,
        ) {
            for (i, &x) in xs.iter().enumerate() {
                let (g, e) = (got[i], expected[i]);
                if flagged(x) {
                    if e.is_nan() {
                        assert!(g.is_nan(), "lane {i} x={x}: {g} vs {e}");
                    } else {
                        assert_eq!(g.to_bits(), e.to_bits(), "flagged lane {i} x={x}");
                    }
                } else if rel {
                    assert!(((g - e) / e).abs() < 1e-12, "lane {i} x={x}: {g} vs {e}");
                } else {
                    assert!((g - e).abs() < 1e-12, "lane {i} x={x}: {g} vs {e}");
                }
            }
        }
        let inf = f64::INFINITY;
        let xs = [
            -800.0,
            -709.0,
            -708.0,
            -1.0,
            0.0,
            1.0,
            709.0,
            710.0,
            800.0,
            inf,
            -inf,
            f64::NAN,
        ];
        let exp: Vec<f64> = xs.iter().map(|&x| x.exp()).collect();
        check(
            &eval_un(Un::Exp, &xs),
            &xs,
            &exp,
            crate::fastmath::exp_needs_fixup,
            true,
        );
        let xs = [-inf, -100.0, -1.0, -0.0, 0.0, 1.0, 100.0, inf, f64::NAN];
        let th: Vec<f64> = xs.iter().map(|&x| x.tanh()).collect();
        check(
            &eval_un(Un::Tanh, &xs),
            &xs,
            &th,
            crate::fastmath::tanh_needs_fixup,
            false,
        );
        let xs = [
            -inf,
            -1e20,
            -2.0,
            -0.0,
            0.0,
            0.5,
            2.0,
            8.0,
            1e20,
            inf,
            f64::NAN,
        ];
        let ef: Vec<f64> = xs.iter().map(|&x| libm::erf(x)).collect();
        check(
            &eval_un(Un::Erf, &xs),
            &xs,
            &ef,
            crate::fastmath::erf_needs_fixup,
            false,
        );
        let ec: Vec<f64> = xs.iter().map(|&x| libm::erfc(x)).collect();
        check(
            &eval_un(Un::Erfc, &xs),
            &xs,
            &ec,
            crate::fastmath::erf_needs_fixup,
            false,
        );
        // pow: base column and exponent column (exponent scaled by param 1).
        let base = [
            0.0,
            0.0,
            0.0,
            -0.0,
            -2.0,
            -2.0,
            2.0,
            2.0,
            1.0,
            inf,
            inf,
            f64::NAN,
            2.0,
            f64::from_bits(1),
            2.0,
            0.5,
            10.0,
        ];
        let expo = [
            0.0,
            -1.0,
            2.0,
            2.0,
            3.0,
            0.5,
            2000.0,
            -2000.0,
            inf,
            0.0,
            -1.0,
            1.0,
            f64::NAN,
            1.0,
            3.0,
            -2.0,
            2.5,
        ];
        let p = Program {
            ops: vec![
                Op::Var(0),
                Op::Var(1),
                Op::Param(0),
                Op::Bin(Bin::Mul, 1, 2),
                Op::Bin(Bin::Pow, 0, 3),
            ],
            outputs: vec![vec![4]],
        };
        let mut b =
            Bound::new(Arc::new(p), &[base.to_vec(), expo.to_vec()], base.len(), 1).unwrap();
        b.eval(&[1.0]);
        let mut got = vec![0.0; base.len()];
        b.output_into(0, &mut got);
        for i in 0..base.len() {
            let e = base[i].powf(expo[i]);
            if crate::fastmath::pow_needs_fixup(base[i], expo[i]) {
                if e.is_nan() {
                    assert!(got[i].is_nan(), "pow lane {i}: {} vs {e}", got[i]);
                } else {
                    assert_eq!(got[i].to_bits(), e.to_bits(), "pow flagged lane {i}");
                }
            } else {
                assert!(
                    ((got[i] - e) / e).abs() < 1e-12,
                    "pow lane {i}: {} vs {e}",
                    got[i]
                );
            }
        }
    }

    /// Enumerates compiled tapes (f/fj/sep/fj_nonlin), hence long.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn bit_identical_compiled_expressions() {
        let x = vec![0.1, 0.4, 0.9, 1.7, 2.3];
        let cases: &[(&str, &[f64])] = &[
            (
                "a*exp(-b*x) + c*log(1+d*x) + e*sin(f*x) + g*x^3",
                &[1.3, 0.7, 0.9, 0.6, -0.8, 2.0, 0.5],
            ),
            (
                "a*pow(x,b) + c*sqrt(d+x) + e*tanh(f*x)",
                &[1.2, 0.8, 0.9, 1.1, 0.7, 1.3],
            ),
            (
                "a*atan2(b*x,c+x) + d*expwerfc(e,f*x) + g*max(x,h) + i*min(x,j)",
                &[1.1, 0.8, 1.0, 0.9, 0.7, 0.6, 0.5, 1.2, 0.4, 0.8],
            ),
            (
                "erf(a*x)*erfc(b-x) + atan(c*x) + asin(d/(1+d^2)) + acos(e/(1+e^2))",
                &[1.1, 0.9, 0.7, 0.8, 1.3],
            ),
            (
                "a*exp(-b*x) + c*log(1+d*x) + e*x^2 + f*x + g",
                &[1.4, 0.8, 0.7, 0.5, 0.3, -0.6, 0.9],
            ),
            (
                "a*x^b + c/(1+d*x^2) + exp(-e*x)*cos(f*x)",
                &[1.2, 0.8, 0.7, 1.1, 0.9, 2.0],
            ),
        ];
        let mut n_sep = 0;
        let mut n_fj_nonlin = 0;
        for (expr, theta) in cases {
            let c = crate::expr::compile(expr, &["x".to_string()], None).unwrap();
            let theta2: Vec<f64> = theta.iter().map(|v| v + 0.13).collect();
            let mut tapes = vec![c.f.clone(), c.fj.clone()];
            if let Some(sep) = &c.sep {
                n_sep += 1;
                tapes.push(sep.clone());
            }
            if let Some(fjn) = &c.fj_nonlin {
                n_fj_nonlin += 1;
                tapes.push(fjn.clone());
            }
            for prog in tapes {
                assert_bit_identical(prog, std::slice::from_ref(&x), &[theta, &theta2]);
            }
        }
        assert!(n_sep > 0, "no case produced a sep tape");
        assert!(n_fj_nonlin > 0, "no case produced an fj_nonlin tape");
        // Two variables, and the degenerate m == 1 width case.
        let c = crate::expr::compile(
            "a*sin(b*x + c*y) + d*exp(-e*y) + f*x*y",
            &["x".to_string(), "y".to_string()],
            None,
        )
        .unwrap();
        let y = vec![0.3, 1.1, 0.6, 2.0];
        assert_bit_identical(
            c.f.clone(),
            &[x[..4].to_vec(), y],
            &[
                &[1.2, 0.9, 0.7, 1.1, 0.8, 0.5],
                &[1.0, 1.1, 0.9, 0.9, 1.0, 0.4],
            ],
        );
        assert_bit_identical(
            c.fj.clone(),
            &[vec![0.7], vec![1.3]],
            &[&[1.2, 0.9, 0.7, 1.1, 0.8, 0.5]],
        );
    }

    /// `fast-log` fused Log1p (tag 32): `Log(Add(Const(1.0), t))` in either
    /// operand order evaluates `log1p_eval(t)` at the Log step, with the Add
    /// instruction still in the stream. The fused result is NOT bit-identical
    /// to the unfused `ln(1+t)` composition (kernel accuracy, a few ulp);
    /// it must agree to <1e-15 abs, and the Add register's own slot must
    /// still hold exactly `1+t`. The interleaved case puts a dynamic op
    /// between Add and Log that would recycle t's slot under stock
    /// last-use offsets — the fused live-range extension must keep t intact.
    #[cfg(feature = "fast-log")]
    #[test]
    // Enumerates fused-pattern variants (operand order x interleaving) sharing the setup.
    #[allow(clippy::too_many_lines)]
    fn fused_log1p_matches_unfused_composition_to_kernel_accuracy() {
        let x = [0.0, 0.001, 0.1, 1.0, 2.5, 10.0];
        // op order: Var, Param(b), t=b*x, Const(1), add, [junk], log(add)
        for reversed in [false, true] {
            for interleaved in [false, true] {
                let mut ops = vec![
                    Op::Var(0),
                    Op::Param(0),
                    Op::Bin(Bin::Mul, 1, 0),
                    Op::Const(1.0),
                ];
                let add = if reversed {
                    Op::Bin(Bin::Add, 2, 3)
                } else {
                    Op::Bin(Bin::Add, 3, 2)
                };
                ops.push(add);
                if interleaved {
                    ops.push(Op::Bin(Bin::Mul, 0, 0)); // junk = x*x, reg 5
                }
                let add_reg = 4u32;
                let log_idx = ops.len();
                ops.push(Op::Un(Un::Log, add_reg));
                let mut outputs = vec![vec![log_idx as u32], vec![add_reg]];
                if interleaved {
                    outputs.push(vec![5]);
                }
                let prog = Program { ops, outputs };
                let mut b = Bound::new(Arc::new(prog), &[x.to_vec()], x.len(), 1).unwrap();
                assert!(
                    b.instrs.iter().any(|ins| ins.tag == 32),
                    "no fused Log1p instr (reversed={reversed} interleaved={interleaved})"
                );
                for theta in [0.7, 1.3] {
                    b.eval(&[theta]);
                    let mut got = vec![0.0; x.len()];
                    b.output_into(0, &mut got);
                    let mut addgot = vec![0.0; x.len()];
                    b.output_into(1, &mut addgot);
                    for (i, &xi) in x.iter().enumerate() {
                        let t = theta * xi;
                        let unfused = (1.0 + t).ln();
                        assert!(
                            (got[i] - unfused).abs() < 1e-15,
                            "lane {i} t={t}: fused {} vs unfused ln(1+t) {unfused}",
                            got[i]
                        );
                        assert!(
                            (got[i] - t.ln_1p()).abs() < 1e-15,
                            "lane {i} t={t}: fused {} vs ln_1p {t:?}",
                            got[i]
                        );
                        assert_eq!(addgot[i].to_bits(), (1.0 + t).to_bits(), "add lane {i}");
                        if interleaved {
                            let mut junk = vec![0.0; x.len()];
                            b.output_into(2, &mut junk);
                            assert_eq!(junk[i].to_bits(), (xi * xi).to_bits(), "junk lane {i}");
                        }
                    }
                }
            }
        }
        // Scalar t: log(1+b) broadcast; and a non-pattern Log stays tag 6.
        let prog = Program {
            ops: vec![
                Op::Param(0),
                Op::Const(1.0),
                Op::Bin(Bin::Add, 1, 0),
                Op::Un(Un::Log, 2),
            ],
            outputs: vec![vec![3]],
        };
        let mut b = Bound::new(Arc::new(prog), &[vec![0.0; 3]], 3, 1).unwrap();
        assert!(b.instrs.iter().any(|ins| ins.tag == 32), "scalar fused tag");
        b.eval(&[0.7]);
        let mut got = vec![0.0; 3];
        b.output_into(0, &mut got);
        assert!((got[0] - 1.7f64.ln()).abs() < 1e-15, "scalar fused {got:?}");
        let prog = Program {
            ops: vec![
                Op::Param(0),
                Op::Var(0),
                Op::Bin(Bin::Mul, 0, 1),
                Op::Un(Un::Log, 2),
            ],
            outputs: vec![vec![3]],
        };
        let b = Bound::new(Arc::new(prog), &[x.to_vec()], x.len(), 1).unwrap();
        assert!(
            b.instrs.iter().all(|ins| ins.tag != 32),
            "log(a*x) must not fuse"
        );
        assert!(b.instrs.iter().any(|ins| ins.tag == 6), "plain Log tag");
    }

    /// `fuse-trivial`: fused Bound output must bit-equal the naive
    /// reference (the unfused semantics) on a rational expression across
    /// thetas, at a row count that exercises tile remainders (300 =
    /// 256 + 44) as well as whole tiles. Also asserts a fused run was
    /// actually planned, so the test cannot pass vacuously.
    #[cfg(feature = "fuse-trivial")]
    #[test]
    fn fused_rational_bit_identical() {
        let m = 300;
        let x: Vec<f64> = (0..m).map(|i| i as f64 * 0.01).collect();
        let c = crate::expr::compile("a/(1+b*x^2)+c*x+d", &["x".to_string()], None).unwrap();
        let mut probe = Bound::new(c.f.clone(), std::slice::from_ref(&x), m, 4).unwrap();
        assert!(
            probe.plan.iter().any(|seg| matches!(seg, Plan::Fused(..))),
            "expected a fused run in the rational f tape, plan={:?}",
            probe.plan
        );
        probe.eval(&[1.3, 0.7, 0.4, 0.2]);
        assert_bit_identical(
            c.f.clone(),
            std::slice::from_ref(&x),
            &[
                &[1.3, 0.7, 0.4, 0.2],
                &[0.8, 1.1, -0.3, 0.5],
                &[2.0, 0.1, 0.9, -1.0],
            ],
        );
        assert_bit_identical(
            c.fj.clone(),
            std::slice::from_ref(&x),
            &[&[1.3, 0.7, 0.4, 0.2], &[0.8, 1.1, -0.3, 0.5]],
        );
    }

    /// `fused-sincos` (tag 33): a compiled `sin(b*x)` fj tape pairs (sin is
    /// the f output, cos starts the gradient section, nothing between them
    /// writes either slot or the operand), the fused instruction count
    /// drops by one, both outputs are BIT-equal to separate libm sin/cos
    /// (measured on this platform: `f64::sin_cos` matched separate calls on
    /// 8M random points and all edges — asserted here on the tape outputs),
    /// and the flagship fj patterns that violate the conservative rule
    /// (an intervening op is assigned the cos slot) stay unfused.
    #[cfg(all(
        feature = "fused-sincos",
        not(any(
            feature = "trig-approx",
            feature = "trig-cheap",
            feature = "trig-bhaskara"
        ))
    ))]
    #[test]
    fn fused_sincos_pairs_and_is_bit_identical() {
        let x = vec![-3.0, -0.0, 0.0, 0.25, 1.0, 2.5, 12.0, 100.0, 1000.0];
        let c = crate::expr::compile("sin(b*x)", &["x".to_string()], None).unwrap();
        let mut b = Bound::new(c.fj.clone(), std::slice::from_ref(&x), x.len(), 1).unwrap();
        assert_eq!(
            b.instrs.iter().filter(|ins| ins.tag == 33).count(),
            1,
            "expected exactly one fused SinCos, instrs={:?}",
            b.instrs
        );
        assert!(
            b.instrs.iter().all(|ins| ins.tag != 7 && ins.tag != 8),
            "paired Sin/Cos tags must be consumed, instrs={:?}",
            b.instrs
        );
        assert_eq!(
            b.n_dynamic_ops(),
            4,
            "Param+Mul+fused(Sin,Cos)+Mul gradient = 4, was 5 unfused"
        );
        for theta in [0.7, 2.3, -1.1] {
            b.eval(&[theta]);
            let mut got = vec![0.0; x.len()];
            b.output_into(0, &mut got);
            for (i, &xi) in x.iter().enumerate() {
                assert_eq!(
                    got[i].to_bits(),
                    (theta * xi).sin().to_bits(),
                    "sin lane {i}"
                );
            }
            b.output_into(1, &mut got);
            for (i, &xi) in x.iter().enumerate() {
                let bx = theta * xi;
                // gradient tape computes x * cos(b*x) (Mul(Var, Cos))
                assert_eq!(got[i].to_bits(), (xi * bx.cos()).to_bits(), "grad lane {i}");
            }
        }
        // Scalar pair: sin(b) / cos(b) with no intervening writes.
        let c = crate::expr::compile("sin(b)", &["x".to_string()], None).unwrap();
        let mut b = Bound::new(c.fj.clone(), &[vec![0.0; 3]], 3, 1).unwrap();
        assert!(
            b.instrs.iter().any(|ins| ins.tag == 33),
            "scalar sin/cos must pair, instrs={:?}",
            b.instrs
        );
        b.eval(&[0.9]);
        let mut got = vec![0.0; 3];
        b.output_into(0, &mut got);
        assert_eq!(got[0].to_bits(), 0.9f64.sin().to_bits());
        b.output_into(1, &mut got);
        assert_eq!(got[0].to_bits(), 0.9f64.cos().to_bits());
        // Conservative fallback on the flagship fj patterns: in both tapes
        // an instruction between Sin and Cos writes the cos slot (the Mul
        // consuming sin), so no pairing may happen and outputs stay exact.
        for expr in ["a*sin(b*x)+c", "exp(-a*x)*sin(b*x)+c"] {
            let c = crate::expr::compile(expr, &["x".to_string()], None).unwrap();
            let b = Bound::new(c.fj.clone(), std::slice::from_ref(&x), x.len(), 3).unwrap();
            assert!(
                b.instrs.iter().all(|ins| ins.tag != 33),
                "{expr} fj must not fuse under the conservative rule, instrs={:?}",
                b.instrs
            );
            assert!(b.instrs.iter().any(|ins| ins.tag == 7));
            assert!(b.instrs.iter().any(|ins| ins.tag == 8));
        }
        // Bit-identity against the naive reference on a pairing expression
        // (`sin(b*x)+cos(b*x)` in one f tape: sin's consumer (the Add) is
        // after the Cos, and no intervening write touches either slot).
        let c = crate::expr::compile("sin(b*x)+cos(b*x)", &["x".to_string()], None).unwrap();
        let probe = Bound::new(c.f.clone(), std::slice::from_ref(&x), x.len(), 1).unwrap();
        assert!(
            probe.instrs.iter().any(|ins| ins.tag == 33),
            "sin+cos f tape must pair, instrs={:?}",
            probe.instrs
        );
        assert_bit_identical(
            c.f.clone(),
            std::slice::from_ref(&x),
            &[&[0.7], &[2.3], &[-1.1]],
        );
        assert_bit_identical(c.fj.clone(), std::slice::from_ref(&x), &[&[0.7], &[2.3]]);
    }

    /// `order-policy`: a shuffled Var column (sampled mono ~0.5) flips the
    /// bound to kernel mode — dynamic Sin/Cos/Exp instructions carry tag
    /// bit 64 and run the branchless kernels with the fixup scan (flagged
    /// lanes bit-exact vs libm, in-domain lanes to kernel accuracy) —
    /// while sorted, descending, and m < 64 columns stay on the exact
    /// libm path bit-for-bit. Gated off under compile-time `trig-*`
    /// policies, which own tags 7/8 in that combination (see `run_one`).
    #[cfg(all(
        feature = "order-policy",
        not(any(
            feature = "trig-approx",
            feature = "trig-cheap",
            feature = "trig-bhaskara"
        ))
    ))]
    #[test]
    fn order_policy_shuffled_kernel_sorted_exact() {
        fn shuffled(mut v: Vec<f64>, seed: u64) -> Vec<f64> {
            let (mut s, mut i) = (seed, v.len());
            while i > 1 {
                i -= 1;
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let j = (s % (i as u64 + 1)) as usize;
                v.swap(i, j);
            }
            v
        }
        // outputs: [sin(b*x), cos(f*x), exp(-d*x)] with theta [b, f, d].
        let prog = || {
            Arc::new(Program {
                ops: vec![
                    Op::Param(0),
                    Op::Param(1),
                    Op::Param(2),
                    Op::Var(0),
                    Op::Bin(Bin::Mul, 0, 3),
                    Op::Un(Un::Sin, 4),
                    Op::Bin(Bin::Mul, 1, 3),
                    Op::Un(Un::Cos, 6),
                    Op::Bin(Bin::Mul, 2, 3),
                    Op::Un(Un::Neg, 8),
                    Op::Un(Un::Exp, 9),
                ],
                outputs: vec![vec![5], vec![7], vec![10]],
            })
        };
        let theta = [2.3f64, 1.1, 0.4];
        let eval = |x: &[f64]| {
            let mut b = Bound::new(prog(), &[x.to_vec()], x.len(), 3).unwrap();
            b.eval(&theta);
            let outs: Vec<Vec<f64>> = (0..3)
                .map(|k| {
                    let mut o = vec![0.0; x.len()];
                    b.output_into(k, &mut o);
                    o
                })
                .collect();
            (b.kernel_mode(), b.instrs.clone(), outs)
        };
        let m = 512;
        let sorted: Vec<f64> = (0..m).map(|i| i as f64 * 10.0 / (m - 1) as f64).collect();
        // Fixup lanes ride along: |arg| > 1e6 for sin/cos, exp arg < -708,
        // and a non-finite lane.
        let mut specials = sorted.clone();
        specials[0] = 1.0e6;
        specials[1] = -2.0e6;
        specials[2] = f64::NAN;
        specials[3] = f64::INFINITY;
        let shuf = shuffled(specials, 0x1234_5678_9abc_def0);
        let (km, instrs, outs) = eval(&shuf);
        assert!(km, "shuffled column must take kernel mode");
        for t in [7u8 | 64, 8u8 | 64, 5u8 | 64] {
            assert!(
                instrs.iter().any(|ins| ins.tag == t),
                "kernel tag {t} missing from {instrs:?}"
            );
        }
        for (i, &xi) in shuf.iter().enumerate() {
            let (a_sin, a_cos, a_exp) = (theta[0] * xi, theta[1] * xi, -theta[2] * xi);
            for (k, (got, arg)) in [(outs[0][i], a_sin), (outs[1][i], a_cos)]
                .iter()
                .enumerate()
            {
                let exact = if k == 0 { arg.sin() } else { arg.cos() };
                if crate::trig::trig_needs_fixup(*arg) {
                    if exact.is_nan() {
                        assert!(got.is_nan(), "fixup lane {i} arg={arg}: {got}");
                    } else {
                        assert_eq!(got.to_bits(), exact.to_bits(), "fixup lane {i} arg={arg}");
                    }
                } else {
                    assert!(
                        (got - exact).abs() < 1e-12,
                        "kernel lane {i} arg={arg}: {got} vs {exact}"
                    );
                }
            }
            let exact = a_exp.exp();
            if crate::fastmath::exp_needs_fixup(a_exp) {
                assert_eq!(outs[2][i].to_bits(), exact.to_bits(), "exp fixup lane {i}");
            } else {
                assert!(
                    ((outs[2][i] - exact) / exact).abs() < 1e-12,
                    "exp kernel lane {i} arg={a_exp}: {} vs {exact}",
                    outs[2][i]
                );
            }
        }
        // Sorted and descending columns: exact path, bit-identical to libm.
        for col in [sorted.clone(), {
            let mut d = sorted.clone();
            d.reverse();
            d
        }] {
            let (km, instrs, outs) = eval(&col);
            assert!(!km, "monotonic column must stay exact");
            assert!(
                instrs.iter().all(|ins| ins.tag & 64 == 0),
                "no kernel bit on exact bound: {instrs:?}"
            );
            for (i, &xi) in col.iter().enumerate() {
                assert_eq!(
                    outs[0][i].to_bits(),
                    (theta[0] * xi).sin().to_bits(),
                    "sin lane {i}"
                );
                assert_eq!(
                    outs[1][i].to_bits(),
                    (theta[1] * xi).cos().to_bits(),
                    "cos lane {i}"
                );
                assert_eq!(
                    outs[2][i].to_bits(),
                    (-theta[2] * xi).exp().to_bits(),
                    "exp lane {i}"
                );
            }
        }
        // m < 64: never kernel mode, even shuffled; still bit-exact.
        let small = shuffled((0..32).map(|i| i as f64 * 0.31).collect(), 99);
        let (km, instrs, outs) = eval(&small);
        assert!(!km && instrs.iter().all(|ins| ins.tag & 64 == 0));
        for (i, &xi) in small.iter().enumerate() {
            assert_eq!(
                outs[0][i].to_bits(),
                (theta[0] * xi).sin().to_bits(),
                "small sin {i}"
            );
        }
    }
}
