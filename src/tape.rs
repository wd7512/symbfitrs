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
}

/// One parameter-dependent op, pre-decoded at bind time.
///
/// `tag` selects the operation: 0 Const, 1 Param, 2 PowI, 3..=21 Un and
/// 22..=31 Bin, both in enum declaration order. `out` is the destination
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
    }
    (off, total)
}

/// Decode op `i` into an [`Instr`] using the resolved `off`/`width`.
fn decode(op: &Op, i: usize, off: &[usize], width: &[usize]) -> Instr {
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
            ins.tag = 3 + u as u8;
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
fn run_one(buf: &mut [f64], ins: Instr, theta: &[f64], m: usize) {
    let out = ins.out as usize;
    let (a, wa) = decode_loc(ins.a, m);
    let (b, wb) = decode_loc(ins.b, m);
    let args = [(a, wa), (b, wb)];
    let w = wa.max(wb);
    match ins.tag {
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
        5 => unary_selected(
            buf,
            out,
            a,
            wa,
            crate::fastmath::exp_eval,
            crate::fastmath::exp_needs_fixup,
            f64::exp,
            cfg!(feature = "fast-exp"),
        ),
        6 => unary(buf, out, a, wa, f64::ln),
        7 => unary(buf, out, a, wa, crate::trig::sin_eval),
        8 => unary(buf, out, a, wa, crate::trig::cos_eval),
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

impl Bound {
    /// Bind `prog` to data columns (each of length `m`); `n_params` checks parameter indices.
    pub fn new(
        prog: Arc<Program>,
        vars: &[Vec<f64>],
        m: usize,
        n_params: usize,
    ) -> Result<Bound, String> {
        let n = prog.ops.len();
        let mut width = vec![1usize; n];
        let mut is_dyn = vec![false; n];
        for (i, op) in prog.ops.iter().enumerate() {
            match *op {
                Op::Var(j) => {
                    if j as usize >= vars.len() {
                        return Err(format!("var {j} but only {} data columns", vars.len()));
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
        let (off, total) = offsets(&prog, &width, &is_dyn);
        // Operand offsets use 31 bits. Reject oversized layouts before narrowing or allocating.
        if total > MAX_SLOTS {
            return Err("expression tape exceeds the 31-bit buffer limit".into());
        }
        let mut bound = Bound {
            program: prog,
            off,
            width,
            instrs: Vec::with_capacity(n),
            buf: vec![0.0; total],
            m,
        };
        for (i, &dynamic) in is_dyn.iter().enumerate() {
            // Decode in the same traversal that evaluates static registers.
            let op = &bound.program.ops[i];
            if dynamic {
                bound.instrs.push(decode(op, i, &bound.off, &bound.width));
            } else {
                match *op {
                    Op::Var(j) => {
                        let o = bound.off[i];
                        bound.buf[o..o + m].copy_from_slice(&vars[j as usize][..m]);
                    }
                    op => {
                        let ins = decode(&op, i, &bound.off, &bound.width);
                        run_one(&mut bound.buf, ins, &[], m);
                    }
                }
            }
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

    /// Run the parameter-dependent ops for `theta`, walking the
    /// pre-decoded instruction stream in program order.
    pub fn eval(&mut self, theta: &[f64]) {
        let m = self.m;
        for ins in &self.instrs {
            run_one(&mut self.buf, *ins, theta, m);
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
}
