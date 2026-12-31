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

use crate::expr::compare;
use crate::special::{expwerfc, modulo, sign, step, wrap};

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
    Lt,
    Le,
    /// Euclidean remainder in `[0, b)` for a positive finite constant period `b`.
    Mod,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op<C = f64> {
    Const(C),
    Var(u32),
    Param(u32),
    Un(Un, u32),
    Bin(Bin, u32, u32),
    PowI(u32, i32),
    Select(u32, u32, u32),
}

#[derive(Clone, Debug)]
pub struct Program {
    pub ops: Vec<Op>,
    pub outputs: Vec<Vec<u32>>,
}

/// A program bound to data: widths, offsets and pre-evaluated static registers.
#[derive(Clone, Debug)]
pub struct Bound {
    program: Arc<Program>,
    off: Vec<usize>,
    width: Vec<usize>,
    instrs: Vec<Instr>, // parameter-dependent ops, pre-decoded, in order
    at: Vec<usize>,     // the op each of `instrs` came from
    buf: Vec<f64>,
    m: usize,
}

/// One parameter-dependent op, pre-decoded at bind time.
///
/// `tag` selects the operation: 0 Const, 1 Param, 2 PowI, 3..=21 Un and
/// 22..=34 Bin, both in enum declaration order, 35 Select, 36 a sine and cosine
/// together (`out` the sine's offset, `b` the cosine's). `out` is the destination
/// buffer offset; `a`/`b` are operand locations ([`encode_loc`]), except
/// that Param stores its theta index in `a` and PowI stores its exponent
/// bits in `b`; `c` holds a Const value or the bits of the third Select location.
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

/// For a sine and a cosine of the same column, the other op of the two; they share one
/// pass, at the earlier. `usize::MAX` for every other op, and empty, costing a fit
/// nothing, unless the formula takes both of some column.
fn pairs(prog: &Program, width: &[usize], dynamic: &[bool]) -> Vec<usize> {
    let column = |i: usize| dynamic[i] && width[i] != 1;
    let takes = |f: Un| {
        let mut ops = prog.ops.iter().enumerate();
        ops.any(|(i, op)| matches!(*op, Op::Un(u, _) if u == f) && column(i))
    };
    if !(takes(Un::Sin) && takes(Un::Cos)) {
        return Vec::new();
    }
    let mut with = vec![usize::MAX; prog.ops.len()];
    let mut first = vec![usize::MAX; prog.ops.len()];
    for (i, op) in prog.ops.iter().enumerate() {
        let Op::Un(Un::Sin | Un::Cos, x) = *op else {
            continue;
        };
        if !column(i) {
            continue;
        }
        let j = first[x as usize];
        if j == usize::MAX {
            first[x as usize] = i;
        } else if with[j] == usize::MAX && prog.ops[j] != *op {
            (with[j], with[i]) = (i, j);
        }
    }
    with
}

fn offsets(
    prog: &Program,
    width: &[usize],
    dynamic: &[bool],
    with: &[usize],
    mut last: Vec<usize>,
) -> (Vec<usize>, usize) {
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
        // The later of a pair is written early, so it can't take over a dead register.
        if dynamic[i] && with.get(i).is_none_or(|&j| j >= i) && *head != usize::MAX {
            off.push(off[*head]);
            *head = last[*head];
        } else {
            off.push(total);
            total = total.saturating_add(width[i]);
        }
        op.visit_args(|r| {
            let r = r as usize;
            // A duplicate operand cannot free twice: the new link is MAX or an earlier register (< i).
            if dynamic[r] && last[r] == i {
                last[r] = std::mem::replace(&mut free[pool(r)], r);
            }
        });
    }
    (off, total)
}

/// Decode op `i` into an [`Instr`] using the resolved `off`/`width`.
fn decode(op: &Op, i: usize, off: &[usize], width: &[usize]) -> Instr {
    let loc = |r: u32| encode_loc(off[r as usize], width[r as usize]);
    let (tag, a, b, c) = match *op {
        Op::Const(c) => (0, 0, 0, c),
        Op::Var(_) => unreachable!("data copied at bind time"),
        Op::Param(j) => (1, j, 0, 0.0),
        Op::PowI(x, n) => (2, loc(x), n as u32, 0.0),
        Op::Un(u, x) => (3 + u as u8, loc(x), 0, 0.0),
        Op::Bin(op, x, y) => (22 + op as u8, loc(x), loc(y), 0.0),
        Op::Select(c, x, y) => (35, loc(c), loc(x), f64::from_bits(loc(y) as u64)),
    };
    let out = off[i] as u32;
    Instr { tag, out, a, b, c }
}

const _: () = assert!(std::mem::size_of::<Instr>() == 24);

fn select(buf: &mut [f64], out: usize, [c, a, b]: [(usize, usize); 3]) {
    let w = c.1.max(a.1).max(b.1);
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    let [c, a, b] = [c, a, b].map(|loc| input(pre, post, w, loc));
    let choose = |x: f64, yes, no| match x {
        0.0 => no,
        v if v.is_nan() => v,
        _ => yes,
    };
    match (c, a, b) {
        ([x], _, _) if x.is_nan() => dst.fill(*x),
        ([x], _, _) => match if *x != 0.0 { a } else { b } {
            [v] => dst.fill(*v),
            src => dst.copy_from_slice(src),
        },
        (_, [yes], [no]) => {
            for (d, &x) in dst.iter_mut().zip(c) {
                *d = choose(x, *yes, *no);
            }
        }
        _ => {
            let at = |v: &[f64], i| v[if v.len() == 1 { 0 } else { i }];
            for (i, (d, &x)) in dst.iter_mut().zip(c).enumerate() {
                *d = choose(x, at(a, i), at(b, i));
            }
        }
    }
}

/// A sine (tag 7), a cosine (8) or both (36) of a column `w` wide.
#[inline(always)]
fn periodic(buf: &mut [f64], ins: Instr, w: usize) {
    let [x, out, cos] = [ins.a, ins.out, ins.b].map(|loc| decode_loc(loc, 0).0);
    let cos = if ins.tag == 36 { cos } else { out };
    let column = |at: usize, wanted: bool| if wanted { at..at + w } else { 0..0 };
    let [x, sin, cos] = buf
        .get_disjoint_mut([
            column(x, true),
            column(out, ins.tag != 8),
            column(cos, ins.tag != 7),
        ])
        .expect("distinct registers");
    crate::trig::sin_cos(x, sin, cos);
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
        5 => unary(buf, out, a, wa, f64::exp),
        6 => unary(buf, out, a, wa, f64::ln),
        // A single value goes to std: a block of eight would be wasted on it.
        7 if wa == 1 => unary(buf, out, a, wa, f64::sin),
        8 if wa == 1 => unary(buf, out, a, wa, f64::cos),
        7 | 8 | 36 => periodic(buf, ins, wa),
        9 => unary(buf, out, a, wa, f64::tan),
        10 => unary(buf, out, a, wa, f64::tanh),
        11 => unary(buf, out, a, wa, f64::sinh),
        12 => unary(buf, out, a, wa, f64::cosh),
        13 => unary(buf, out, a, wa, f64::atan),
        14 => unary(buf, out, a, wa, f64::asin),
        15 => unary(buf, out, a, wa, f64::acos),
        16 => unary(buf, out, a, wa, f64::abs),
        17 => unary(buf, out, a, wa, sign),
        18 => unary(buf, out, a, wa, libm::erf),
        19 => unary(buf, out, a, wa, libm::erfc),
        20 => unary(buf, out, a, wa, step),
        21 => unary(buf, out, a, wa, wrap),
        22 => binary(buf, out, args, w, |x, y| x + y),
        23 => binary(buf, out, args, w, |x, y| x - y),
        24 => binary(buf, out, args, w, |x, y| x * y),
        25 => binary(buf, out, args, w, |x, y| if x == 0.0 { 0.0 } else { x * y }),
        26 => binary(buf, out, args, w, |x, y| x / y),
        27 => binary(buf, out, args, w, f64::powf),
        28 => binary(buf, out, args, w, f64::max),
        29 => binary(buf, out, args, w, f64::min),
        30 => binary(buf, out, args, w, f64::atan2),
        31 => binary(buf, out, args, w, expwerfc),
        32 => binary(buf, out, args, w, |x, y| compare(x, y, x < y)),
        33 => binary(buf, out, args, w, |x, y| compare(x, y, x <= y)),
        34 => binary(buf, out, args, w, modulo),
        35 => select(
            buf,
            out,
            [args[0], args[1], decode_loc(ins.c.to_bits() as u32, m)],
        ),
        _ => unreachable!(),
    }
}

type Shapes = (Vec<usize>, Vec<bool>, Vec<usize>);

/// Each register's width, whether it depends on a parameter, and the last op to read it.
fn shapes(prog: &Program, columns: usize, m: usize, n_params: usize) -> Result<Shapes, String> {
    let n = prog.ops.len();
    let mut width = vec![1usize; n];
    let mut is_dyn = vec![false; n];
    let mut last = vec![usize::MAX; n];
    for (i, op) in prog.ops.iter().enumerate() {
        match *op {
            Op::Var(j) => {
                if j as usize >= columns {
                    return Err(format!("var {j} but only {columns} data columns"));
                }
                width[i] = m;
            }
            Op::Param(j) => {
                if j as usize >= n_params {
                    return Err(format!("param {j} out of range (p = {n_params})"));
                }
                is_dyn[i] = true;
            }
            _ => op.visit_args(|r| {
                last[r as usize] = i;
                width[i] = width[i].max(width[r as usize]);
                is_dyn[i] |= is_dyn[r as usize];
            }),
        }
    }
    Ok((width, is_dyn, last))
}

impl Bound {
    /// Bind `prog` to data columns (each of length `m`); `n_params` checks parameter indices.
    pub fn new(
        prog: Arc<Program>,
        vars: &[Vec<f64>],
        m: usize,
        n_params: usize,
    ) -> Result<Bound, String> {
        let bound = Self::checked(prog, vars, m, n_params, true)?;
        Ok(bound.expect("asked to bind"))
    }

    /// Make every check of [`Bound::new`], then bind only if asked: the buffer can be
    /// gigabytes.
    pub(crate) fn checked(
        prog: Arc<Program>,
        vars: &[Vec<f64>],
        m: usize,
        n_params: usize,
        bind: bool,
    ) -> Result<Option<Bound>, String> {
        let n = prog.ops.len();
        let (width, is_dyn, last) = shapes(&prog, vars.len(), m, n_params)?;
        let with = pairs(&prog, &width, &is_dyn);
        let (off, total) = offsets(&prog, &width, &is_dyn, &with, last);
        // Operand offsets use 31 bits. Reject oversized layouts before narrowing or allocating.
        if total > MAX_SLOTS {
            return Err("expression tape exceeds the 31-bit buffer limit".into());
        }
        for o in &prog.outputs {
            let n = o.len();
            if n != 1 && n != m {
                return Err(format!("output has {n} registers, expected 1 or {m}"));
            }
            if n > 1 && o.iter().any(|&r| width[r as usize] != 1) {
                return Err("row-wise outputs must be scalar registers".into());
            }
        }
        if !bind {
            return Ok(None);
        }
        let mut bound = Bound {
            program: prog,
            off,
            width,
            instrs: Vec::with_capacity(n),
            at: Vec::with_capacity(n),
            buf: {
                crate::room::require(total);
                vec![0.0; total]
            },
            m,
        };
        for (i, &dynamic) in is_dyn.iter().enumerate() {
            // Decode in the same traversal that evaluates static registers.
            let op = &bound.program.ops[i];
            if dynamic {
                bound.push(i, with.get(i).copied().unwrap_or(usize::MAX));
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
        Ok(Some(bound))
    }

    /// Decodes dynamic op `i`. A sine or cosine paired with op `j` computes both if it is
    /// the earlier of the two, and needs no instruction if it is the later.
    fn push(&mut self, i: usize, j: usize) {
        if j < i {
            return;
        }
        let mut ins = decode(&self.program.ops[i], i, &self.off, &self.width);
        if j != usize::MAX {
            let (sin, cos) = if ins.tag == 7 { (i, j) } else { (j, i) };
            (ins.tag, ins.out, ins.b) = (36, self.off[sin] as u32, self.off[cos] as u32);
        }
        self.instrs.push(ins);
        self.at.push(i);
    }

    pub fn n_dynamic_ops(&self) -> usize {
        self.instrs.len()
    }

    /// Run the parameter-dependent ops for `theta`, walking the
    /// pre-decoded instruction stream in program order.
    pub fn eval(&mut self, theta: &[f64]) {
        self.run(theta, 0, self.instrs.len());
    }

    /// Run the first `ops` ops, which use no later one: enough for the outputs that need no more.
    pub(crate) fn eval_head(&mut self, ops: usize, theta: &[f64]) {
        let end = self.at.partition_point(|&i| i < ops);
        self.run(theta, 0, end);
    }

    /// Run the other ops, after `eval_head` at the same values of the parameters it read. They
    /// may reuse its working registers, so run `eval_head` again before the next call.
    pub(crate) fn eval_tail(&mut self, ops: usize, theta: &[f64]) {
        let start = self.at.partition_point(|&i| i < ops);
        self.run(theta, start, self.instrs.len());
    }

    #[inline(never)] // one copy of the loop, pinned in build.rs
    fn run(&mut self, theta: &[f64], from: usize, to: usize) {
        let m = self.m;
        for ins in &self.instrs[from..to] {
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
    fn a_shared_sine_and_cosine_survive_the_head_and_reused_registers() {
        // cos(a x) is computed with the sine in the head, while (a x)^2 reuses registers.
        let program = Program {
            ops: vec![
                Op::Param(0),
                Op::Var(0),
                Op::Bin(Bin::Mul, 0, 1),
                Op::Un(Un::Sin, 2),
                Op::PowI(2, 2),
                Op::PowI(4, 2),
                Op::Un(Un::Cos, 2),
                Op::Bin(Bin::Add, 5, 6),
            ],
            outputs: vec![vec![3], vec![7]],
        };
        let x: Vec<f64> = (0..21).map(f64::from).collect();
        let mut tape = Bound::new(Arc::new(program), std::slice::from_ref(&x), 21, 1).unwrap();
        assert_eq!(tape.n_dynamic_ops(), 6);
        let (mut sin, mut tail) = (vec![0.0; 21], vec![0.0; 21]);
        for a in [0.3, -2.0] {
            tape.eval_head(4, &[a]);
            tape.output_into(0, &mut sin);
            tape.eval_tail(4, &[a]);
            tape.output_into(1, &mut tail);
            for (i, &v) in x.iter().enumerate() {
                let u = a * v;
                assert!((sin[i] - u.sin()).abs() < 1e-15);
                assert!((tail[i] - (u.powi(4) + u.cos())).abs() <= 1e-15 * u.powi(4).max(1.0));
            }
        }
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

    /// The tape takes the sines and cosines of a column in blocks.
    fn apply_column(u: Un, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; x.len()];
        match u {
            Un::Sin if x.len() > 1 => crate::trig::sin_cos(x, &mut y, &mut []),
            Un::Cos if x.len() > 1 => crate::trig::sin_cos(x, &mut [], &mut y),
            _ => return x.iter().map(|&v| apply_un(u, v)).collect(),
        }
        y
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
            Bin::Lt => compare(x, y, x < y),
            Bin::Le => compare(x, y, x <= y),
            Bin::Mod => modulo(x, y),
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
        let mut regs: Vec<Vec<f64>> = Vec::with_capacity(prog.ops.len());
        for op in &prog.ops {
            let reg = |r: u32| &regs[r as usize];
            let at = |r: u32, i: usize| {
                let v = reg(r);
                v[if v.len() == 1 { 0 } else { i }]
            };
            let values = match *op {
                Op::Const(c) => vec![c],
                Op::Var(j) => vars[j as usize][..m].to_vec(),
                Op::Param(j) => vec![theta[j as usize]],
                Op::Un(u, a) => apply_column(u, reg(a)),
                Op::PowI(a, n) => reg(a).iter().map(|&x| apply_powi(x, n)).collect(),
                Op::Select(c, a, b) => {
                    let w = reg(c).len().max(reg(a).len()).max(reg(b).len());
                    (0..w)
                        .map(|i| {
                            let x = at(c, i);
                            if x.is_nan() {
                                x
                            } else {
                                at(if x != 0.0 { a } else { b }, i)
                            }
                        })
                        .collect()
                }
                Op::Bin(b, a, c) => {
                    let w = reg(a).len().max(reg(c).len());
                    (0..w).map(|i| apply_bin(b, at(a, i), at(c, i))).collect()
                }
            };
            regs.push(values);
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
        const BINS: [Bin; 13] = [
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
            Bin::Lt,
            Bin::Le,
            Bin::Mod,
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
        let mask = push_op(&mut ops, Op::Bin(Bin::Lt, sv, ss));
        for cond in [zero, ss, sv, mask] {
            for a in [ss, sv] {
                for b in [ss, sv] {
                    outputs.push(vec![push_op(&mut ops, Op::Select(cond, a, b))]);
                }
            }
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

    /// Enumerates compiled tapes (f/fj/sep/split), hence long.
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
        for (expr, theta) in cases {
            let c = crate::expr::compile(expr, &["x".to_string()], None).unwrap();
            let theta2: Vec<f64> = theta.iter().map(|v| v + 0.13).collect();
            let mut tapes = vec![c.f.clone(), c.fj.clone(), c.split.0.clone()];
            if let Some(sep) = &c.sep {
                n_sep += 1;
                tapes.push(sep.clone());
            }
            for prog in tapes {
                assert_bit_identical(prog, std::slice::from_ref(&x), &[theta, &theta2]);
            }
        }
        assert!(n_sep > 0, "no case produced a sep tape");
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
