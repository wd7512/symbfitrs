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
    Div,
    Pow,
    Max,
    Min,
    Atan2,
    ExpWErfc,
}

impl Un {
    pub(crate) fn kernel(self) -> fn(f64) -> f64 {
        match self {
            Self::Neg => |x| -x,
            Self::Sqrt => f64::sqrt,
            Self::Exp => f64::exp,
            Self::Log => f64::ln,
            Self::Sin => f64::sin,
            Self::Cos => f64::cos,
            Self::Tan => f64::tan,
            Self::Tanh => f64::tanh,
            Self::Sinh => f64::sinh,
            Self::Cosh => f64::cosh,
            Self::Atan => f64::atan,
            Self::Asin => f64::asin,
            Self::Acos => f64::acos,
            Self::Abs => f64::abs,
            Self::Sign => sign,
            Self::Erf => libm::erf,
            Self::Erfc => libm::erfc,
            Self::Step => step,
            Self::Wrap => wrap,
        }
    }
}

impl Bin {
    pub(crate) fn kernel(self) -> fn(f64, f64) -> f64 {
        match self {
            Self::Add => |x, y| x + y,
            Self::Sub => |x, y| x - y,
            Self::Mul => |x, y| x * y,
            Self::Div => |x, y| x / y,
            Self::Pow => f64::powf,
            Self::Max => f64::max,
            Self::Min => f64::min,
            Self::Atan2 => f64::atan2,
            Self::ExpWErfc => expwerfc,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Op {
    Const(f64),
    Var(u32),
    Param(u32),
    Unary(Un, u32),
    Binary(Bin, u32, u32),
    PowI(u32, i32),
}

impl Op {
    fn args(&self) -> [Option<u32>; 2] {
        match *self {
            Self::Const(_) | Self::Var(_) | Self::Param(_) => [None, None],
            Self::Unary(_, a) | Self::PowI(a, _) => [Some(a), None],
            Self::Binary(_, a, b) => [Some(a), (a != b).then_some(b)],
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
    dynamic: Vec<u32>, // parameter-dependent ops, in order
    buf: Vec<f64>,
    m: usize,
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
    let mut free = [Vec::new(), Vec::new()];
    let mut off = Vec::with_capacity(width.len());
    let mut total = 0;
    for (i, op) in prog.ops.iter().enumerate() {
        let reused = dynamic[i].then(|| free[pool(i)].pop()).flatten();
        off.push(reused.unwrap_or_else(|| {
            total += width[i];
            total - width[i]
        }));
        for r in args(op).filter(|&r| dynamic[r] && last[r] == i) {
            free[pool(r)].push(off[r]);
        }
    }
    (off, total)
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
        let mut bound = Bound {
            program: prog,
            off,
            width,
            dynamic: (0..n as u32).filter(|&i| is_dyn[i as usize]).collect(),
            buf: vec![0.0; total],
            m,
        };
        for i in 0..n {
            if !is_dyn[i] {
                match bound.program.ops[i] {
                    Op::Var(j) => {
                        let o = bound.off[i];
                        bound.buf[o..o + m].copy_from_slice(&vars[j as usize][..m]);
                    }
                    _ => bound.exec(i, &[]),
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
        self.dynamic.len()
    }

    #[inline]
    fn exec(&mut self, i: usize, theta: &[f64]) {
        use Op::*;
        let o = self.off[i];
        let w = self.width[i];
        let at = |r: u32| (self.off[r as usize], self.width[r as usize]);
        let buf = &mut self.buf;
        match self.program.ops[i] {
            Const(c) => buf[o] = c,
            Var(_) => {}
            Param(j) => buf[o] = theta[j as usize],
            Binary(Bin::Add, a, b) => binary(buf, o, [at(a), at(b)], w, |x, y| x + y),
            Binary(Bin::Sub, a, b) => binary(buf, o, [at(a), at(b)], w, |x, y| x - y),
            Binary(Bin::Mul, a, b) => binary(buf, o, [at(a), at(b)], w, |x, y| x * y),
            Binary(Bin::Div, a, b) => binary(buf, o, [at(a), at(b)], w, |x, y| x / y),
            Binary(op, a, b) => binary(buf, o, [at(a), at(b)], w, op.kernel()),
            PowI(a, n) => {
                let a = at(a).0;
                match n {
                    2 => unary(buf, o, a, w, |x| x * x),
                    3 => unary(buf, o, a, w, |x| x * x * x),
                    -1 => unary(buf, o, a, w, |x| 1.0 / x),
                    -2 => unary(buf, o, a, w, |x| 1.0 / (x * x)),
                    _ => unary(buf, o, a, w, |x| x.powi(n)),
                }
            }
            Unary(Un::Neg, a) => unary(buf, o, at(a).0, w, |x| -x),
            Unary(Un::Sqrt, a) => unary(buf, o, at(a).0, w, f64::sqrt),
            Unary(Un::Abs, a) => unary(buf, o, at(a).0, w, f64::abs),
            Unary(Un::Exp, a) => unary(buf, o, at(a).0, w, f64::exp),
            Unary(Un::Log, a) => unary(buf, o, at(a).0, w, f64::ln),
            Unary(Un::Tanh, a) => unary(buf, o, at(a).0, w, f64::tanh),
            Unary(Un::Sin, a) => unary(buf, o, at(a).0, w, f64::sin),
            Unary(Un::Cos, a) => unary(buf, o, at(a).0, w, f64::cos),
            Unary(op, a) => unary(buf, o, at(a).0, w, op.kernel()),
        }
    }

    /// Run the parameter-dependent ops for `theta`.
    pub fn eval(&mut self, theta: &[f64]) {
        for k in 0..self.dynamic.len() {
            let i = self.dynamic[k] as usize;
            self.exec(i, theta);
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
    fn exp_decay_and_static_hoisting() {
        // f = b1 * exp(-b2 * x)
        let p = Program {
            ops: vec![
                Op::Param(0),
                Op::Param(1),
                Op::Var(0),
                Op::Binary(Bin::Mul, 1, 2),
                Op::Unary(Un::Neg, 3),
                Op::Unary(Un::Exp, 4),
                Op::Binary(Bin::Mul, 0, 5),
                Op::Const(2.0),
                Op::Var(0),
                Op::Binary(Bin::Mul, 7, 8),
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
    fn vector_chain_reuses_dead_registers() {
        let m = 100;
        let mut ops = vec![Op::Var(0), Op::Param(0), Op::Binary(Bin::Mul, 0, 1)];
        for i in 3..100 {
            ops.push(Op::Binary(Bin::Add, i - 1, 0));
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
}
