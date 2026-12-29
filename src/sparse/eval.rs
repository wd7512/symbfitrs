//! One term's tape on a block of rows: its values, and bounds that prove where it is zero.

use crate::expr::{bin_f, un_f};
use crate::tape::{Bin, Op, Program, Un};

/// Rows evaluated together.
pub(super) const BLOCK: usize = 64;

pub(super) type Range = (f64, f64);
const ANY: Range = (f64::NEG_INFINITY, f64::INFINITY);
const ZERO: Range = (0.0, 0.0);

/// The range of `values`.
pub(super) fn hull(values: impl IntoIterator<Item = f64>) -> Range {
    let empty = (f64::INFINITY, f64::NEG_INFINITY);
    values.into_iter().fold(empty, |(lo, hi), v| {
        if v.is_nan() {
            ANY
        } else {
            (lo.min(v), hi.max(v))
        }
    })
}

fn powi_range((lo, hi): Range, k: i32) -> Range {
    let ends = hull([lo.powi(k), hi.powi(k)]);
    match (lo <= 0.0 && hi >= 0.0, k) {
        (true, ..0) => ANY,
        (true, _) if k % 2 == 0 => (0.0, ends.1),
        _ => ends,
    }
}

fn un_range(op: Un, (lo, hi): Range) -> Range {
    match op {
        Un::Neg => (-hi, -lo),
        Un::Exp => (lo.exp(), hi.exp()),
        Un::Sin | Un::Cos => (-1.0, 1.0),
        Un::Tanh => (lo.tanh(), hi.tanh()),
        Un::Abs if lo >= 0.0 => (lo, hi),
        Un::Abs if hi <= 0.0 => (-hi, -lo),
        Un::Abs => (0.0, hi.max(-lo)),
        _ => ANY,
    }
}

fn bin_range(op: Bin, a: Range, b: Range) -> Range {
    let finite = |r: Range| r.0.is_finite() && r.1.is_finite();
    let corners =
        |f: fn(f64, f64) -> f64| hull([f(a.0, b.0), f(a.0, b.1), f(a.1, b.0), f(a.1, b.1)]);
    match op {
        Bin::Add => hull([a.0 + b.0, a.1 + b.1]),
        Bin::Sub => hull([a.0 - b.1, a.1 - b.0]),
        Bin::MulZ if a == ZERO => ZERO,
        Bin::Mul | Bin::MulZ if a == ZERO && finite(b) || b == ZERO && finite(a) => ZERO,
        Bin::Mul | Bin::MulZ => corners(|a, b| a * b),
        Bin::Div if b.0 > 0.0 || b.1 < 0.0 => corners(|a, b| a / b),
        Bin::Max => (a.0.max(b.0), a.1.max(b.1)),
        Bin::Min => (a.0.min(b.0), a.1.min(b.1)),
        _ => ANY,
    }
}

/// Whether every output of `program` is exactly zero for data within `x`. Rounding is monotone,
/// so a bound that is zero stays zero in the evaluation.
pub(super) fn is_zero(program: &Program, x: &[Range], theta: &[f64]) -> bool {
    let mut r: Vec<Range> = Vec::with_capacity(program.ops.len());
    for &op in &program.ops {
        let of = |a: u32| r[a as usize];
        let range = match op {
            Op::Const(c) => (c, c),
            Op::Var(j) => x[j as usize],
            Op::Param(j) => (theta[j as usize], theta[j as usize]),
            Op::PowI(a, k) => powi_range(of(a), k),
            Op::Un(u, a) => un_range(u, of(a)),
            Op::Bin(o, a, b) => bin_range(o, of(a), of(b)),
            Op::Select(..) => ANY,
        };
        r.push(range);
    }
    program.outputs.iter().all(|o| r[o[0] as usize] == ZERO)
}

fn select(out: &mut [f64], c: &[f64], a: &[f64], b: &[f64]) {
    for (k, o) in out.iter_mut().enumerate() {
        *o = match c[k] {
            c if c.is_nan() => c,
            0.0 => b[k],
            _ => a[k],
        };
    }
}

/// Evaluate `program` on the `n` rows from `from`; `regs` then holds `BLOCK` values per op.
pub(super) fn eval(
    program: &Program,
    x: &[Vec<f64>],
    (from, n): (usize, usize),
    theta: &[f64],
    regs: &mut Vec<f64>,
) {
    regs.resize(program.ops.len() * BLOCK, 0.0);
    for (i, &op) in program.ops.iter().enumerate() {
        let (done, rest) = regs.split_at_mut(i * BLOCK);
        let out = &mut rest[..n];
        let arg = |a: u32| &done[a as usize * BLOCK..][..n];
        match op {
            Op::Const(c) => out.fill(c),
            Op::Var(j) => out.copy_from_slice(&x[j as usize][from..from + n]),
            Op::Param(j) => out.fill(theta[j as usize]),
            Op::PowI(a, k) => out.iter_mut().zip(arg(a)).for_each(|(o, a)| *o = a.powi(k)),
            Op::Un(u, a) => (out.iter_mut().zip(arg(a))).for_each(|(o, a)| *o = un_f(u, *a)),
            Op::Bin(b, l, r) => {
                let pairs = arg(l).iter().zip(arg(r));
                (out.iter_mut().zip(pairs)).for_each(|(o, (l, r))| *o = bin_f(b, *l, *r));
            }
            Op::Select(c, a, b) => select(out, arg(c), arg(a), arg(b)),
        }
    }
}
