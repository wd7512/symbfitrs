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
    /// Parameter-dependent ops, in program order, pre-decoded (see [`Instr`]).
    instrs: Vec<Instr>,
    buf: Vec<f64>,
    m: usize,
}

/// One pre-decoded instruction: a parameter-dependent op with its buffer slots
/// and operand locations already resolved.
///
/// Decoding at bind time replaces the per-evaluation work of indexing
/// `off`/`width` for the op and each operand, dispatching on `Op` then on
/// `Un`/`Bin`, branching on operand widths, and resolving each operand's
/// pre/post segment, with a single dispatch on this enum. The variant
/// encodes both the operation and the width shape (scalar/vector per
/// operand), so the loops below never re-derive either.
///
/// Bit-identity invariant: instructions execute in program order over the
/// buffer slots assigned by `offsets`, and every arm applies exactly the
/// operation its source op denotes, to exactly the same inputs, element by
/// element. Operand fields store the operand's offset within the pre- or
/// post-destination segment (the segment split around the destination),
/// with the top bit set when the operand lies in the post segment.
#[derive(Clone, Copy, Debug)]
enum Instr {
    Const(u32, f64),
    Param(u32, u32),
    // Unary ops: S = scalar (width 1), V = vector (width m).
    NegS(u32, u32),
    NegV(u32, u32),
    SqrtS(u32, u32),
    SqrtV(u32, u32),
    ExpS(u32, u32),
    ExpV(u32, u32),
    LogS(u32, u32),
    LogV(u32, u32),
    SinS(u32, u32),
    SinV(u32, u32),
    CosS(u32, u32),
    CosV(u32, u32),
    TanS(u32, u32),
    TanV(u32, u32),
    TanhS(u32, u32),
    TanhV(u32, u32),
    SinhS(u32, u32),
    SinhV(u32, u32),
    CoshS(u32, u32),
    CoshV(u32, u32),
    AtanS(u32, u32),
    AtanV(u32, u32),
    AsinS(u32, u32),
    AsinV(u32, u32),
    AcosS(u32, u32),
    AcosV(u32, u32),
    AbsS(u32, u32),
    AbsV(u32, u32),
    SignS(u32, u32),
    SignV(u32, u32),
    ErfS(u32, u32),
    ErfV(u32, u32),
    ErfcS(u32, u32),
    ErfcV(u32, u32),
    StepS(u32, u32),
    StepV(u32, u32),
    WrapS(u32, u32),
    WrapV(u32, u32),
    // PowI: special exponents get their own variants, the rest carry `i32`.
    Pow2S(u32, u32),
    Pow2V(u32, u32),
    Pow3S(u32, u32),
    Pow3V(u32, u32),
    PowM1S(u32, u32),
    PowM1V(u32, u32),
    PowM2S(u32, u32),
    PowM2V(u32, u32),
    PowIS(u32, u32, i32),
    PowIV(u32, u32, i32),
    // Binary ops: suffix = (a shape, b shape), S scalar / V vector.
    AddSS(u32, u32, u32),
    AddSV(u32, u32, u32),
    AddVS(u32, u32, u32),
    AddVV(u32, u32, u32),
    SubSS(u32, u32, u32),
    SubSV(u32, u32, u32),
    SubVS(u32, u32, u32),
    SubVV(u32, u32, u32),
    MulSS(u32, u32, u32),
    MulSV(u32, u32, u32),
    MulVS(u32, u32, u32),
    MulVV(u32, u32, u32),
    MulZSS(u32, u32, u32),
    MulZSV(u32, u32, u32),
    MulZVS(u32, u32, u32),
    MulZVV(u32, u32, u32),
    DivSS(u32, u32, u32),
    DivSV(u32, u32, u32),
    DivVS(u32, u32, u32),
    DivVV(u32, u32, u32),
    PowSS(u32, u32, u32),
    PowSV(u32, u32, u32),
    PowVS(u32, u32, u32),
    PowVV(u32, u32, u32),
    MaxSS(u32, u32, u32),
    MaxSV(u32, u32, u32),
    MaxVS(u32, u32, u32),
    MaxVV(u32, u32, u32),
    MinSS(u32, u32, u32),
    MinSV(u32, u32, u32),
    MinVS(u32, u32, u32),
    MinVV(u32, u32, u32),
    Atan2SS(u32, u32, u32),
    Atan2SV(u32, u32, u32),
    Atan2VS(u32, u32, u32),
    Atan2VV(u32, u32, u32),
    ExpWErfcSS(u32, u32, u32),
    ExpWErfcSV(u32, u32, u32),
    ExpWErfcVS(u32, u32, u32),
    ExpWErfcVV(u32, u32, u32),
}

/// Top bit of an operand field: the operand lies in the post-destination segment.
const POST: u32 = 1 << 31;

/// Absolute buffer index of a scalar operand encoded relative to `out`.
#[inline(always)]
fn loc_abs(loc: u32, out: u32, w: usize) -> usize {
    if loc & POST != 0 {
        (loc & !POST) as usize + out as usize + w
    } else {
        loc as usize
    }
}

/// Slice of `w` elements for an operand encoded relative to the dst segment.
#[inline(always)]
fn loc_slice<'a>(pre: &'a [f64], post: &'a [f64], loc: u32, w: usize) -> &'a [f64] {
    let rel = (loc & !POST) as usize;
    if loc & POST != 0 {
        &post[rel..rel + w]
    } else {
        &pre[rel..rel + w]
    }
}

#[inline(always)]
fn un_s(buf: &mut [f64], out: u32, a: u32, f: impl Fn(f64) -> f64) {
    let s = loc_abs(a, out, 1);
    buf[out as usize] = f(buf[s]);
}

#[inline(always)]
fn un_v(buf: &mut [f64], out: u32, a: u32, m: usize, f: impl Fn(f64) -> f64) {
    let (pre, tail) = buf.split_at_mut(out as usize);
    let (dst, post) = tail.split_at_mut(m);
    for (d, &s) in dst.iter_mut().zip(loc_slice(pre, post, a, m)) {
        *d = f(s);
    }
}

#[inline(always)]
fn bin_ss(buf: &mut [f64], out: u32, a: u32, b: u32, f: impl Fn(f64, f64) -> f64) {
    let (x, y) = (buf[loc_abs(a, out, 1)], buf[loc_abs(b, out, 1)]);
    buf[out as usize] = f(x, y);
}

#[inline(always)]
fn bin_sv(buf: &mut [f64], out: u32, a: u32, b: u32, m: usize, f: impl Fn(f64, f64) -> f64) {
    let (pre, tail) = buf.split_at_mut(out as usize);
    let (dst, post) = tail.split_at_mut(m);
    let x = loc_slice(pre, post, a, 1)[0];
    for (d, &y) in dst.iter_mut().zip(loc_slice(pre, post, b, m)) {
        *d = f(x, y);
    }
}

#[inline(always)]
fn bin_vs(buf: &mut [f64], out: u32, a: u32, b: u32, m: usize, f: impl Fn(f64, f64) -> f64) {
    let (pre, tail) = buf.split_at_mut(out as usize);
    let (dst, post) = tail.split_at_mut(m);
    let y = loc_slice(pre, post, b, 1)[0];
    for (d, &x) in dst.iter_mut().zip(loc_slice(pre, post, a, m)) {
        *d = f(x, y);
    }
}

#[inline(always)]
fn bin_vv(buf: &mut [f64], out: u32, a: u32, b: u32, m: usize, f: impl Fn(f64, f64) -> f64) {
    let (pre, tail) = buf.split_at_mut(out as usize);
    let (dst, post) = tail.split_at_mut(m);
    let a = loc_slice(pre, post, a, m);
    let b = loc_slice(pre, post, b, m);
    for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
        *d = f(x, y);
    }
}

/// Operand `abs` encoded relative to a destination segment at `out` of width `w`.
#[inline]
fn encode_loc(abs: usize, out: usize, w: usize) -> u32 {
    debug_assert!(abs < out || abs >= out + w, "destination overlaps operand");
    if abs < out {
        abs as u32
    } else {
        POST | (abs - out - w) as u32
    }
}

/// Decode op `i` of a program into an [`Instr`] using the resolved `off`/`width`.
fn decode(op: &Op, i: usize, off: &[usize], width: &[usize]) -> Instr {
    let (out, w) = (off[i] as u32, width[i]);
    let loc = |r: u32| encode_loc(off[r as usize], off[i], w);
    match *op {
        Op::Const(c) => Instr::Const(out, c),
        // Var registers are copied into the buffer at bind time, never executed.
        Op::Var(_) => panic!("Var registers are copied at bind time, not decoded"),
        Op::Param(j) => Instr::Param(out, j),
        Op::Un(u, a) => {
            let s = loc(a);
            if w == 1 {
                match u {
                    Un::Neg => Instr::NegS(out, s),
                    Un::Sqrt => Instr::SqrtS(out, s),
                    Un::Exp => Instr::ExpS(out, s),
                    Un::Log => Instr::LogS(out, s),
                    Un::Sin => Instr::SinS(out, s),
                    Un::Cos => Instr::CosS(out, s),
                    Un::Tan => Instr::TanS(out, s),
                    Un::Tanh => Instr::TanhS(out, s),
                    Un::Sinh => Instr::SinhS(out, s),
                    Un::Cosh => Instr::CoshS(out, s),
                    Un::Atan => Instr::AtanS(out, s),
                    Un::Asin => Instr::AsinS(out, s),
                    Un::Acos => Instr::AcosS(out, s),
                    Un::Abs => Instr::AbsS(out, s),
                    Un::Sign => Instr::SignS(out, s),
                    Un::Erf => Instr::ErfS(out, s),
                    Un::Erfc => Instr::ErfcS(out, s),
                    Un::Step => Instr::StepS(out, s),
                    Un::Wrap => Instr::WrapS(out, s),
                }
            } else {
                match u {
                    Un::Neg => Instr::NegV(out, s),
                    Un::Sqrt => Instr::SqrtV(out, s),
                    Un::Exp => Instr::ExpV(out, s),
                    Un::Log => Instr::LogV(out, s),
                    Un::Sin => Instr::SinV(out, s),
                    Un::Cos => Instr::CosV(out, s),
                    Un::Tan => Instr::TanV(out, s),
                    Un::Tanh => Instr::TanhV(out, s),
                    Un::Sinh => Instr::SinhV(out, s),
                    Un::Cosh => Instr::CoshV(out, s),
                    Un::Atan => Instr::AtanV(out, s),
                    Un::Asin => Instr::AsinV(out, s),
                    Un::Acos => Instr::AcosV(out, s),
                    Un::Abs => Instr::AbsV(out, s),
                    Un::Sign => Instr::SignV(out, s),
                    Un::Erf => Instr::ErfV(out, s),
                    Un::Erfc => Instr::ErfcV(out, s),
                    Un::Step => Instr::StepV(out, s),
                    Un::Wrap => Instr::WrapV(out, s),
                }
            }
        }
        Op::PowI(a, n) => {
            let s = loc(a);
            match (n, w == 1) {
                (2, true) => Instr::Pow2S(out, s),
                (2, false) => Instr::Pow2V(out, s),
                (3, true) => Instr::Pow3S(out, s),
                (3, false) => Instr::Pow3V(out, s),
                (-1, true) => Instr::PowM1S(out, s),
                (-1, false) => Instr::PowM1V(out, s),
                (-2, true) => Instr::PowM2S(out, s),
                (-2, false) => Instr::PowM2V(out, s),
                (_, true) => Instr::PowIS(out, s, n),
                (_, false) => Instr::PowIV(out, s, n),
            }
        }
        Op::Bin(b, a, c) => {
            let (x, y) = (loc(a), loc(c));
            match (width[a as usize] == 1, width[c as usize] == 1) {
                (true, true) => match b {
                    Bin::Add => Instr::AddSS(out, x, y),
                    Bin::Sub => Instr::SubSS(out, x, y),
                    Bin::Mul => Instr::MulSS(out, x, y),
                    Bin::MulZ => Instr::MulZSS(out, x, y),
                    Bin::Div => Instr::DivSS(out, x, y),
                    Bin::Pow => Instr::PowSS(out, x, y),
                    Bin::Max => Instr::MaxSS(out, x, y),
                    Bin::Min => Instr::MinSS(out, x, y),
                    Bin::Atan2 => Instr::Atan2SS(out, x, y),
                    Bin::ExpWErfc => Instr::ExpWErfcSS(out, x, y),
                },
                (true, false) => match b {
                    Bin::Add => Instr::AddSV(out, x, y),
                    Bin::Sub => Instr::SubSV(out, x, y),
                    Bin::Mul => Instr::MulSV(out, x, y),
                    Bin::MulZ => Instr::MulZSV(out, x, y),
                    Bin::Div => Instr::DivSV(out, x, y),
                    Bin::Pow => Instr::PowSV(out, x, y),
                    Bin::Max => Instr::MaxSV(out, x, y),
                    Bin::Min => Instr::MinSV(out, x, y),
                    Bin::Atan2 => Instr::Atan2SV(out, x, y),
                    Bin::ExpWErfc => Instr::ExpWErfcSV(out, x, y),
                },
                (false, true) => match b {
                    Bin::Add => Instr::AddVS(out, x, y),
                    Bin::Sub => Instr::SubVS(out, x, y),
                    Bin::Mul => Instr::MulVS(out, x, y),
                    Bin::MulZ => Instr::MulZVS(out, x, y),
                    Bin::Div => Instr::DivVS(out, x, y),
                    Bin::Pow => Instr::PowVS(out, x, y),
                    Bin::Max => Instr::MaxVS(out, x, y),
                    Bin::Min => Instr::MinVS(out, x, y),
                    Bin::Atan2 => Instr::Atan2VS(out, x, y),
                    Bin::ExpWErfc => Instr::ExpWErfcVS(out, x, y),
                },
                (false, false) => match b {
                    Bin::Add => Instr::AddVV(out, x, y),
                    Bin::Sub => Instr::SubVV(out, x, y),
                    Bin::Mul => Instr::MulVV(out, x, y),
                    Bin::MulZ => Instr::MulZVV(out, x, y),
                    Bin::Div => Instr::DivVV(out, x, y),
                    Bin::Pow => Instr::PowVV(out, x, y),
                    Bin::Max => Instr::MaxVV(out, x, y),
                    Bin::Min => Instr::MinVV(out, x, y),
                    Bin::Atan2 => Instr::Atan2VV(out, x, y),
                    Bin::ExpWErfc => Instr::ExpWErfcVV(out, x, y),
                },
            }
        }
    }
}

/// Execute one decoded instruction. Each arm applies exactly the operation,
/// to exactly the inputs, in exactly the per-element order of the source
/// op's semantics; only the dispatch and operand resolution differ.
#[inline(always)]
fn run_one(buf: &mut [f64], instr: Instr, theta: &[f64], m: usize) {
    match instr {
        Instr::Const(out, c) => buf[out as usize] = c,
        Instr::Param(out, j) => buf[out as usize] = theta[j as usize],
        Instr::NegS(out, a) => un_s(buf, out, a, |x| -x),
        Instr::NegV(out, a) => un_v(buf, out, a, m, |x| -x),
        Instr::SqrtS(out, a) => un_s(buf, out, a, f64::sqrt),
        Instr::SqrtV(out, a) => un_v(buf, out, a, m, f64::sqrt),
        Instr::ExpS(out, a) => un_s(buf, out, a, f64::exp),
        Instr::ExpV(out, a) => un_v(buf, out, a, m, f64::exp),
        Instr::LogS(out, a) => un_s(buf, out, a, f64::ln),
        Instr::LogV(out, a) => un_v(buf, out, a, m, f64::ln),
        Instr::SinS(out, a) => un_s(buf, out, a, f64::sin),
        Instr::SinV(out, a) => un_v(buf, out, a, m, f64::sin),
        Instr::CosS(out, a) => un_s(buf, out, a, f64::cos),
        Instr::CosV(out, a) => un_v(buf, out, a, m, f64::cos),
        Instr::TanS(out, a) => un_s(buf, out, a, f64::tan),
        Instr::TanV(out, a) => un_v(buf, out, a, m, f64::tan),
        Instr::TanhS(out, a) => un_s(buf, out, a, f64::tanh),
        Instr::TanhV(out, a) => un_v(buf, out, a, m, f64::tanh),
        Instr::SinhS(out, a) => un_s(buf, out, a, f64::sinh),
        Instr::SinhV(out, a) => un_v(buf, out, a, m, f64::sinh),
        Instr::CoshS(out, a) => un_s(buf, out, a, f64::cosh),
        Instr::CoshV(out, a) => un_v(buf, out, a, m, f64::cosh),
        Instr::AtanS(out, a) => un_s(buf, out, a, f64::atan),
        Instr::AtanV(out, a) => un_v(buf, out, a, m, f64::atan),
        Instr::AsinS(out, a) => un_s(buf, out, a, f64::asin),
        Instr::AsinV(out, a) => un_v(buf, out, a, m, f64::asin),
        Instr::AcosS(out, a) => un_s(buf, out, a, f64::acos),
        Instr::AcosV(out, a) => un_v(buf, out, a, m, f64::acos),
        Instr::AbsS(out, a) => un_s(buf, out, a, f64::abs),
        Instr::AbsV(out, a) => un_v(buf, out, a, m, f64::abs),
        Instr::SignS(out, a) => un_s(buf, out, a, sign),
        Instr::SignV(out, a) => un_v(buf, out, a, m, sign),
        Instr::ErfS(out, a) => un_s(buf, out, a, libm::erf),
        Instr::ErfV(out, a) => un_v(buf, out, a, m, libm::erf),
        Instr::ErfcS(out, a) => un_s(buf, out, a, libm::erfc),
        Instr::ErfcV(out, a) => un_v(buf, out, a, m, libm::erfc),
        Instr::StepS(out, a) => un_s(buf, out, a, step),
        Instr::StepV(out, a) => un_v(buf, out, a, m, step),
        Instr::WrapS(out, a) => un_s(buf, out, a, wrap),
        Instr::WrapV(out, a) => un_v(buf, out, a, m, wrap),
        Instr::Pow2S(out, a) => un_s(buf, out, a, |x| x * x),
        Instr::Pow2V(out, a) => un_v(buf, out, a, m, |x| x * x),
        Instr::Pow3S(out, a) => un_s(buf, out, a, |x| x * x * x),
        Instr::Pow3V(out, a) => un_v(buf, out, a, m, |x| x * x * x),
        Instr::PowM1S(out, a) => un_s(buf, out, a, |x| 1.0 / x),
        Instr::PowM1V(out, a) => un_v(buf, out, a, m, |x| 1.0 / x),
        Instr::PowM2S(out, a) => un_s(buf, out, a, |x| 1.0 / (x * x)),
        Instr::PowM2V(out, a) => un_v(buf, out, a, m, |x| 1.0 / (x * x)),
        Instr::PowIS(out, a, n) => un_s(buf, out, a, |x| x.powi(n)),
        Instr::PowIV(out, a, n) => un_v(buf, out, a, m, |x| x.powi(n)),
        Instr::AddSS(out, a, b) => bin_ss(buf, out, a, b, |x, y| x + y),
        Instr::AddSV(out, a, b) => bin_sv(buf, out, a, b, m, |x, y| x + y),
        Instr::AddVS(out, a, b) => bin_vs(buf, out, a, b, m, |x, y| x + y),
        Instr::AddVV(out, a, b) => bin_vv(buf, out, a, b, m, |x, y| x + y),
        Instr::SubSS(out, a, b) => bin_ss(buf, out, a, b, |x, y| x - y),
        Instr::SubSV(out, a, b) => bin_sv(buf, out, a, b, m, |x, y| x - y),
        Instr::SubVS(out, a, b) => bin_vs(buf, out, a, b, m, |x, y| x - y),
        Instr::SubVV(out, a, b) => bin_vv(buf, out, a, b, m, |x, y| x - y),
        Instr::MulSS(out, a, b) => bin_ss(buf, out, a, b, |x, y| x * y),
        Instr::MulSV(out, a, b) => bin_sv(buf, out, a, b, m, |x, y| x * y),
        Instr::MulVS(out, a, b) => bin_vs(buf, out, a, b, m, |x, y| x * y),
        Instr::MulVV(out, a, b) => bin_vv(buf, out, a, b, m, |x, y| x * y),
        Instr::MulZSS(out, a, b) => {
            bin_ss(buf, out, a, b, |x, y| if x == 0.0 { 0.0 } else { x * y })
        }
        Instr::MulZSV(out, a, b) => {
            bin_sv(buf, out, a, b, m, |x, y| if x == 0.0 { 0.0 } else { x * y })
        }
        Instr::MulZVS(out, a, b) => {
            bin_vs(buf, out, a, b, m, |x, y| if x == 0.0 { 0.0 } else { x * y })
        }
        Instr::MulZVV(out, a, b) => {
            bin_vv(buf, out, a, b, m, |x, y| if x == 0.0 { 0.0 } else { x * y })
        }
        Instr::DivSS(out, a, b) => bin_ss(buf, out, a, b, |x, y| x / y),
        Instr::DivSV(out, a, b) => bin_sv(buf, out, a, b, m, |x, y| x / y),
        Instr::DivVS(out, a, b) => bin_vs(buf, out, a, b, m, |x, y| x / y),
        Instr::DivVV(out, a, b) => bin_vv(buf, out, a, b, m, |x, y| x / y),
        Instr::PowSS(out, a, b) => bin_ss(buf, out, a, b, f64::powf),
        Instr::PowSV(out, a, b) => bin_sv(buf, out, a, b, m, f64::powf),
        Instr::PowVS(out, a, b) => bin_vs(buf, out, a, b, m, f64::powf),
        Instr::PowVV(out, a, b) => bin_vv(buf, out, a, b, m, f64::powf),
        Instr::MaxSS(out, a, b) => bin_ss(buf, out, a, b, f64::max),
        Instr::MaxSV(out, a, b) => bin_sv(buf, out, a, b, m, f64::max),
        Instr::MaxVS(out, a, b) => bin_vs(buf, out, a, b, m, f64::max),
        Instr::MaxVV(out, a, b) => bin_vv(buf, out, a, b, m, f64::max),
        Instr::MinSS(out, a, b) => bin_ss(buf, out, a, b, f64::min),
        Instr::MinSV(out, a, b) => bin_sv(buf, out, a, b, m, f64::min),
        Instr::MinVS(out, a, b) => bin_vs(buf, out, a, b, m, f64::min),
        Instr::MinVV(out, a, b) => bin_vv(buf, out, a, b, m, f64::min),
        Instr::Atan2SS(out, a, b) => bin_ss(buf, out, a, b, f64::atan2),
        Instr::Atan2SV(out, a, b) => bin_sv(buf, out, a, b, m, f64::atan2),
        Instr::Atan2VS(out, a, b) => bin_vs(buf, out, a, b, m, f64::atan2),
        Instr::Atan2VV(out, a, b) => bin_vv(buf, out, a, b, m, f64::atan2),
        Instr::ExpWErfcSS(out, a, b) => bin_ss(buf, out, a, b, expwerfc),
        Instr::ExpWErfcSV(out, a, b) => bin_sv(buf, out, a, b, m, expwerfc),
        Instr::ExpWErfcVS(out, a, b) => bin_vs(buf, out, a, b, m, expwerfc),
        Instr::ExpWErfcVV(out, a, b) => bin_vv(buf, out, a, b, m, expwerfc),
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
        // Pre-decode every parameter-dependent op, in program order.
        let instrs: Vec<Instr> = (0..n)
            .filter(|&i| is_dyn[i])
            .map(|i| decode(&prog.ops[i], i, &off, &width))
            .collect();
        let mut bound = Bound {
            program: prog,
            off,
            width,
            instrs,
            buf: vec![0.0; total],
            m,
        };
        for (i, &dynamic) in is_dyn.iter().enumerate() {
            if !dynamic {
                match bound.program.ops[i] {
                    Op::Var(j) => {
                        let o = bound.off[i];
                        bound.buf[o..o + m].copy_from_slice(&vars[j as usize][..m]);
                    }
                    op => {
                        let instr = decode(&op, i, &bound.off, &bound.width);
                        run_one(&mut bound.buf, instr, &[], m);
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

    /// Run the parameter-dependent ops for `theta`, walking the pre-decoded
    /// instruction stream in program order.
    pub fn eval(&mut self, theta: &[f64]) {
        let m = self.m;
        for instr in &self.instrs {
            run_one(&mut self.buf, *instr, theta, m);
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

    #[test]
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
        // MulZ edges: 0 * inf is 0, nonzero * inf is inf.
        let vec_zero = push_op(&mut ops, Op::Bin(Bin::Mul, sv, zero));
        outputs.push(vec![push_op(&mut ops, Op::Bin(Bin::MulZ, vec_zero, inf))]);
        outputs.push(vec![push_op(&mut ops, Op::Bin(Bin::MulZ, sv, inf))]);
        outputs.push(vec![push_op(&mut ops, Op::Bin(Bin::MulZ, zero, inf))]);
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
        assert_bit_identical(
            Arc::new(Program { ops, outputs }),
            &[vec![0.25, 0.5, 1.0, 2.0]],
            &[&[0.8], &[2.4], &[3.2]],
        );
    }

    #[test]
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
        for (expr, theta) in cases {
            let c = crate::expr::compile(expr, &["x".to_string()], None).unwrap();
            let theta2: Vec<f64> = theta.iter().map(|v| v + 0.13).collect();
            let mut tapes = vec![c.f.clone(), c.fj.clone()];
            if let Some(sep) = &c.sep {
                tapes.push(sep.clone());
            }
            if let Some(fjn) = &c.fj_nonlin {
                tapes.push(fjn.clone());
            }
            for prog in tapes {
                assert_bit_identical(prog, std::slice::from_ref(&x), &[theta, &theta2]);
            }
        }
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
