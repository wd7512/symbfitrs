//! Vectorised expression tapes.
//!
//! A [`Program`] is a straight-line list of operations in SSA form (register `i` holds the
//! result of op `i`; operands always refer to earlier registers), built by [`crate::expr`]
//! from a hash-consed expression DAG, so common subexpressions appear once. Registers are
//! either scalars (no data dependence) or vectors of length `m` (one value per observation).
//!
//! Binding a program to data ([`Bound`]) fixes widths and buffer offsets and evaluates every
//! parameter-independent register once (data columns, `cos(k*pi*x)`, constants), so each
//! evaluation only executes the parameter-dependent ops, over one contiguous buffer. Parameter-
//! dependent registers share buffer slots once their last reader has run (see `Layout`), so the
//! buffer holds the static registers plus the live set, not one slot per op.
//!
//! Outputs are lists of registers: a single register (broadcast to `m` if scalar), or `m`
//! scalar registers, one per row.

use crate::special::expwerfc;

#[derive(Clone, Copy, Debug)]
pub enum Op {
    Const(f64),
    Var(u32),
    Param(u32),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Div(u32, u32),
    PowF(u32, u32),
    Max(u32, u32),
    Min(u32, u32),
    ExpWErfc(u32, u32),
    Atan2(u32, u32),
    PowI(u32, i32),
    Neg(u32),
    Sqrt(u32),
    Exp(u32),
    Log(u32),
    Sin(u32),
    Cos(u32),
    Tan(u32),
    Tanh(u32),
    Sinh(u32),
    Cosh(u32),
    Atan(u32),
    Asin(u32),
    Acos(u32),
    Abs(u32),
    Sign(u32),
    Erf(u32),
    Erfc(u32),
    Wrap(u32),
    Step(u32),
}

impl Op {
    fn args(&self) -> (Option<u32>, Option<u32>) {
        use Op::*;
        match *self {
            Const(_) | Var(_) | Param(_) => (None, None),
            Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) | PowF(a, b) | Max(a, b) | Min(a, b)
            | ExpWErfc(a, b) | Atan2(a, b) => (Some(a), Some(b)),
            PowI(a, _) | Neg(a) | Sqrt(a) | Exp(a) | Log(a) | Sin(a) | Cos(a) | Tan(a)
            | Tanh(a) | Sinh(a) | Cosh(a) | Atan(a) | Asin(a) | Acos(a) | Abs(a) | Sign(a)
            | Erf(a) | Erfc(a) | Wrap(a) | Step(a) => (Some(a), None),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Program {
    pub ops: Vec<Op>,
    pub outputs: Vec<Vec<u32>>,
    layout: Layout,
}

/// Where each register lives, fixed once per program (it does not depend on the data).
///
/// Registers are scalars or vectors (any operand a data column ⇒ vector). Static registers
/// (no parameter dependence) each keep their own slot: they are evaluated once at binding and
/// read by every evaluation. A parameter-dependent register is only needed until its last use,
/// so its slot is recycled after that (outputs stay live): a long sum of per-row terms then
/// needs a few vector slots instead of one per partial sum, which keeps binding (allocating
/// and zeroing the buffer) and every evaluation's memory traffic small.
#[derive(Clone, Debug, Default)]
struct Layout {
    is_vec: Vec<bool>,
    /// slot of each register in its pool (scalars, then vectors of length m)
    slot: Vec<u32>,
    n_scalar: usize,
    n_vector: usize,
    /// parameter-dependent ops, in order
    dynamic: Vec<u32>,
    /// parameter-independent ops other than data columns, in order (evaluated at binding)
    fixed: Vec<u32>,
    /// the largest data column and parameter index used (+1), for validation at binding
    n_vars: usize,
    n_params: usize,
}

impl Program {
    pub fn new(ops: Vec<Op>, outputs: Vec<Vec<u32>>) -> Program {
        let layout = Layout::new(&ops, &outputs);
        Program { ops, outputs, layout }
    }
}

impl Layout {
    fn new(ops: &[Op], outputs: &[Vec<u32>]) -> Layout {
        let n = ops.len();
        let mut is_vec = vec![false; n];
        let mut is_dyn = vec![false; n];
        let (mut n_vars, mut n_params) = (0, 0);
        // last op reading each register; outputs are read after the program, so never freed
        let mut last_use = vec![0usize; n];
        for (i, op) in ops.iter().enumerate() {
            match *op {
                Op::Var(j) => {
                    is_vec[i] = true;
                    n_vars = n_vars.max(j as usize + 1);
                }
                Op::Param(j) => {
                    is_dyn[i] = true;
                    n_params = n_params.max(j as usize + 1);
                }
                _ => {
                    let (a, b) = op.args();
                    for r in [a, b].into_iter().flatten() {
                        let r = r as usize;
                        is_vec[i] |= is_vec[r];
                        is_dyn[i] |= is_dyn[r];
                        last_use[r] = i;
                    }
                }
            }
            last_use[i] = last_use[i].max(i);
        }
        for o in outputs.iter().flatten() {
            if let Some(l) = last_use.get_mut(*o as usize) {
                *l = usize::MAX;
            }
        }
        let mut slot = vec![0u32; n];
        let (mut n_scalar, mut n_vector) = (0usize, 0usize);
        let (mut free_s, mut free_v): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
        // registers whose last use is op i, freed once op i has its own slot
        let mut dies: Vec<Vec<u32>> = vec![Vec::new(); n];
        for i in 0..n {
            if is_dyn[i] && last_use[i] != usize::MAX {
                dies[last_use[i]].push(i as u32);
            }
        }
        for i in 0..n {
            let (free, count) = if is_vec[i] { (&mut free_v, &mut n_vector) } else { (&mut free_s, &mut n_scalar) };
            // a static register gets a slot of its own; a dynamic one may take a recycled slot
            let recycled = if is_dyn[i] { free.pop() } else { None };
            slot[i] = recycled.unwrap_or_else(|| {
                *count += 1;
                (*count - 1) as u32
            });
            // the inputs whose last use this is (and the result itself, if never read) are
            // free from the next op on; the output slot above was taken before, so an op never
            // writes over its own operands
            for &r in &dies[i] {
                let r = r as usize;
                if is_vec[r] { free_v.push(slot[r]) } else { free_s.push(slot[r]) }
            }
        }
        let dynamic = (0..n as u32).filter(|&i| is_dyn[i as usize]).collect();
        let fixed = (0..n as u32)
            .filter(|&i| !is_dyn[i as usize] && !matches!(ops[i as usize], Op::Var(_)))
            .collect();
        Layout { is_vec, slot, n_scalar, n_vector, dynamic, fixed, n_vars, n_params }
    }
}

/// A program bound to data: buffer offsets and pre-evaluated static registers.
#[derive(Clone, Debug)]
pub struct Bound {
    prog: std::sync::Arc<Program>,
    /// (offset in `buf`, width) of each register
    reg: Vec<(usize, usize)>,
    buf: Vec<f64>,
    m: usize,
}

#[inline(always)]
fn unary(dst: &mut [f64], a: &[f64], f: impl Fn(f64) -> f64) {
    for (d, &s) in dst.iter_mut().zip(a) {
        *d = f(s);
    }
}

#[inline(always)]
fn binary(dst: &mut [f64], a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) {
    match (a.len() == 1, b.len() == 1) {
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

#[inline(always)]
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

impl Bound {
    /// Bind `prog` to data columns (each of length `m`); `n_params` checks parameter indices.
    pub fn new(prog: &std::sync::Arc<Program>, vars: &[Vec<f64>], m: usize, n_params: usize) -> Result<Bound, String> {
        check(prog, vars.len(), m, n_params)?;
        let lay = &prog.layout;
        let reg: Vec<(usize, usize)> = lay
            .slot
            .iter()
            .zip(&lay.is_vec)
            .map(|(&s, &v)| if v { (lay.n_scalar + s as usize * m, m) } else { (s as usize, 1) })
            .collect();
        let mut bound = Bound { prog: prog.clone(), reg, buf: vec![0.0; lay.n_scalar + lay.n_vector * m], m };
        for (i, op) in prog.ops.iter().enumerate() {
            if let Op::Var(j) = *op {
                let o = bound.reg[i].0;
                bound.buf[o..o + m].copy_from_slice(&vars[j as usize][..m]);
            }
        }
        for &i in &prog.layout.fixed {
            bound.exec(i as usize, &[]);
        }
        Ok(bound)
    }

    pub fn n_dynamic_ops(&self) -> usize {
        self.prog.layout.dynamic.len()
    }

    #[inline]
    fn exec(&mut self, i: usize, theta: &[f64]) {
        use Op::*;
        let prog = &*self.prog;
        let (o, w) = self.reg[i];
        let buf = self.buf.as_mut_ptr();
        debug_assert!(o + w <= self.buf.len());
        // SAFETY: every register's slot lies inside `buf` (offsets come from the layout's pool
        // sizes), and an op's result slot is distinct from its operands' (operand slots are
        // released only after the result's slot is taken), so `dst` overlaps neither operand.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.add(o), w) };
        let at = |r: u32| -> &[f64] {
            let (ro, rw) = self.reg[r as usize];
            debug_assert!(ro + rw <= o || o + w <= ro);
            // SAFETY: as above; operands are only read.
            unsafe { std::slice::from_raw_parts(buf.add(ro), rw) }
        };
        match prog.ops[i] {
            Const(c) => dst[0] = c,
            Var(_) => {}
            Param(j) => dst[0] = theta[j as usize],
            Add(a, b) => binary(dst, at(a), at(b), |x, y| x + y),
            Sub(a, b) => binary(dst, at(a), at(b), |x, y| x - y),
            Mul(a, b) => binary(dst, at(a), at(b), |x, y| x * y),
            Div(a, b) => binary(dst, at(a), at(b), |x, y| x / y),
            PowF(a, b) => binary(dst, at(a), at(b), f64::powf),
            Max(a, b) => binary(dst, at(a), at(b), f64::max),
            Min(a, b) => binary(dst, at(a), at(b), f64::min),
            ExpWErfc(a, b) => binary(dst, at(a), at(b), expwerfc),
            Atan2(a, b) => binary(dst, at(a), at(b), f64::atan2),
            PowI(a, n) => {
                let a = at(a);
                match n {
                    2 => unary(dst, a, |x| x * x),
                    3 => unary(dst, a, |x| x * x * x),
                    -1 => unary(dst, a, |x| 1.0 / x),
                    -2 => unary(dst, a, |x| 1.0 / (x * x)),
                    _ => unary(dst, a, |x| x.powi(n)),
                }
            }
            Neg(a) => unary(dst, at(a), |x| -x),
            Sqrt(a) => unary(dst, at(a), f64::sqrt),
            Exp(a) => unary(dst, at(a), f64::exp),
            Log(a) => unary(dst, at(a), f64::ln),
            Sin(a) => unary(dst, at(a), f64::sin),
            Cos(a) => unary(dst, at(a), f64::cos),
            Tan(a) => unary(dst, at(a), f64::tan),
            Tanh(a) => unary(dst, at(a), f64::tanh),
            Sinh(a) => unary(dst, at(a), f64::sinh),
            Cosh(a) => unary(dst, at(a), f64::cosh),
            Atan(a) => unary(dst, at(a), f64::atan),
            Asin(a) => unary(dst, at(a), f64::asin),
            Acos(a) => unary(dst, at(a), f64::acos),
            Abs(a) => unary(dst, at(a), f64::abs),
            Sign(a) => unary(dst, at(a), sign),
            Erf(a) => unary(dst, at(a), libm::erf),
            Erfc(a) => unary(dst, at(a), libm::erfc),
            Wrap(a) => unary(dst, at(a), |x| x.sin().atan2(x.cos())),
            Step(a) => unary(dst, at(a), |x| if x >= 0.0 { 1.0 } else if x < 0.0 { 0.0 } else { f64::NAN }),
        }
    }

    /// Run the parameter-dependent ops for `theta`.
    pub fn eval(&mut self, theta: &[f64]) {
        for k in 0..self.prog.layout.dynamic.len() {
            let i = self.prog.layout.dynamic[k] as usize;
            self.exec(i, theta);
        }
    }

    /// Copy output `k` (after [`eval`](Self::eval)) into `dst` (length `m`), broadcasting scalars.
    pub fn output_into(&self, k: usize, dst: &mut [f64]) {
        let regs = &self.prog.outputs[k];
        if regs.len() == 1 {
            let r = regs[0] as usize;
            let (o, w) = self.reg[r];
            if w == 1 {
                dst[..self.m].fill(self.buf[o]);
            } else {
                dst[..self.m].copy_from_slice(&self.buf[o..o + self.m]);
            }
        } else {
            for (d, &r) in dst.iter_mut().zip(regs) {
                *d = self.buf[self.reg[r as usize].0];
            }
        }
    }

    pub fn n_outputs(&self) -> usize {
        self.prog.outputs.len()
    }
}

/// The checks binding makes: data columns and parameters in range, and outputs of 1 or `m`
/// scalar registers. Cheap (no allocation), so a problem can validate tapes it binds later.
pub fn check(prog: &Program, n_vars: usize, m: usize, n_params: usize) -> Result<(), String> {
    let lay = &prog.layout;
    if lay.n_vars > n_vars {
        return Err(format!("var {} but only {n_vars} data columns", lay.n_vars - 1));
    }
    if lay.n_params > n_params {
        return Err(format!("param {} out of range (p = {n_params})", lay.n_params - 1));
    }
    for o in &prog.outputs {
        if o.len() != 1 && o.len() != m {
            return Err(format!("output has {} registers, expected 1 or {m}", o.len()));
        }
        if o.len() > 1 && o.iter().any(|&r| lay.is_vec[r as usize]) {
            return Err("row-wise outputs must be scalar registers".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_decay_and_static_hoisting() {
        // f = b1 * exp(-b2 * x)
        use Op::*;
        let p = std::sync::Arc::new(Program::new(
            vec![Param(0), Param(1), Var(0), Mul(1, 2), Neg(3), Exp(4), Mul(0, 5), Const(2.0), Var(0), Mul(7, 8)],
            vec![vec![6], vec![9], vec![0]],
        ));
        let x = vec![0.0, 1.0, 2.0];
        let mut b = Bound::new(&p, std::slice::from_ref(&x), 3, 2).unwrap();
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
    fn dynamic_slots_are_recycled() {
        // f = Σᵢ rᵢ (a i + b²) over one-hot columns rᵢ: a partial sum per term, as MGH writes
        // its residuals; every dynamic vector but the outputs is dead after its next use
        let m = 40;
        let terms: Vec<String> = (0..m).map(|i| format!("r{i}*(a*{i} + b^2)")).collect();
        let vars: Vec<String> = (0..m).map(|i| format!("r{i}")).collect();
        let c = crate::expr::compile(&terms.join(" + "), &vars, None).unwrap();
        let x: Vec<Vec<f64>> = (0..m).map(|i| (0..m).map(|k| if i == k { 1.0 } else { 0.0 }).collect()).collect();
        assert!(c.f.layout.n_vector <= m + 8, "f: {} vector slots", c.f.layout.n_vector);
        for prog in [&c.f, &c.fj] {
            let lay = &prog.layout;
            let vec_regs = lay.is_vec.iter().filter(|&&v| v).count();
            assert!(vec_regs > 2 * m, "{vec_regs} vector registers");
            // the m data columns keep their slots; most other vectors share
            assert!(2 * lay.n_vector <= vec_regs, "{} vector slots", lay.n_vector);
        }
        let (a, b) = (0.5, -1.5);
        let mut bound = Bound::new(&c.fj, &x, m, 2).unwrap();
        bound.eval(&[a, b]);
        let mut out = vec![0.0; m];
        for (k, want) in [
            Box::new(|i: f64| a * i + b * b) as Box<dyn Fn(f64) -> f64>,
            Box::new(|i: f64| i),
            Box::new(|_| 2.0 * b),
        ]
        .iter()
        .enumerate()
        {
            bound.output_into(k, &mut out);
            for (i, v) in out.iter().enumerate() {
                assert!((v - want(i as f64)).abs() < 1e-12, "output {k} row {i}: {v}");
            }
        }
    }
}
