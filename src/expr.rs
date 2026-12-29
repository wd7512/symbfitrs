//! Expression strings → tapes: parsing, symbolic differentiation and linear-parameter detection.
//!
//! Expressions live in a hash-consed DAG ([`Graph`]): every node is built through a constructor
//! that folds constants and drops identities (`x + 0`, `1 * x`, …), and identical nodes are
//! stored once, so the DAG is already common-subexpression-eliminated and in topological order.
//! A [`Program`] is the DAG's nodes reachable from the requested outputs.
//!
//! Comparisons `< <= > >=` bind below arithmetic and yield 0 or 1. `where(c,a,b)` selects
//! a for nonzero c, b for zero and propagates NaN. Both arms run; only the chosen derivative
//! contributes. `clip(x,lo,hi)` expands to `min(max(x,lo),hi)`.
//! Grammar: numbers, names, `+ - * / ^ **`, parentheses, unary minus, and the functions
//! `exp log ln sqrt sin cos tan tanh sinh cosh atan arctan asin arcsin acos arccos abs sign
//! erf erfc` and two-argument `max min pow mod`; `mod(x, period)` needs a positive finite
//! constant period and returns the Euclidean remainder in `[0, period)`. `pi` is π. A name is a
//! variable when listed as one and a parameter otherwise, in order of first appearance unless
//! the order is given.

use crate::hash::Memo;
use std::sync::Arc;

use crate::special::{expwerfc, modulo, sign, step, wrap, FUNCS};
use crate::tape::{Bin, Op, Program, Un};

type Id = u32;

type Node = Op<u64>;

impl<C> Op<C> {
    // Visit only actual operands; materialising three optional registers penalises every bind.
    #[inline]
    pub(crate) fn visit_args(&self, mut visit: impl FnMut(u32)) {
        match *self {
            Self::Const(_) | Self::Var(_) | Self::Param(_) => {}
            Self::Un(_, a) | Self::PowI(a, _) => visit(a),
            Self::Bin(_, a, b) => {
                visit(a);
                visit(b);
            }
            Self::Select(a, b, c) => {
                visit(a);
                visit(b);
                visit(c);
            }
        }
    }
}

#[inline(always)] // As it is with one caller: the sparse solve must not change `Graph::un`.
pub(crate) fn un_f(op: Un, x: f64) -> f64 {
    match op {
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

pub(crate) fn compare(x: f64, y: f64, result: bool) -> f64 {
    if x.is_nan() || y.is_nan() {
        f64::NAN
    } else {
        f64::from(result)
    }
}

pub(crate) fn bin_f(op: Bin, a: f64, b: f64) -> f64 {
    match op {
        Bin::Lt => compare(a, b, a < b),
        Bin::Le => compare(a, b, a <= b),
        Bin::Add => a + b,
        Bin::Sub => a - b,
        Bin::Mul => a * b,
        Bin::MulZ => a * if a == 0.0 { 0.0 } else { b },
        Bin::Div => a / b,
        Bin::Pow => a.powf(b),
        Bin::Max => a.max(b),
        Bin::Min => a.min(b),
        Bin::Atan2 => a.atan2(b),
        Bin::ExpWErfc => expwerfc(a, b),
        Bin::Mod => modulo(a, b),
    }
}

/// A hash-consed expression DAG over `n_vars` data variables and `n_params` parameters.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    nodes: Vec<Node>,
    memo: Memo<Node, Id>,
}

impl Graph {
    fn add(&mut self, n: Node) -> Id {
        if let Some(&id) = self.memo.get(&n) {
            return id;
        }
        let id = self.nodes.len() as Id;
        self.nodes.push(n);
        self.memo.insert(n, id);
        id
    }

    fn konst(&self, id: Id) -> Option<f64> {
        match self.nodes[id as usize] {
            Node::Const(b) => Some(f64::from_bits(b)),
            _ => None,
        }
    }

    fn c(&mut self, v: f64) -> Id {
        self.add(Node::Const((v + 0.0).to_bits())) // + 0.0 merges -0.0 into 0.0
    }

    fn un(&mut self, op: Un, a: Id) -> Id {
        if let Some(x) = self.konst(a) {
            return self.c(un_f(op, x));
        }
        if op == Un::Neg {
            if let Node::Un(Un::Neg, inner) = self.nodes[a as usize] {
                return inner;
            }
        }
        self.add(Node::Un(op, a))
    }

    fn select(&mut self, c: Id, a: Id, b: Id) -> Id {
        if let Some(x) = self.konst(c) {
            return match x {
                0.0 => b,
                v if v.is_nan() => c,
                _ => a,
            };
        }
        if matches!(self.nodes[c as usize], Node::Bin(Bin::Lt | Bin::Le, _, _))
            && self.konst(a) == Some(1.0)
            && self.konst(b) == Some(0.0)
        {
            return c;
        }
        self.add(Node::Select(c, a, b))
    }

    fn neg(&mut self, a: Id) -> Id {
        self.un(Un::Neg, a)
    }

    fn bin(&mut self, op: Bin, a: Id, b: Id) -> Id {
        let (ka, kb) = (self.konst(a), self.konst(b));
        if let (Some(x), Some(y)) = (ka, kb) {
            return self.c(bin_f(op, x, y));
        }
        match op {
            Bin::Add if ka == Some(0.0) => return b,
            Bin::Add | Bin::Sub if kb == Some(0.0) => return a,
            Bin::Sub if ka == Some(0.0) => return self.neg(b),
            Bin::Sub if a == b => return self.c(0.0),
            Bin::Mul | Bin::MulZ if ka == Some(0.0) || kb == Some(0.0) => return self.c(0.0),
            Bin::Mul if ka == Some(1.0) => return b,
            Bin::Mul if kb == Some(1.0) => return a,
            Bin::Mul if ka == Some(-1.0) => return self.neg(b),
            Bin::Mul if kb == Some(-1.0) => return self.neg(a),
            Bin::Div if ka == Some(0.0) => return self.c(0.0),
            Bin::Div if kb == Some(1.0) => return a,
            Bin::Div if kb == Some(-1.0) => return self.neg(a),
            Bin::Pow => match kb {
                Some(e) if e == e.trunc() && e.abs() <= POWI_MAX => return self.powi(a, e as i32),
                Some(0.5) => return self.un(Un::Sqrt, a),
                _ => {}
            },
            _ => {}
        }
        // canonical operand order for commutative ops, so a*b and b*a share a node
        let (a, b) = if matches!(op, Bin::Add | Bin::Mul | Bin::Max | Bin::Min) && b < a {
            (b, a)
        } else {
            (a, b)
        };
        self.add(Node::Bin(op, a, b))
    }

    fn powi(&mut self, a: Id, n: i32) -> Id {
        match n {
            0 => self.c(1.0),
            1 => a,
            _ => match self.konst(a) {
                Some(x) => self.c(x.powi(n)),
                None => self.add(Node::PowI(a, n)),
            },
        }
    }

    /// ∂(node)/∂(param j), memoised per call. `deps` is [`depends`](Self::depends) of the
    /// formula: what does not reach θ_j is not walked, or a large model takes p passes over it.
    fn diff(&mut self, id: Id, j: u32, deps: &[Vec<u64>], memo: &mut Memo<Id, Id>) -> Id {
        if !reached(deps, id, j as usize) {
            return self.c(0.0);
        }
        if let Some(&d) = memo.get(&id) {
            return d;
        }
        let d = match self.nodes[id as usize] {
            Node::Const(_) | Node::Var(_) => self.c(0.0),
            Node::Param(k) => self.c(if k == j { 1.0 } else { 0.0 }),
            Node::PowI(a, n) => {
                let da = self.diff(a, j, deps, memo);
                let p = self.powi(a, n - 1);
                let k = self.c(n as f64);
                let kp = self.bin(Bin::Mul, k, p);
                self.bin(Bin::Mul, kp, da)
            }
            Node::Un(op, a) => {
                let da = self.diff(a, j, deps, memo);
                if self.konst(da) == Some(0.0) {
                    da
                } else {
                    let g = self.un_deriv(op, a, id);
                    // The slope of sqrt is infinite at 0: where the inside doesn't move, it adds 0.
                    let zero_wins = op == Un::Sqrt && self.konst(da).is_none();
                    self.bin(if zero_wins { Bin::MulZ } else { Bin::Mul }, da, g)
                }
            }
            Node::Select(c, a, b) => {
                let da = self.diff(a, j, deps, memo);
                let db = self.diff(b, j, deps, memo);
                // Keep unrelated derivatives structurally zero for linear detection.
                if da == db {
                    da
                } else {
                    self.select(c, da, db)
                }
            }
            Node::Bin(op, a, b) => {
                let da = self.diff(a, j, deps, memo);
                let db = self.diff(b, j, deps, memo);
                self.bin_deriv(op, [a, b], [da, db], id)
            }
        };
        memo.insert(id, d);
        d
    }

    /// d op(a) / da, given the node `f` = op(a).
    fn un_deriv(&mut self, op: Un, a: Id, f: Id) -> Id {
        let one = self.c(1.0);
        match op {
            Un::Neg => self.c(-1.0),
            Un::Sqrt => {
                let two = self.c(2.0);
                let t = self.bin(Bin::Mul, two, f);
                self.bin(Bin::Div, one, t)
            }
            Un::Exp => f,
            Un::Log => self.bin(Bin::Div, one, a),
            Un::Sin => self.un(Un::Cos, a),
            Un::Cos => {
                let s = self.un(Un::Sin, a);
                self.neg(s)
            }
            Un::Tan => {
                let c = self.un(Un::Cos, a);
                let c2 = self.powi(c, 2);
                self.bin(Bin::Div, one, c2)
            }
            Un::Tanh => {
                let f2 = self.powi(f, 2);
                self.bin(Bin::Sub, one, f2)
            }
            Un::Sinh => self.un(Un::Cosh, a),
            Un::Cosh => self.un(Un::Sinh, a),
            Un::Atan => {
                let a2 = self.powi(a, 2);
                let d = self.bin(Bin::Add, one, a2);
                self.bin(Bin::Div, one, d)
            }
            Un::Asin | Un::Acos => {
                let a2 = self.powi(a, 2);
                let d = self.bin(Bin::Sub, one, a2);
                let s = self.un(Un::Sqrt, d);
                let r = self.bin(Bin::Div, one, s);
                if op == Un::Asin {
                    r
                } else {
                    self.neg(r)
                }
            }
            Un::Abs => self.un(Un::Sign, a),
            Un::Sign | Un::Step => self.c(0.0),
            Un::Wrap => one,
            Un::Erf | Un::Erfc => {
                let k = self
                    .c(if op == Un::Erf { 1.0 } else { -1.0 } * 2.0 / std::f64::consts::PI.sqrt());
                let a2 = self.powi(a, 2);
                let na2 = self.neg(a2);
                let e = self.un(Un::Exp, na2);
                self.bin(Bin::Mul, k, e)
            }
        }
    }

    fn bin_deriv(&mut self, op: Bin, [a, b]: [Id; 2], [da, db]: [Id; 2], f: Id) -> Id {
        match op {
            Bin::Lt | Bin::Le => self.c(0.0),
            Bin::Add => self.bin(Bin::Add, da, db),
            Bin::Sub => self.bin(Bin::Sub, da, db),
            Bin::Mul | Bin::MulZ => {
                let x = self.bin(Bin::Mul, da, b);
                let y = self.bin(Bin::Mul, a, db);
                self.bin(Bin::Add, x, y)
            }
            Bin::Div => {
                // (da - f db) / b, and f db = 0 where f = 0: at b = ±inf, db can be NaN
                let fdb = self.bin(Bin::MulZ, f, db);
                let n = self.bin(Bin::Sub, da, fdb);
                self.bin(Bin::Div, n, b)
            }
            Bin::Pow => {
                // f (db ln a + b da / a), and 0 where f = 0: at a = 0 the factor in brackets
                // is infinite or NaN while the derivative's limit is 0 (b > 0).
                let x = if self.konst(db) == Some(0.0) {
                    self.c(0.0)
                } else {
                    let l = self.un(Un::Log, a);
                    self.bin(Bin::Mul, db, l)
                };
                let y = if self.konst(da) == Some(0.0) {
                    self.c(0.0)
                } else {
                    let t = self.bin(Bin::Mul, b, da);
                    self.bin(Bin::Div, t, a)
                };
                let s = self.bin(Bin::Add, x, y);
                self.bin(Bin::MulZ, f, s)
            }
            Bin::Atan2 | Bin::ExpWErfc => self.special_deriv(op, [a, b], [da, db], f),
            // The period is a positive constant, so only the numerator varies; away from the
            // discontinuities at multiples of the period the derivative is 1 (as for `wrap`).
            Bin::Mod => da,
            Bin::Max | Bin::Min => {
                // step(a - b) picks a for max; step(b - a) for min
                let d = if op == Bin::Max {
                    self.bin(Bin::Sub, a, b)
                } else {
                    self.bin(Bin::Sub, b, a)
                };
                let s = self.un(Un::Step, d);
                let one = self.c(1.0);
                let t = self.bin(Bin::Sub, one, s);
                let x = self.bin(Bin::Mul, s, da);
                let y = self.bin(Bin::Mul, t, db);
                self.bin(Bin::Add, x, y)
            }
        }
    }

    fn special_deriv(&mut self, op: Bin, [a, b]: [Id; 2], [da, db]: [Id; 2], f: Id) -> Id {
        let b2 = self.powi(b, 2);
        if op == Bin::Atan2 {
            let bda = self.bin(Bin::Mul, b, da);
            let adb = self.bin(Bin::Mul, a, db);
            let num = self.bin(Bin::Sub, bda, adb);
            let a2 = self.powi(a, 2);
            let den = self.bin(Bin::Add, a2, b2);
            self.bin(Bin::Div, num, den)
        } else {
            let exponent = self.bin(Bin::Sub, a, b2);
            let exp = self.un(Un::Exp, exponent);
            let k = self.c(-2.0 / std::f64::consts::PI.sqrt());
            let slope = self.bin(Bin::Mul, k, exp);
            let from_b = self.bin(Bin::Mul, slope, db);
            let from_a = self.bin(Bin::Mul, f, da);
            self.bin(Bin::Add, from_a, from_b)
        }
    }

    /// Rebuild `id` with parameters in `zero` replaced by 0.
    fn zeroed(&mut self, id: Id, zero: &[bool], memo: &mut Memo<Id, Id>) -> Id {
        if let Some(&r) = memo.get(&id) {
            return r;
        }
        let r = match self.nodes[id as usize] {
            Node::Select(c, a, b) => {
                let a = self.zeroed(a, zero, memo);
                let b = self.zeroed(b, zero, memo);
                self.select(c, a, b)
            }
            Node::Param(k) if zero[k as usize] => self.c(0.0),
            Node::Const(_) | Node::Var(_) | Node::Param(_) => id,
            Node::Un(op, a) => {
                let a = self.zeroed(a, zero, memo);
                self.un(op, a)
            }
            Node::Bin(op, a, b) => {
                let a = self.zeroed(a, zero, memo);
                let b = self.zeroed(b, zero, memo);
                self.bin(op, a, b)
            }
            Node::PowI(a, n) => {
                let a = self.zeroed(a, zero, memo);
                self.powi(a, n)
            }
        };
        memo.insert(id, r);
        r
    }

    fn linear_params(&self, f: Id, grads: &[Id]) -> Vec<usize> {
        let n = grads.len();
        // greedy jointly-linear set: θ_j joins if ∂f/∂θ_j depends on no parameter in the set or θ_j
        let deps = self.depends(n);
        // A switch parameter can have zero derivative without being linear, and one inside a
        // mod argument a constant derivative: mod's jumps make it nonlinear.
        let mut switches = vec![0u64; n.div_ceil(64)];
        for (i, node) in self.nodes[..=f as usize].iter().enumerate() {
            let cond = match *node {
                Node::Select(c, _, _) => c as usize,
                Node::Bin(Bin::Lt | Bin::Le, _, _) => i,
                Node::Bin(Bin::Mod, a, _) => a as usize,
                _ => continue,
            };
            for (word, bits) in switches.iter_mut().zip(&deps[cond]) {
                *word |= bits;
            }
        }
        let mut linear: Vec<usize> = Vec::new();
        for j in 0..n {
            let hits = |k: usize| reached(&deps, grads[j], k);
            let switch = switches[j / 64] & (1 << (j % 64)) != 0;
            if !switch && !hits(j) && !linear.iter().any(|&k| hits(k)) {
                linear.push(j);
            }
        }
        linear
    }

    /// The positions in `nonlinear` of the parameters that the linear ones absorb: each basis
    /// function is a factor free of the data times one free of the parameter, as `c` in
    /// `a*exp(-b*(x-c))`. After projection nothing of their column is left but rounding.
    fn absorbed(
        &self,
        offset: Id,
        bases: &[Id],
        nonlinear: &[usize],
        n_params: usize,
    ) -> Vec<usize> {
        let data = self.reaches(|node| matches!(node, Node::Var(_)));
        // One table for all parameters: a walk of the graph for each is slow on a large model.
        let deps = self.depends(n_params);
        let absorbed = |i: &usize| {
            let q = nonlinear[*i];
            let used = |id: Id| reached(&deps, id, q);
            !used(offset)
                && bases.iter().any(|&b| used(b))
                && bases.iter().all(|&b| self.splits(b, &used, &data, false))
        };
        (0..nonlinear.len()).filter(absorbed).collect()
    }

    /// Whether each node is, or is computed from, a `leaf`.
    fn reaches(&self, leaf: impl Fn(&Node) -> bool) -> Vec<bool> {
        let mut out: Vec<bool> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let mut on = leaf(node);
            node.visit_args(|a| on |= out[a as usize]);
            out.push(on);
        }
        out
    }

    /// Whether `id` is a part free of the data times (under an exponential, `sum`: plus) a part
    /// free of the parameter that `used` marks.
    fn splits(&self, id: Id, used: &dyn Fn(Id) -> bool, data: &[bool], sum: bool) -> bool {
        let go = |id, sum| self.splits(id, used, data, sum);
        let free = |id: Id| !used(id) && !data[id as usize];
        if !used(id) || !data[id as usize] {
            return true;
        }
        match self.nodes[id as usize] {
            Node::Un(Un::Neg, a) => go(a, sum),
            Node::Bin(Bin::Add | Bin::Sub, a, b) => sum && go(a, true) && go(b, true),
            Node::Bin(Bin::Mul | Bin::MulZ, a, b) if sum => {
                free(a) && go(b, true) || free(b) && go(a, true)
            }
            Node::Bin(Bin::Div, a, b) if sum => free(b) && go(a, true),
            _ if sum => false,
            Node::Bin(Bin::Mul | Bin::MulZ | Bin::Div, a, b) => go(a, false) && go(b, false),
            Node::Bin(Bin::Pow, a, b) => free(b) && go(a, false) || free(a) && go(b, true),
            Node::Un(Un::Sqrt, a) | Node::PowI(a, _) => go(a, false),
            Node::Un(Un::Exp, a) => go(a, true),
            _ => false,
        }
    }

    /// Parameters each node depends on (bitsets over parameter indices).
    fn depends(&self, n_params: usize) -> Vec<Vec<u64>> {
        let words = n_params.div_ceil(64).max(1);
        let mut deps: Vec<Vec<u64>> = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let mut d = vec![0u64; words];
            if let Node::Param(k) = *n {
                d[k as usize / 64] |= 1 << (k % 64);
            }
            n.visit_args(|a| {
                for (w, x) in d.iter_mut().zip(&deps[a as usize]) {
                    *w |= x;
                }
            });
            deps.push(d);
        }
        deps
    }

    /// A tape computing `outputs` (one register each).
    pub(crate) fn program(&self, outputs: &[Id]) -> Program {
        self.split_program(outputs, 0).0
    }

    /// The program of `outputs` with every op that the first `head` of them need placed first,
    /// and the number of those ops.
    fn split_program(&self, outputs: &[Id], head: usize) -> (Program, usize) {
        // 1: the head needs the node; 2: only a later output does.
        let mut pass = vec![0u8; self.nodes.len()];
        for (rank, roots) in [(1, &outputs[..head]), (2, outputs)] {
            let mut stack: Vec<Id> = roots.to_vec();
            while let Some(i) = stack.pop() {
                if pass[i as usize] == 0 {
                    pass[i as usize] = rank;
                    self.nodes[i as usize].visit_args(|a| stack.push(a));
                }
            }
        }
        let mut reg = vec![u32::MAX; self.nodes.len()];
        let mut ops = Vec::new();
        let (pass, nodes) = (&pass, &self.nodes);
        let in_order = |rank| {
            nodes
                .iter()
                .enumerate()
                .filter(move |&(i, _)| pass[i] == rank)
        };
        for (i, n) in in_order(1).chain(in_order(2)) {
            let r = |id: Id| reg[id as usize];
            let op = match *n {
                Node::Select(c, a, b) => Op::Select(r(c), r(a), r(b)),
                Node::Const(b) => Op::Const(f64::from_bits(b)),
                Node::Var(j) => Op::Var(j),
                Node::Param(j) => Op::Param(j),
                Node::PowI(a, k) => Op::PowI(r(a), k),
                Node::Un(u, a) => Op::Un(u, r(a)),
                Node::Bin(o, a, b) => Op::Bin(o, r(a), r(b)),
            };
            reg[i] = ops.len() as u32;
            ops.push(op);
        }
        let split = pass.iter().filter(|&&rank| rank == 1).count();
        let outputs = outputs.iter().map(|&o| vec![reg[o as usize]]).collect();
        (Program { ops, outputs }, split)
    }
}

/// Whether node `id` is computed from parameter `j`, in the table of [`Graph::depends`].
fn reached(deps: &[Vec<u64>], id: Id, j: usize) -> bool {
    deps[id as usize][j / 64] >> (j % 64) & 1 == 1
}

// ---- parsing -----------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Compare(char, bool),
    Op(char), // + - * / ^ ( ) ,
}

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch.is_ascii_digit()
            || (ch == '.' && c.get(i + 1).is_some_and(|d| d.is_ascii_digit()))
        {
            let start = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                i += 1;
            }
            if i < c.len() && (c[i] == 'e' || c[i] == 'E') {
                let mut k = i + 1;
                if k < c.len() && (c[k] == '+' || c[k] == '-') {
                    k += 1;
                }
                if k < c.len() && c[k].is_ascii_digit() {
                    i = k;
                    while i < c.len() && c[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let t: String = c[start..i].iter().collect();
            out.push(Tok::Num(
                t.parse().map_err(|_| format!("bad number {t:?}"))?,
            ));
        } else if ch.is_alphabetic() || ch == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Name(c[start..i].iter().collect()));
        } else if ch == '*' && c.get(i + 1) == Some(&'*') {
            out.push(Tok::Op('^'));
            i += 2;
        } else if matches!(ch, '<' | '>') {
            let inclusive = c.get(i + 1) == Some(&'=');
            out.push(Tok::Compare(ch, inclusive));
            i += 1 + usize::from(inclusive);
        } else if "+-*/^(),".contains(ch) {
            out.push(Tok::Op(ch));
            i += 1;
        } else {
            return Err(format!("unexpected character {ch:?} at position {i}"));
        }
    }
    Ok(out)
}

struct Parser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    g: &'a mut Graph,
    vars: &'a [String],
    params: Vec<String>,
    fixed_params: bool,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn eat(&mut self, ch: char) -> bool {
        if self.peek() == Some(&Tok::Op(ch)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, ch: char) -> Result<(), String> {
        if self.eat(ch) {
            Ok(())
        } else {
            Err(format!("expected {ch:?}, found {}", self.found()))
        }
    }

    fn found(&self) -> String {
        match self.peek() {
            None => "end of expression".into(),
            Some(Tok::Num(v)) => format!("{v}"),
            Some(Tok::Name(n)) => format!("{n:?}"),
            Some(Tok::Compare(..)) => "comparison".into(),
            Some(Tok::Op(c)) => format!("{c:?}"),
        }
    }

    fn expression(&mut self) -> Result<Id, String> {
        let a = self.arithmetic(0)?;
        let Some(&Tok::Compare(ch, inclusive)) = self.peek() else {
            return Ok(a);
        };
        self.pos += 1;
        let b = self.arithmetic(0)?;
        if matches!(self.peek(), Some(Tok::Compare(..))) {
            return Err("chained comparisons are not supported".into());
        }
        let (x, y) = if ch == '<' { (a, b) } else { (b, a) };
        Ok(self.g.bin(if inclusive { Bin::Le } else { Bin::Lt }, x, y))
    }

    fn arithmetic(&mut self, minimum: u8) -> Result<Id, String> {
        const POWER: u8 = 2;
        let mut left = if self.eat('-') {
            let value = self.arithmetic(POWER)?;
            self.g.neg(value)
        } else if self.eat('+') {
            self.arithmetic(POWER)?
        } else {
            self.atom()?
        };
        loop {
            let (op, precedence) = match self.peek() {
                Some(Tok::Op('+')) => (Bin::Add, 0),
                Some(Tok::Op('-')) => (Bin::Sub, 0),
                Some(Tok::Op('*')) => (Bin::Mul, 1),
                Some(Tok::Op('/')) => (Bin::Div, 1),
                Some(Tok::Op('^')) => (Bin::Pow, POWER),
                _ => return Ok(left),
            };
            if precedence < minimum {
                return Ok(left);
            }
            self.pos += 1;
            // Powers associate to the right. The other operators associate to the left.
            let right = self.arithmetic(precedence + u8::from(op != Bin::Pow))?;
            left = self.g.bin(op, left, right);
        }
    }

    fn atom(&mut self) -> Result<Id, String> {
        match self.peek().cloned() {
            Some(Tok::Num(v)) => {
                self.pos += 1;
                Ok(self.g.c(v))
            }
            Some(Tok::Op('(')) => {
                self.pos += 1;
                let e = self.expression()?;
                self.expect(')')?;
                Ok(e)
            }
            Some(Tok::Name(name)) => {
                self.pos += 1;
                if self.peek() == Some(&Tok::Op('(')) {
                    return self.call(&name);
                }
                if let Some(j) = self.vars.iter().position(|v| *v == name) {
                    return Ok(self.g.add(Node::Var(j as u32)));
                }
                if name == "pi" && !self.params.iter().any(|p| p == &name) {
                    return Ok(self.g.c(std::f64::consts::PI));
                }
                // A declared parameter wins over a function of the same name, as `pi` does.
                let j = match self.params.iter().position(|p| *p == name) {
                    Some(j) => j,
                    None if FUNCS.iter().any(|(f, _)| *f == name)
                        || ["max", "min", "pow", "atan2", "expwerfc", "where", "clip"]
                            .contains(&name.as_str()) =>
                    {
                        return Err(format!("{name} is a function: write {name}(...)"));
                    }
                    None if self.fixed_params => return Err(format!("unknown name {name:?}")),
                    None => {
                        self.params.push(name);
                        self.params.len() - 1
                    }
                };
                Ok(self.g.add(Node::Param(j as u32)))
            }
            _ => Err(format!("expected a value, found {}", self.found())),
        }
    }

    fn call(&mut self, name: &str) -> Result<Id, String> {
        self.expect('(')?;
        let mut args = vec![self.expression()?];
        while self.eat(',') {
            args.push(self.expression()?);
        }
        self.expect(')')?;
        if matches!(name, "where" | "clip") {
            let [a, b, c] = args[..] else {
                return Err(format!("{name} takes 3 arguments, got {}", args.len()));
            };
            if name == "where" {
                return Ok(self.g.select(a, b, c));
            }
            let lower = self.g.bin(Bin::Max, a, b);
            return Ok(self.g.bin(Bin::Min, lower, c));
        }
        if name == "mod" {
            let [a, b] = args[..] else {
                return Err(format!("mod takes 2 arguments, got {}", args.len()));
            };
            let Some(period) = self.g.konst(b) else {
                return Err("mod period must be a positive constant".into());
            };
            if !(period > 0.0 && period.is_finite()) {
                return Err(format!(
                    "mod period must be a positive finite constant, got {period}"
                ));
            }
            return Ok(self.g.bin(Bin::Mod, a, b));
        }
        let bin = match name {
            "max" => Some(Bin::Max),
            "min" => Some(Bin::Min),
            "pow" => Some(Bin::Pow),
            "atan2" => Some(Bin::Atan2),
            "expwerfc" => Some(Bin::ExpWErfc),
            _ => None,
        };
        if let Some(op) = bin {
            return match args[..] {
                [a, b] => Ok(self.g.bin(op, a, b)),
                _ => Err(format!("{name} takes 2 arguments, got {}", args.len())),
            };
        }
        let op = FUNCS
            .iter()
            .find(|(f, _)| *f == name)
            .map(|&(_, u)| u)
            .ok_or_else(|| format!("unknown function {name:?}"))?;
        match args[..] {
            [a] => Ok(self.g.un(op, a)),
            _ => Err(format!("{name} takes 1 argument, got {}", args.len())),
        }
    }
}

/// The separable tape `[c, Φ_0, …]` for `f`, or `None` without linear parameters.
fn separable_program(
    g: &mut Graph,
    f: Id,
    grads: &[Id],
    linear: &[usize],
    n: usize,
) -> Option<(Program, Vec<Id>)> {
    if linear.is_empty() {
        return None;
    }
    let mut zero = vec![false; n];
    for &k in linear {
        zero[k] = true;
    }
    let c = g.zeroed(f, &zero, &mut Memo::default());
    let mut outs = vec![c];
    outs.extend(linear.iter().map(|&k| grads[k]));
    Some((g.program(&outs), outs))
}

/// A compiled model: tapes for the model, its Jacobian and its separable parts.
#[derive(Clone, Debug)]
pub struct Compiled {
    pub params: Vec<String>,
    pub variables: Vec<String>,
    /// Parameters the model is jointly linear in (eliminated by variable projection).
    pub linear: Vec<usize>,
    /// outputs: [f]
    pub f: Arc<Program>,
    /// outputs: [f, ∂f/∂θ_0, …]
    pub fj: Arc<Program>,
    /// The solver's tape and where to split it: the values first (`sep`'s outputs, or f without
    /// linear params), then ∂f/∂θ_j for each nonlinear θ_j from the same intermediate results.
    pub(crate) split: (Arc<Program>, usize),
    /// outputs: [c, Φ_0, …] with f = c(β) + Σ Φ_k(β) θ_linear[k]; None without linear params
    pub sep: Option<Arc<Program>>,
    /// Compile-time mixture verdict for the spectral start; `None` for other models.
    pub(crate) spectral: Option<crate::spectral::Detected>,
    /// Recognised single-variable shape for structural starts; None otherwise.
    pub(crate) shape: Option<crate::shape_start::Shape>,
    /// Which checks fits of this model need after solving: see `finish::checks`.
    pub(crate) checks: (bool, bool, bool),
    /// Positions among the nonlinear parameters of those that the linear ones absorb.
    pub(crate) absorbed: Vec<usize>,
}

/// Parse `expr` and build its tapes. `params` fixes the parameter order (and set); by default
/// every name that is not a variable is a parameter, in order of first appearance.
pub fn compile(
    expr: &str,
    variables: &[String],
    params: Option<&[String]>,
) -> Result<Compiled, String> {
    let mut g = Graph::default();
    let toks = lex(expr)?;
    if let Some(p) = params {
        if let Some(v) = p.iter().find(|p| variables.contains(p)) {
            return Err(format!("{v:?} is both a variable and a parameter"));
        }
    }
    let mut ps = Parser {
        toks,
        pos: 0,
        g: &mut g,
        vars: variables,
        params: params.map(<[String]>::to_vec).unwrap_or_default(),
        fixed_params: params.is_some(),
    };
    let f = ps.expression()?;
    if ps.pos < ps.toks.len() {
        return Err(format!("unexpected {} after the expression", ps.found()));
    }
    let params = ps.params;
    let n = params.len();
    if n == 0 {
        return Err("the expression has no parameters".into());
    }

    let deps = g.depends(n);
    let grads: Vec<Id> = (0..n as u32)
        .map(|j| g.diff(f, j, &deps, &mut Memo::default()))
        .collect();

    let linear = g.linear_params(f, &grads);
    let sep = separable_program(&mut g, f, &grads, &linear, n);
    let mut outs = sep
        .as_ref()
        .map_or_else(|| vec![f], |(_, values)| values.clone());
    let head = outs.len();
    let nonlinear: Vec<usize> = (0..n).filter(|j| !linear.contains(j)).collect();
    let absorbed = sep.as_ref().map_or_else(Vec::new, |(_, values)| {
        g.absorbed(values[0], &values[1..], &nonlinear, n)
    });
    outs.extend((0..n).filter(|j| !linear.contains(j)).map(|j| grads[j]));
    let (split, split_at) = g.split_program(&outs, head);
    let split = (Arc::new(split), split_at);
    let fj_out = [&[f], &grads[..]].concat();
    let model = Arc::new(g.program(&[f]));
    let spectral = crate::spectral::detect(&model, n);
    let shape = crate::shape_start::detect(&model, variables.len(), n);
    Ok(Compiled {
        checks: crate::finish::checks(&model, &linear),
        f: model,
        shape,
        fj: Arc::new(g.program(&fj_out)),
        split,
        sep: sep.map(|(program, _)| Arc::new(program)),
        spectral,
        params,
        variables: variables.to_vec(),
        linear,
        absorbed,
    })
}

/// One additive term of a model: value first, then its derivative by each of `params`.
pub(crate) struct Term {
    pub(crate) params: Vec<usize>,
    pub(crate) value: Program,
    pub(crate) derivs: Program,
}

/// The terms of a model that is a sum of terms with few parameters each, else None. Jumps and
/// kinks may depend on the data only: the finishing steps for them build the full Jacobian.
pub(crate) fn terms(model: &Program, most: usize) -> Option<Vec<Term>> {
    let mut moves: Vec<bool> = Vec::with_capacity(model.ops.len());
    for op in &model.ops {
        let mut on = matches!(op, Op::Param(_));
        op.visit_args(|a| on |= moves[a as usize]);
        let smooth = match op {
            Op::Un(u, _) => !matches!(u, Un::Step | Un::Sign | Un::Wrap | Un::Sqrt | Un::Abs),
            Op::Bin(b, ..) => !matches!(b, Bin::Max | Bin::Min | Bin::Lt | Bin::Le | Bin::Mod),
            _ => true,
        };
        if on && !smooth {
            return None;
        }
        moves.push(on);
    }
    // Each entry is an op, doubled, plus one where it is subtracted.
    let mut stack = vec![2 * model.outputs[0][0]];
    let mut roots = Vec::new();
    while let Some(entry) = stack.pop() {
        let (id, neg) = (entry / 2, entry % 2);
        match model.ops[id as usize] {
            Op::Bin(Bin::Add, a, b) => stack.extend([2 * a + neg, 2 * b + neg]),
            Op::Bin(Bin::Sub, a, b) => stack.extend([2 * a + neg, 2 * b + 1 - neg]),
            Op::Un(Un::Neg, a) => stack.push(2 * a + 1 - neg),
            _ => roots.push(entry),
        }
    }
    // From the formula alone, so that a model which stays dense pays no more than this.
    let vanishing = can_vanish(model);
    if 2 * roots.iter().filter(|&&r| vanishing[r as usize / 2]).count() <= roots.len() {
        return None;
    }
    roots
        .into_iter()
        .map(|r| term(model, r / 2, r % 2 == 1, most))
        .collect()
}

/// By op: whether it can be exactly zero over a range of data, as an underflowing exponential
/// or a cut-off is. A sum of terms that cannot has a full JᵀJ.
fn can_vanish(model: &Program) -> Vec<bool> {
    let mut can: Vec<bool> = Vec::with_capacity(model.ops.len());
    for &op in &model.ops {
        let of = |a: u32| can[a as usize];
        can.push(match op {
            Op::Const(c) => c == 0.0,
            Op::Un(Un::Exp | Un::Erfc | Un::Step, _) => true,
            Op::Bin(Bin::Max | Bin::Min | Bin::Lt | Bin::Le, ..) => true,
            Op::Un(Un::Log | Un::Cos | Un::Cosh | Un::Acos | Un::Wrap, _) => false,
            Op::Un(_, a) | Op::PowI(a, _) | Op::Bin(Bin::Div, a, _) => of(a),
            Op::Bin(Bin::Mul | Bin::MulZ, a, b) => of(a) || of(b),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => of(a) && of(b),
            _ => false,
        });
    }
    can
}

fn term(model: &Program, root: u32, neg: bool, most: usize) -> Option<Term> {
    // Ops come after their arguments, so one pass back from the root finds all it uses.
    let mut used = vec![false; root as usize + 1];
    used[root as usize] = true;
    for i in (0..=root as usize).rev() {
        if used[i] {
            model.ops[i].visit_args(|a| used[a as usize] = true);
        }
    }
    let mut g = Graph::default();
    let mut new = Memo::default();
    let mut params = Vec::new();
    for i in (0..=root).filter(|&i| used[i as usize]) {
        let r = |a: u32| new[&a];
        let node = match model.ops[i as usize] {
            Op::Const(c) => Node::Const(c.to_bits()),
            Op::Var(j) => Node::Var(j),
            Op::Param(j) => {
                params.push(j as usize);
                if params.len() > most {
                    return None;
                }
                Node::Param(params.len() as u32 - 1)
            }
            Op::Un(u, a) => Node::Un(u, r(a)),
            Op::Bin(o, a, b) => Node::Bin(o, r(a), r(b)),
            Op::PowI(a, k) => Node::PowI(r(a), k),
            Op::Select(a, b, c) => Node::Select(r(a), r(b), r(c)),
        };
        let id = g.add(node);
        new.insert(i, id);
    }
    let mut out = new[&root];
    if neg {
        out = g.neg(out);
    }
    let mut outputs = vec![out];
    let deps = g.depends(params.len());
    for j in 0..params.len() as u32 {
        let d = g.diff(out, j, &deps, &mut Memo::default());
        outputs.push(d);
    }
    Some(Term {
        value: g.program(&outputs[..1]),
        derivs: g.program(&outputs),
        params,
    })
}

// Imported here, after all production code, so that adding it moves no production line:
// panic locations, and so the build hash, stay unchanged.
use crate::constants::POWI_MAX;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::Bound;

    fn eval(p: &Arc<Program>, x: &[f64], theta: &[f64]) -> Vec<Vec<f64>> {
        let mut b = Bound::new(p.clone(), &[x.to_vec()], x.len(), theta.len()).unwrap();
        b.eval(theta);
        (0..b.n_outputs())
            .map(|k| {
                let mut o = vec![0.0; x.len()];
                b.output_into(k, &mut o);
                o
            })
            .collect()
    }

    fn vars() -> Vec<String> {
        vec!["x".into()]
    }

    #[test]
    fn parses_and_detects_linear_params() {
        let c = compile("a*exp(-b*x) + c", &vars(), None).unwrap();
        assert_eq!(c.params, ["a", "b", "c"]);
        assert_eq!(c.linear, [0, 2]);
        let x = [0.0, 1.0, 2.0];
        let th = [2.0, 0.5, 0.25];
        let out = eval(&c.fj, &x, &th);
        for (i, &xi) in x.iter().enumerate() {
            let e = (-0.5 * xi).exp();
            assert!((out[0][i] - (2.0 * e + 0.25)).abs() < 1e-15);
            assert!((out[1][i] - e).abs() < 1e-15);
            assert!((out[2][i] - (-2.0 * xi * e)).abs() < 1e-15);
            assert!((out[3][i] - 1.0).abs() < 1e-15);
        }
        let sep = eval(c.sep.as_ref().unwrap(), &x, &th);
        assert_eq!(sep[0], vec![0.0; 3]); // c(β) = 0
    }

    #[test]
    fn mod_is_euclidean_with_a_positive_constant_period() {
        let c = compile("a + mod(x - c, 360)", &vars(), None).unwrap();
        assert_eq!(c.params, ["a", "c"]);
        assert_eq!(c.linear, [0]); // c shifts the jumps, so it is not linear
        let th = [5.0, 0.0];
        let f = eval(&c.f, &[-370.0, -10.0, 0.0, 350.0, 369.5], &th);
        for (got, want) in f[0].iter().zip([355.0, 355.0, 5.0, 355.0, 14.5]) {
            assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
        }
        // Away from the period boundaries the argument has derivative 1 and the period none.
        let fj = eval(&c.fj, &[-10.0, 10.0, 369.5], &th);
        for (&d, &dp) in fj[1].iter().zip(&fj[2]) {
            assert_eq!((d, dp), (1.0, -1.0));
        }
        // Exact multiples and rounding just below one wrap to 0, never to the period.
        for x in [-360.0, -1e-17, 0.0, 360.0, 720.0] {
            let v = eval(&c.f, &[x], &[0.0, 0.0])[0][0];
            assert!(v == 0.0 || v.abs() < 1e-12, "x={x} gave {v}");
        }
        // Constant folding and the runtime tape agree, even where x / period is inexact.
        let folded = compile("a + mod(1e20, 3) + mod(-1e20, 3)", &vars(), None).unwrap();
        let runtime = compile("a + mod(x, 3) + mod(-x, 3)", &vars(), None).unwrap();
        assert_eq!(eval(&folded.f, &[0.0], &[0.5])[0][0], 3.5);
        assert_eq!(eval(&runtime.f, &[1e20], &[0.5])[0][0], 3.5);
        for bad in [
            "mod(x, 0)",
            "mod(x, -1)",
            "mod(x, p)",
            "mod(x, x)",
            "mod(x)",
        ] {
            assert!(compile(bad, &vars(), None).is_err(), "{bad}");
        }
    }

    #[test]
    fn precedence_and_functions() {
        let c = compile("-a^2 + b**2*x/2 - max(x, a) + pow(x, 0.5)", &vars(), None).unwrap();
        let (x, th) = ([4.0], [3.0, 2.0]);
        let v = eval(&c.f, &x, &th)[0][0];
        assert!((v - (-9.0 + 4.0 * 4.0 / 2.0 - 4.0 + 2.0)).abs() < 1e-12);
        assert!(compile("a*", &vars(), None).is_err());
        assert!(compile("foo(x)*a", &vars(), None).is_err());
        assert!(compile("2*x", &vars(), None).is_err());
    }

    #[test]
    fn gradients_match_finite_differences() {
        let exprs = [
            "a*sin(b*x + c)/(1 + d*x^2)",
            "a*tanh(b*x) + log(1 + c*x) + sqrt(d + x)",
            "erf(a*x) * erfc(b - x) + atan(c*x) * abs(d - x) + x^c",
            "exp(-((x - a)/b)^2) * cosh(c) + acos(d/(1 + d^2))",
        ];
        let x = [0.3, 0.7, 1.9];
        let th = [1.3, 0.7, 0.4, 0.9];
        for e in exprs {
            let c = compile(e, &vars(), None).unwrap();
            let base = eval(&c.fj, &x, &th);
            for j in 0..th.len() {
                let h = 1e-6;
                let (mut tp, mut tm) = (th, th);
                tp[j] += h;
                tm[j] -= h;
                let (fp, fm) = (eval(&c.f, &x, &tp), eval(&c.f, &x, &tm));
                for i in 0..x.len() {
                    let fd = (fp[0][i] - fm[0][i]) / (2.0 * h);
                    assert!(
                        (base[1 + j][i] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                        "{e} ∂{j} at {i}"
                    );
                }
            }
        }
    }
}
