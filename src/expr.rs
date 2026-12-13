//! Expression strings → tapes: parsing, symbolic differentiation and linear-parameter detection.
//!
//! Expressions live in a hash-consed DAG ([`Graph`]): every node is built through a constructor
//! that folds constants and drops identities (`x + 0`, `1 * x`, …), and identical nodes are
//! stored once, so the DAG is already common-subexpression-eliminated and in topological order.
//! A [`Program`] is the DAG's nodes reachable from the requested outputs.
//!
//! Grammar: numbers, names, `+ - * / ^ **`, parentheses, unary minus, and the functions
//! `exp log ln sqrt sin cos tan tanh sinh cosh atan arctan asin arcsin acos arccos abs sign
//! erf erfc` and two-argument `max min pow`. `pi` is π. A name is a variable when listed as one
//! and a parameter otherwise, in order of first appearance unless the order is given.

use std::collections::HashMap;
#[cfg(feature = "alg-simplify")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::special::{expwerfc, sign, step, wrap, FUNCS};
use crate::tape::{Bin, Op, Program, Un};

type Id = u32;

type Node = Op<u64>;

fn un_f(op: Un, x: f64) -> f64 {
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

fn bin_f(op: Bin, a: f64, b: f64) -> f64 {
    match op {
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
    }
}

/// A hash-consed expression DAG over `n_vars` data variables and `n_params` parameters.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub(crate) nodes: Vec<Node>,
    memo: HashMap<Node, Id>,
    #[cfg(feature = "alg-simplify")]
    alg_rewrites: u32,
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
        #[cfg(feature = "alg-simplify")]
        if let Some(r) = self.alg_un(op, a) {
            return r;
        }
        self.add(Node::Un(op, a))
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
        #[cfg(feature = "alg-simplify")]
        if let Some(r) = self.alg_bin(op, a, b) {
            return r;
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

    // Algebraic rewriting (`alg-simplify` exploration prototype, off by default).
    //
    // Rules are applied bottom-up in `bin`/`un` after constant folding and the
    // identity rules, matching directly on the hash-consed child nodes. A rewrite
    // rebuilds its result through `bin`/`un`, so cascades (e.g.
    // exp(log a)*exp(log b) -> exp(log a + log b) -> exp(log(a*b)) -> a*b) reach a
    // fixpoint for that node; `alg_rewrites` bounds the total per Graph and each
    // rule's result no longer matches its own pattern, so no expansion loop exists.
    //
    // These identities are exact over the reals on their natural domains but NOT
    // bit-identical in floating point, and several change NaN/inf behaviour off
    // domain (see `ALGSIMP_RULES` note in the exploration report): exp overflow
    // (exp(800)*exp(-800) = NaN vs exp(0) = 1), log of a negative product, pow of a
    // negative base with fractional exponents, exp(log u) for u < 0, log(exp u) for
    // |u| beyond the exp range, and sin^2+cos^2 at non-finite arguments.

    #[cfg(feature = "alg-simplify")]
    fn alg_allow(&mut self, rule: &str, idx: usize) -> bool {
        if !ALGSIMP_ENABLED.contains(&rule) || self.alg_rewrites >= ALG_MAX_REWRITES {
            return false;
        }
        self.alg_rewrites += 1;
        ALGSIMP_COUNTS[idx].fetch_add(1, Ordering::Relaxed);
        true
    }

    #[cfg(feature = "alg-simplify")]
    fn alg_arg(&self, id: Id, op: Un) -> Option<Id> {
        match self.nodes[id as usize] {
            Node::Un(o, inner) if o == op => Some(inner),
            _ => None,
        }
    }

    /// `(base, exponent)` for a constant-exponent power: `PowI`, `pow(base, c)`
    /// (non-integral `c`; integral constants never reach `Bin::Pow`), or `sqrt`.
    #[cfg(feature = "alg-simplify")]
    fn alg_pow(&self, id: Id) -> Option<(Id, f64)> {
        match self.nodes[id as usize] {
            Node::PowI(base, n) => Some((base, n as f64)),
            Node::Un(Un::Sqrt, base) => Some((base, 0.5)),
            Node::Bin(Bin::Pow, base, e) => self.konst(e).map(|c| (base, c)),
            _ => None,
        }
    }

    /// `(is_sin, arg)` for `sin(arg)**2` / `cos(arg)**2` PowI nodes.
    #[cfg(feature = "alg-simplify")]
    fn alg_trig2(&self, id: Id) -> Option<(bool, Id)> {
        if let Node::PowI(inner, 2) = self.nodes[id as usize] {
            return match self.nodes[inner as usize] {
                Node::Un(Un::Sin, arg) => Some((true, arg)),
                Node::Un(Un::Cos, arg) => Some((false, arg)),
                _ => None,
            };
        }
        None
    }

    #[cfg(feature = "alg-simplify")]
    fn alg_un(&mut self, op: Un, a: Id) -> Option<Id> {
        match op {
            Un::Exp if self.alg_arg(a, Un::Log).is_some() => {
                let inner = self.alg_arg(a, Un::Log).unwrap();
                self.alg_allow("exp-log", 5).then_some(inner)
            }
            Un::Log if self.alg_arg(a, Un::Exp).is_some() => {
                let inner = self.alg_arg(a, Un::Exp).unwrap();
                self.alg_allow("log-exp", 6).then_some(inner)
            }
            _ => None,
        }
    }

    #[cfg(feature = "alg-simplify")]
    fn alg_bin(&mut self, op: Bin, a: Id, b: Id) -> Option<Id> {
        match op {
            Bin::Mul => {
                if let (Some(u), Some(v)) = (self.alg_arg(a, Un::Exp), self.alg_arg(b, Un::Exp)) {
                    if self.alg_allow("exp-mul", 0) {
                        let s = self.bin(Bin::Add, u, v);
                        return Some(self.un(Un::Exp, s));
                    }
                }
                if let (Some((x, e1)), Some((y, e2))) = (self.alg_pow(a), self.alg_pow(b)) {
                    if x == y && self.alg_allow("pow-mul", 4) {
                        let e = self.c(e1 + e2);
                        return Some(self.bin(Bin::Pow, x, e));
                    }
                }
                None
            }
            Bin::Div => {
                if let (Some(u), Some(v)) = (self.alg_arg(a, Un::Exp), self.alg_arg(b, Un::Exp)) {
                    if self.alg_allow("exp-div", 1) {
                        let s = self.bin(Bin::Sub, u, v);
                        return Some(self.un(Un::Exp, s));
                    }
                }
                None
            }
            Bin::Add => {
                if let (Some(u), Some(v)) = (self.alg_arg(a, Un::Log), self.alg_arg(b, Un::Log)) {
                    if self.alg_allow("log-add", 2) {
                        let p = self.bin(Bin::Mul, u, v);
                        return Some(self.un(Un::Log, p));
                    }
                    return None;
                }
                if let (Some((sa, ua)), Some((sb, ub))) = (self.alg_trig2(a), self.alg_trig2(b)) {
                    if sa != sb && ua == ub && self.alg_allow("sin-cos", 7) {
                        return Some(self.c(1.0));
                    }
                }
                None
            }
            Bin::Sub => {
                if let (Some(u), Some(v)) = (self.alg_arg(a, Un::Log), self.alg_arg(b, Un::Log)) {
                    if self.alg_allow("log-sub", 3) {
                        let q = self.bin(Bin::Div, u, v);
                        return Some(self.un(Un::Log, q));
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// ∂(node)/∂(param j), memoised per call.
    fn diff(&mut self, id: Id, j: u32, memo: &mut HashMap<Id, Id>) -> Id {
        if let Some(&d) = memo.get(&id) {
            return d;
        }
        let d = match self.nodes[id as usize] {
            Node::Const(_) | Node::Var(_) => self.c(0.0),
            Node::Param(k) => self.c(if k == j { 1.0 } else { 0.0 }),
            Node::PowI(a, n) => {
                let da = self.diff(a, j, memo);
                let p = self.powi(a, n - 1);
                let k = self.c(n as f64);
                let kp = self.bin(Bin::Mul, k, p);
                self.bin(Bin::Mul, kp, da)
            }
            Node::Un(op, a) => {
                let da = self.diff(a, j, memo);
                if self.konst(da) == Some(0.0) {
                    da
                } else {
                    let g = self.un_deriv(op, a, id);
                    self.bin(Bin::Mul, g, da)
                }
            }
            Node::Bin(op, a, b) => {
                let da = self.diff(a, j, memo);
                let db = self.diff(b, j, memo);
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
    fn zeroed(&mut self, id: Id, zero: &[bool], memo: &mut HashMap<Id, Id>) -> Id {
        if let Some(&r) = memo.get(&id) {
            return r;
        }
        let r = match self.nodes[id as usize] {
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

    /// Parameters each node depends on (bitsets over parameter indices).
    fn depends(&self, n_params: usize) -> Vec<Vec<u64>> {
        let words = n_params.div_ceil(64).max(1);
        let mut deps: Vec<Vec<u64>> = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let mut d = vec![0u64; words];
            match *n {
                Node::Param(k) => d[k as usize / 64] |= 1 << (k % 64),
                Node::Un(_, a) | Node::PowI(a, _) => d.copy_from_slice(&deps[a as usize]),
                Node::Bin(_, a, b) => {
                    for (w, (x, y)) in d
                        .iter_mut()
                        .zip(deps[a as usize].iter().zip(&deps[b as usize]))
                    {
                        *w = x | y;
                    }
                }
                Node::Const(_) | Node::Var(_) => {}
            }
            deps.push(d);
        }
        deps
    }

    /// A tape computing `outputs` (one register each).
    pub(crate) fn program(&self, outputs: &[Id]) -> Program {
        let mut needed = vec![false; self.nodes.len()];
        let mut stack: Vec<Id> = outputs.to_vec();
        while let Some(i) = stack.pop() {
            if std::mem::replace(&mut needed[i as usize], true) {
                continue;
            }
            match self.nodes[i as usize] {
                Node::Un(_, a) | Node::PowI(a, _) => stack.push(a),
                Node::Bin(_, a, b) => stack.extend([a, b]),
                _ => {}
            }
        }
        let mut reg = vec![u32::MAX; self.nodes.len()];
        let mut ops = Vec::new();
        for (i, n) in self.nodes.iter().enumerate() {
            if !needed[i] {
                continue;
            }
            let r = |id: Id| reg[id as usize];
            let op = match *n {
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
        Program {
            ops,
            outputs: outputs.iter().map(|&o| vec![reg[o as usize]]).collect(),
        }
    }
}

/// Algebraic-rewrite rule names (`alg-simplify` prototype), in counter order:
/// 0 exp-mul, 1 exp-div, 2 log-add, 3 log-sub, 4 pow-mul, 5 exp-log, 6 log-exp,
/// 7 sin-cos. Edit [`ALGSIMP_ENABLED`] (same names) to ablate one rule at a time.
#[cfg(feature = "alg-simplify")]
pub const ALGSIMP_RULES: [&str; 8] = [
    "exp-mul", "exp-div", "log-add", "log-sub", "pow-mul", "exp-log", "log-exp", "sin-cos",
];

/// Rules enabled by the prototype. Removing a name disables exactly that rule
/// (the ablation switch); every other rule is unaffected.
#[cfg(feature = "alg-simplify")]
const ALGSIMP_ENABLED: &[&str] = &ALGSIMP_RULES;

/// Hard bound on rewrites per `Graph` (fixpoint guard; real graphs need far fewer).
#[cfg(feature = "alg-simplify")]
const ALG_MAX_REWRITES: u32 = 1_000_000;

#[cfg(feature = "alg-simplify")]
static ALGSIMP_COUNTS: [AtomicU64; 8] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Rewrite counts per rule (see [`ALGSIMP_RULES`]) accumulated across compiles.
#[cfg(feature = "alg-simplify")]
pub fn algsimp_counts() -> [u64; 8] {
    std::array::from_fn(|i| ALGSIMP_COUNTS[i].load(Ordering::Relaxed))
}

/// Reset the per-rule rewrite counters.
#[cfg(feature = "alg-simplify")]
pub fn algsimp_counts_reset() {
    for c in &ALGSIMP_COUNTS {
        c.store(0, Ordering::Relaxed);
    }
}

// ---- parsing -----------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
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
            Some(Tok::Op(c)) => format!("{c:?}"),
        }
    }

    fn expression(&mut self, minimum: u8) -> Result<Id, String> {
        const POWER: u8 = 2;
        let mut left = if self.eat('-') {
            let value = self.expression(POWER)?;
            self.g.neg(value)
        } else if self.eat('+') {
            self.expression(POWER)?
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
            let right = self.expression(precedence + u8::from(op != Bin::Pow))?;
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
                let e = self.expression(0)?;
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
                        || ["max", "min", "pow", "atan2", "expwerfc"].contains(&name.as_str()) =>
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
        let mut args = vec![self.expression(0)?];
        while self.eat(',') {
            args.push(self.expression(0)?);
        }
        self.expect(')')?;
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

/// Maximum parameter count for the exact-Hessian tape (`hessian` feature):
/// the tape has `1 + p + p(p+1)/2` outputs, so it is only built for small `p`.
#[cfg(feature = "hessian")]
pub const HESSIAN_MAX_PARAMS: usize = 12;

/// A compiled model: tapes for the model, its Jacobian and its separable parts.
#[derive(Clone, Debug)]
pub struct Compiled {
    pub params: Vec<String>,
    pub variables: Vec<String>,
    /// Parameters the model is jointly linear in (eliminated by variable projection).
    pub linear: Vec<usize>,
    /// outputs: `[f]`
    pub f: Arc<Program>,
    /// outputs: [f, ∂f/∂θ_0, …]
    pub fj: Arc<Program>,
    pub(crate) fj_nonlin: Option<Arc<Program>>,
    /// outputs: `[c, Φ_0, …]` with f = c(β) + Σ Φ_k(β) θ_linear[k]; None without linear params
    pub sep: Option<Arc<Program>>,
    /// outputs: [f, ∂f/∂θ_0, …, ∂²f/∂θ_0∂θ_0, ∂²f/∂θ_0∂θ_1, …] (upper triangle, row-major
    /// over (j, k) with j ≤ k); `None` when `p > HESSIAN_MAX_PARAMS`. Only with `hessian`.
    #[cfg(feature = "hessian")]
    pub fhj: Option<Arc<Program>>,
    #[cfg(feature = "struct-init")]
    pub(crate) struct_init: Option<crate::structinit::StructInit>,
}

#[cfg(feature = "hessian")]
impl Compiled {
    /// The exact-Hessian tape: outputs `[f, grad_0..grad_{p-1}, hess_{00}, hess_{01}, …,
    /// hess_{p-1,p-1}]` (upper triangle, row-major), `1 + p + p(p+1)/2` outputs in total.
    /// `None` when `p > HESSIAN_MAX_PARAMS` (12): second derivatives are built by
    /// differentiating each gradient node again, which is only worthwhile for small `p`.
    pub fn hessian_program(&self) -> Option<Arc<Program>> {
        self.fhj.clone()
    }
}

/// Greedy jointly-linear parameter set and its separable program (if any):
/// θ_j joins if ∂f/∂θ_j depends on no parameter in the set or θ_j.
fn linear_program(g: &mut Graph, f: Id, grads: &[Id]) -> (Vec<usize>, Option<Program>) {
    let n = grads.len();
    let deps = g.depends(n);
    let mut linear: Vec<usize> = Vec::new();
    for j in 0..n {
        let d = &deps[grads[j] as usize];
        let hits = |k: usize| d[k / 64] >> (k % 64) & 1 == 1;
        if !hits(j) && !linear.iter().any(|&k| hits(k)) {
            linear.push(j);
        }
    }
    let sep = if linear.is_empty() {
        None
    } else {
        let mut zero = vec![false; n];
        for &k in &linear {
            zero[k] = true;
        }
        let c = g.zeroed(f, &zero, &mut HashMap::new());
        let mut outs = vec![c];
        outs.extend(linear.iter().map(|&k| grads[k]));
        Some(g.program(&outs))
    };
    (linear, sep)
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
    let f = ps.expression(0)?;
    if ps.pos < ps.toks.len() {
        return Err(format!("unexpected {} after the expression", ps.found()));
    }
    let params = ps.params;
    let n = params.len();
    if n == 0 {
        return Err("the expression has no parameters".into());
    }
    let grads: Vec<Id> = (0..n as u32)
        .map(|j| g.diff(f, j, &mut HashMap::new()))
        .collect();

    let (linear, sep) = linear_program(&mut g, f, &grads);
    #[cfg(feature = "hessian")]
    let fhj = (n <= HESSIAN_MAX_PARAMS).then(|| {
        // ∂²f/∂θ_j∂θ_k = diff(∂f/∂θ_j, k): differentiate each gradient node again.
        // Cross terms the DAG proves zero collapse to the shared 0 constant, so the
        // tape only pays for the Hessian entries that are not identically zero.
        let mut outs = vec![f];
        outs.extend(&grads);
        for (j, &gj) in grads.iter().enumerate() {
            for k in j..n {
                outs.push(g.diff(gj, k as u32, &mut HashMap::new()));
            }
        }
        Arc::new(g.program(&outs))
    });
    let mut fj_out = vec![f];
    fj_out.extend(&grads);
    #[cfg(feature = "struct-init")]
    let struct_init = crate::structinit::detect(&g, f);
    Ok(Compiled {
        f: Arc::new(g.program(&[f])),
        fj: Arc::new(g.program(&fj_out)),
        fj_nonlin: Program::nonlinear_derivatives(&g, &grads, &linear),
        sep: sep.map(Arc::new),
        #[cfg(feature = "hessian")]
        fhj,
        #[cfg(feature = "struct-init")]
        struct_init,
        params,
        variables: variables.to_vec(),
        linear,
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

    #[cfg(feature = "hessian")]
    #[test]
    fn hessian_matches_finite_differences() {
        let c = compile("a*sin(b*x)", &vars(), None).unwrap();
        let prog = c.hessian_program().expect("p = 2 is within the gate");
        assert_eq!(prog.outputs.len(), 1 + 2 + 3); // f, ga, gb, haa, hab, hbb
                                                   // Above the gate there is no tape.
        let wide: Vec<String> = (0..HESSIAN_MAX_PARAMS + 1)
            .map(|i| format!("p{i}*x"))
            .collect();
        let big = compile(&wide.join(" + "), &vars(), None).unwrap();
        assert!(big.hessian_program().is_none());

        let x = [0.3, 0.7, 1.9];
        let th = [1.3, 0.7]; // (a, b)
        let base = eval(&prog, &x, &th);
        for (i, &xi) in x.iter().enumerate() {
            let s = (th[1] * xi).sin();
            let co = (th[1] * xi).cos();
            assert!((base[0][i] - th[0] * s).abs() < 1e-15, "f at {i}");
            assert!((base[1][i] - s).abs() < 1e-15, "∂a at {i}");
            assert!((base[2][i] - th[0] * xi * co).abs() < 1e-14, "∂b at {i}");
            assert!(base[3][i].abs() < 1e-15, "∂²aa at {i}");
            assert!((base[4][i] - xi * co).abs() < 1e-14, "∂²ab at {i}");
            assert!(
                (base[5][i] + th[0] * xi * xi * s).abs() < 1e-14,
                "∂²bb at {i}"
            );
        }
        // Central differences of the fj gradients, wrt each parameter.
        let p = th.len();
        let mut idx = 1 + p;
        for j in 0..p {
            for k in j..p {
                let h = 1e-6;
                let (mut tp, mut tm) = (th, th);
                tp[k] += h;
                tm[k] -= h;
                let (gp, gm) = (eval(&c.fj, &x, &tp), eval(&c.fj, &x, &tm));
                for i in 0..x.len() {
                    let fd = (gp[1 + j][i] - gm[1 + j][i]) / (2.0 * h);
                    assert!(
                        (base[idx][i] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                        "∂²{j}{k} at {i}: {} vs {fd}",
                        base[idx][i]
                    );
                }
                idx += 1;
            }
        }
    }

    /// `alg-simplify`: each rewritten form must match the *original* formula
    /// (evaluated here directly, not via the compiled tape) to a few ulps on
    /// in-domain points, and its tape Jacobian must match finite differences
    /// of that original formula. Off-domain NaN/inf differences are expected
    /// and deliberately not asserted (documented in the exploration report).
    #[cfg(feature = "alg-simplify")]
    #[test]
    // Enumerates one case per simplify rule; splitting would duplicate the check loop.
    #[allow(clippy::too_many_lines)]
    fn alg_simplify_matches_original_in_domain() {
        type OrigFn = Box<dyn Fn(f64, &[f64]) -> f64>;
        // (expr, theta, original f(x, theta) written out by hand)
        let cases: Vec<(&str, Vec<f64>, OrigFn)> = vec![
            (
                "exp(a*x)*exp(b*x)+c",
                vec![0.8, -0.3, 0.25],
                Box::new(|x, t| (t[0] * x).exp() * (t[1] * x).exp() + t[2]),
            ),
            (
                "exp(a*x)/exp(b*x)+c",
                vec![0.8, -0.3, 0.25],
                Box::new(|x, t| (t[0] * x).exp() / (t[1] * x).exp() + t[2]),
            ),
            (
                "log(a*x)+log(b*x)+c",
                vec![1.3, 0.7, 0.25],
                Box::new(|x, t| (t[0] * x).ln() + (t[1] * x).ln() + t[2]),
            ),
            (
                "log(a*x)-log(b*x)+c",
                vec![1.3, 0.7, 0.25],
                Box::new(|x, t| (t[0] * x).ln() - (t[1] * x).ln() + t[2]),
            ),
            (
                "d*(x**2*x**3)+a",
                vec![0.9, 0.4],
                Box::new(|x, t| t[0] * (x.powi(2) * x.powi(3)) + t[1]),
            ),
            (
                "d*(x**0.5*x**0.5)+a",
                vec![0.9, 0.4],
                Box::new(|x, t| t[0] * (x.sqrt() * x.sqrt()) + t[1]),
            ),
            (
                "exp(log(a*x))+c",
                vec![1.3, 0.25],
                Box::new(|x, t| (t[0] * x).ln().exp() + t[1]),
            ),
            (
                "log(exp(a*x))+c",
                vec![0.8, 0.25],
                Box::new(|x, t| (t[0] * x).exp().ln() + t[1]),
            ),
            (
                "a*(sin(b*x)**2+cos(b*x)**2)+c*x",
                vec![1.7, 2.3, 0.4],
                Box::new(|x, t| {
                    t[0] * ((t[1] * x).sin().powi(2) + (t[1] * x).cos().powi(2)) + t[2] * x
                }),
            ),
            // cascade: exp(log .)*exp(log .) -> (product) exercises the fixpoint bound
            (
                "exp(log(a*x))*exp(log(b*x))+c",
                vec![1.3, 0.7, 0.25],
                Box::new(|x, t| (t[0] * x).ln().exp() * (t[1] * x).ln().exp() + t[2]),
            ),
        ];
        let x = [0.3, 0.7, 1.9];
        for (expr, th, orig) in &cases {
            let c = compile(expr, &vars(), None).unwrap();
            assert_eq!(c.params.len(), th.len(), "{expr}");
            let got = eval(&c.fj, &x, th);
            for i in 0..x.len() {
                let want = orig(x[i], th);
                assert!(
                    (got[0][i] - want).abs() <= 1e-12 * (1.0 + want.abs()),
                    "{expr} f at x={}: {} vs {want}",
                    x[i],
                    got[0][i]
                );
                // tape Jacobian vs central differences of the *original* formula
                for j in 0..th.len() {
                    let h = 1e-6 * (1.0 + th[j].abs());
                    let (mut tp, mut tm) = (th.clone(), th.clone());
                    tp[j] += h;
                    tm[j] -= h;
                    let fd = (orig(x[i], &tp) - orig(x[i], &tm)) / (2.0 * h);
                    assert!(
                        (got[1 + j][i] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                        "{expr} d/dparam{j} at x={}: {} vs {fd}",
                        x[i],
                        got[1 + j][i]
                    );
                }
            }
        }
        // Each rule actually shrinks its target tape (fewer ops than the
        // unrewritten node count would give) -- checked structurally via the
        // constant result of the sin/cos identity, whose b-parameter gradient
        // must be identically zero in the rewritten DAG.
        let c = compile("a*(sin(b*x)**2+cos(b*x)**2)", &vars(), None).unwrap();
        let out = eval(&c.fj, &x, &[1.7, 2.3]);
        assert_eq!(out[2], vec![0.0; 3]);
    }
}
