//! The model as a sum of terms over data in order: residuals, J'J and the parameters' order.

use nalgebra::{DMatrix, DVector};

use super::eval::{eval, hull, is_zero, Range, BLOCK};
use super::skyline::Skyline;
use crate::expr::Term;
use crate::problem::Problem;

/// Most parameters that may act on one block of rows.
const BLOCK_P: usize = 256;

/// The terms and the parameters that act on one block, the latter as sorted positions.
/// An array and not a struct of two vectors: dropping such a struct is the same code as dropping a
/// pair of vectors elsewhere, so the compiler merges the two and moves the functions after it.
type Block = [Vec<usize>; 2];

/// One variable's range in each block of rows.
struct Ranges(Vec<Range>);

/// Parameters, their weighted residuals and the blocks on which each term is not zero.
pub(super) struct Point {
    pub(super) theta: Vec<f64>,
    pub(super) r: Vec<f64>,
    pub(super) sse: f64,
    active: Vec<Vec<usize>>,
}

pub(super) struct Model {
    terms: Vec<Term>,
    /// Data sorted by the first variable.
    x: Vec<Vec<f64>>,
    pub(super) y: Vec<f64>,
    w: Option<Vec<f64>>,
    /// The range of each variable in each block.
    ranges: Vec<Ranges>,
    regs: Vec<f64>,
}

impl Model {
    pub(super) fn new(prob: &Problem, terms: Vec<Term>) -> Self {
        let mut order: Vec<usize> = (0..prob.m).collect();
        order.sort_by(|&a, &b| prob.x[0][a].total_cmp(&prob.x[0][b]));
        let sorted = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let x: Vec<Vec<f64>> = prob.x.iter().map(|c| sorted(c)).collect();
        let ranges = (x.iter())
            .map(|c| Ranges(c.chunks(BLOCK).map(|b| hull(b.iter().copied())).collect()))
            .collect();
        Model {
            terms,
            y: sorted(prob.raw_y.as_ref().unwrap_or(&prob.y_eff)),
            w: prob.w.as_ref().map(|w| sorted(w)),
            x,
            ranges,
            regs: Vec::new(),
        }
    }

    fn blocks(&self) -> usize {
        self.y.len().div_ceil(BLOCK)
    }

    fn rows(&self, block: usize) -> (usize, usize) {
        let from = block * BLOCK;
        (from, BLOCK.min(self.y.len() - from))
    }

    fn weight(&self, row: usize) -> f64 {
        self.w.as_ref().map_or(1.0, |w| w[row])
    }

    fn local(&self, t: usize, theta: &[f64]) -> Vec<f64> {
        self.terms[t].params.iter().map(|&j| theta[j]).collect()
    }

    /// Blocks in `lo..hi` on which term `t` or a derivative may not be zero, by bisection.
    fn active(&self, t: usize, theta: &[f64], (lo, hi): (usize, usize), out: &mut Vec<usize>) {
        let x: Vec<Range> = (self.ranges.iter())
            .map(|v| hull(v.0[lo..hi].iter().flat_map(|r| [r.0, r.1])))
            .collect();
        if is_zero(&self.terms[t].derivs, &x, theta) {
            return;
        }
        if hi - lo == 1 {
            out.push(lo);
        } else {
            let mid = lo + (hi - lo) / 2;
            self.active(t, theta, (lo, mid), out);
            self.active(t, theta, (mid, hi), out);
        }
    }

    /// Whether too many parameters act on the first block alone: such a model is dense, and
    /// this costs one look at each term.
    pub(super) fn crowded(&self, theta: &[f64]) -> bool {
        let x: Vec<Range> = self.ranges.iter().map(|v| v.0[0]).collect();
        let mut acts = vec![false; theta.len()];
        for (t, term) in self.terms.iter().enumerate() {
            if !is_zero(&term.derivs, &x, &self.local(t, theta)) {
                term.params.iter().for_each(|&j| acts[j] = true);
            }
        }
        acts.into_iter().filter(|&on| on).count() > BLOCK_P
    }

    /// The blocks on which each term may not be zero at `theta`, from the data's ranges alone:
    /// no row is evaluated, so a model that turns out dense costs little here.
    pub(super) fn support(&self, theta: &[f64]) -> Vec<Vec<usize>> {
        let all = (0, self.blocks());
        let on = |t| {
            let mut on = Vec::new();
            self.active(t, &self.local(t, theta), all, &mut on);
            on
        };
        (0..self.terms.len()).map(on).collect()
    }

    /// The model evaluated at `theta`, each term only where it is not zero.
    pub(super) fn point(&mut self, theta: Vec<f64>) -> Point {
        let active = self.support(&theta);
        self.evaluate(theta, active)
    }

    /// `point`, with the `support` of `theta` already found.
    pub(super) fn evaluate(&mut self, theta: Vec<f64>, active: Vec<Vec<usize>>) -> Point {
        let mut r = vec![0.0; self.y.len()];
        let mut regs = std::mem::take(&mut self.regs);
        for (t, blocks) in active.iter().enumerate() {
            let local = self.local(t, &theta);
            let program = &self.terms[t].value;
            let out = program.outputs[0][0] as usize * BLOCK;
            for &b in blocks {
                let (from, n) = self.rows(b);
                eval(program, &self.x, (from, n), &local, &mut regs);
                for (r, v) in r[from..from + n].iter_mut().zip(&regs[out..]) {
                    *r += v;
                }
            }
        }
        self.regs = regs;
        let mut sse = 0.0;
        for (i, r) in r.iter_mut().enumerate() {
            *r = (*r - self.y[i]) * self.weight(i);
            sse += *r * *r;
        }
        Point {
            theta,
            r,
            sse,
            active,
        }
    }

    fn coupled(&self, active: &[Vec<usize>], position: &[usize]) -> Vec<Block> {
        let mut blocks: Vec<Block> = vec![Block::default(); self.blocks()];
        for (t, on) in active.iter().enumerate() {
            for &b in on {
                let [ts, ps] = &mut blocks[b];
                ts.push(t);
                ps.extend(self.terms[t].params.iter().map(|&j| position[j]));
            }
        }
        for [_, ps] in &mut blocks {
            ps.sort_unstable_by_key(|&i| i);
            ps.dedup();
        }
        blocks
    }

    /// Each parameter's place: in order of the data it acts on, those that act widely last.
    /// None if J'J would not be mostly zero.
    pub(super) fn layout(&self, p: usize, active: &[Vec<usize>]) -> Option<Vec<usize>> {
        let (mut count, mut sum) = (vec![0usize; p], vec![0usize; p]);
        for (term, on) in self.terms.iter().zip(active) {
            for &j in &term.params {
                count[j] += on.len();
                sum[j] += on.iter().sum::<usize>();
            }
        }
        let wide = 8.max(self.blocks() / 4);
        let key = |j: usize| (count[j] > wide, sum[j] as f64 / count[j].max(1) as f64);
        let mut order: Vec<usize> = (0..p).collect();
        order.sort_by(|&a, &b| key(a).partial_cmp(&key(b)).expect("finite keys"));
        let mut position = vec![0; p];
        for (i, &j) in order.iter().enumerate() {
            position[j] = i;
        }
        let blocks = self.coupled(active, &position);
        let size: usize = (envelope(&blocks, p).iter().enumerate())
            .map(|(i, f)| i - f + 1)
            .sum();
        let narrow = blocks.iter().all(|[_, ps]| ps.len() <= BLOCK_P);
        (narrow && size <= p * p / 4).then_some(position)
    }

    /// The weighted Jacobian on one block, one column per position that acts there.
    fn jacobian(&mut self, theta: &[f64], b: usize, block: &Block, at: &[usize]) -> DMatrix<f64> {
        let (from, n) = self.rows(b);
        let [ts, ps] = block;
        let mut regs = std::mem::take(&mut self.regs);
        let mut j = DMatrix::<f64>::zeros(n, ps.len());
        for &t in ts {
            let local = self.local(t, theta);
            let term = &self.terms[t];
            eval(&term.derivs, &self.x, (from, n), &local, &mut regs);
            for (k, &q) in term.params.iter().enumerate() {
                let c = ps.binary_search(&at[q]).expect("a coupled parameter");
                let out = term.derivs.outputs[1 + k][0] as usize * BLOCK;
                for (row, v) in regs[out..out + n].iter().enumerate() {
                    j[(row, c)] += v * self.weight(from + row);
                }
            }
        }
        self.regs = regs;
        j
    }

    /// J'J and J'r, with the parameters at the positions `at`.
    pub(super) fn normal(&mut self, point: &Point, at: &[usize]) -> (Skyline, DVector<f64>) {
        let p = point.theta.len();
        let blocks = self.coupled(&point.active, at);
        let mut a = Skyline::zeros(envelope(&blocks, p));
        let mut g = DVector::zeros(p);
        for (b, block) in blocks.iter().enumerate() {
            let j = self.jacobian(&point.theta, b, block, at);
            let (from, n) = self.rows(b);
            let jtj = j.tr_mul(&j);
            let jtr = j.tr_mul(&DVector::from_column_slice(&point.r[from..from + n]));
            let ps = &block[1];
            for (c, &i) in ps.iter().enumerate() {
                g[i] += jtr[c];
                for (e, &k) in ps[..=c].iter().enumerate() {
                    *a.at(i, k) += jtj[(c, e)];
                }
            }
        }
        (a, g)
    }
}

/// The first column of each row of J'J.
fn envelope(blocks: &[Block], p: usize) -> Vec<usize> {
    let mut first: Vec<usize> = (0..p).collect();
    for [_, ps] in blocks {
        for &i in ps {
            first[i] = first[i].min(ps[0]);
        }
    }
    first
}
