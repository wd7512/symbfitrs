//! Large models that are a link function of linear predictors, f = h(Xβ₁, …, Xβₖ; x).
//!
//! The model is recognised once at compile time. A fit then runs L-BFGS on unit-norm design
//! columns, using h's symbolic partials and Xᵀ(r ∘ ∂h/∂z), so it never forms a Jacobian. If it
//! has not converged within its evaluation limit, the ordinary route takes over from its best point.

use std::collections::HashMap;
use std::sync::Arc;

use nalgebra::{DMatrix, DVector, DVectorView};

use super::Status;
use crate::constants::{FTOL, LINKS_MAX_SPREAD, LINKS_MIN_P, LOSS_FLOOR, XTOL};
use crate::expr::{Graph, Id, Node};
use crate::problem::Problem;
use crate::tape::{Bin, Bound, Op, Program, Un};
use crate::tracker::Tracker;

const MAX_PREDICTORS: usize = 4;
/// Rows per block: 512 rows of a few hundred columns fit in a typical L2 cache.
const BLOCK: usize = 512;

/// The compile-time decomposition of a model.
#[derive(Debug)]
pub(crate) struct Links {
    /// outputs: one design column per entry of `params`.
    design: Arc<Program>,
    /// outputs: [h, ∂h/∂z_0, …], with z_k read as the data column after the variables.
    link: Arc<Program>,
    /// Parameter index of each design column, predictor by predictor.
    params: Vec<usize>,
    /// Number of columns of each predictor.
    widths: Vec<usize>,
}

/// Recognise `f` as a link of at most `MAX_PREDICTORS` linear predictors with disjoint parameters.
pub(crate) fn detect(g: &mut Graph, f: Id, n: usize, variables: usize) -> Option<Links> {
    if n < LINKS_MIN_P {
        return None;
    }
    let deps = g.depends(n);
    let predictors = predictors(g, f, &deps)?;
    let (mut params, mut widths) = (Vec::with_capacity(n), Vec::new());
    for &z in &predictors {
        let before = params.len();
        params.extend((0..n).filter(|j| deps[z as usize][j / 64] >> (j % 64) & 1 == 1));
        widths.push(params.len() - before);
    }
    let mut once = params.clone();
    once.sort_unstable();
    once.dedup();
    if params.len() != n || once.len() != n {
        return None;
    }
    let mut columns = vec![None; n];
    let one = g.c(1.0);
    for &z in &predictors {
        coefficients(g, z, one, &deps, &mut columns);
    }
    let zero = g.c(0.0);
    let outputs: Vec<Id> = params.iter().map(|&j| columns[j].unwrap_or(zero)).collect();
    Some(Links {
        design: Arc::new(g.program(&outputs)),
        link: Arc::new(link_program(g, f, n, variables, &predictors)),
        params,
        widths,
    })
}

/// The largest linear subexpressions of a nonlinear `f`, or `None` if there are too many.
fn predictors(g: &Graph, f: Id, deps: &[Vec<u64>]) -> Option<Vec<Id>> {
    let has = |i: Id| deps[i as usize].iter().any(|&w| w != 0);
    // Homogeneous linear in the parameters, node by node (operands precede their users).
    let mut linear: Vec<bool> = Vec::with_capacity(deps.len());
    for (i, node) in g.nodes.iter().enumerate() {
        let lin = |a: Id| linear[a as usize];
        let is = has(i as Id)
            && match *node {
                Node::Param(_) => true,
                Node::Un(Un::Neg, a) => lin(a),
                Node::Bin(Bin::Add | Bin::Sub, a, b) => lin(a) && lin(b),
                Node::Bin(Bin::Mul, a, b) => lin(a) && !has(b) || lin(b) && !has(a),
                Node::Bin(Bin::Div, a, b) => lin(a) && !has(b),
                _ => false,
            };
        linear.push(is);
    }
    if linear[f as usize] {
        return None;
    }
    let (mut predictors, mut stack) = (Vec::new(), vec![f]);
    let mut seen = vec![false; linear.len()];
    while let Some(i) = stack.pop() {
        if std::mem::replace(&mut seen[i as usize], true) || !has(i) {
            continue;
        }
        if linear[i as usize] {
            predictors.push(i);
        } else {
            g.nodes[i as usize].visit_args(|a| stack.push(a));
        }
        if predictors.len() > MAX_PREDICTORS {
            return None;
        }
    }
    Some(predictors)
}

/// outputs: [h, ∂h/∂z_0, …], where h is `f` with each predictor replaced by the input z_k.
fn link_program(g: &mut Graph, f: Id, n: usize, variables: usize, predictors: &[Id]) -> Program {
    // Replace each predictor by a placeholder parameter, differentiate, then read it as data.
    let mut memo = HashMap::new();
    for (k, &z) in predictors.iter().enumerate() {
        memo.insert(z, g.add(Node::Param(k as u32)));
    }
    let h = g.zeroed(f, &vec![false; n], &mut memo);
    let mut outputs = vec![h];
    for k in 0..predictors.len() as u32 {
        outputs.push(g.diff(h, k, &mut HashMap::new()));
    }
    let mut link = g.program(&outputs);
    for op in &mut link.ops {
        if let Op::Param(k) = *op {
            *op = Op::Var(variables as u32 + k);
        }
    }
    link
}

/// Add `factor` × (coefficient of each parameter in the linear node `i`) into `columns`.
fn coefficients(g: &mut Graph, i: Id, factor: Id, deps: &[Vec<u64>], columns: &mut [Option<Id>]) {
    let data = |a: Id| deps[a as usize].iter().all(|&w| w == 0);
    match g.nodes[i as usize] {
        Node::Param(j) => {
            let j = j as usize;
            columns[j] = Some(columns[j].map_or(factor, |c| g.bin(Bin::Add, c, factor)));
        }
        Node::Un(_, a) => {
            let f = g.neg(factor);
            coefficients(g, a, f, deps, columns);
        }
        Node::Bin(op @ (Bin::Add | Bin::Sub), a, b) => {
            coefficients(g, a, factor, deps, columns);
            let f = if op == Bin::Sub {
                g.neg(factor)
            } else {
                factor
            };
            coefficients(g, b, f, deps, columns);
        }
        Node::Bin(Bin::Mul, a, b) if data(a) => {
            let f = g.bin(Bin::Mul, factor, a);
            coefficients(g, b, f, deps, columns);
        }
        Node::Bin(op, a, b) => {
            let f = g.bin(op, factor, b);
            coefficients(g, a, f, deps, columns);
        }
        _ => unreachable!("only linear nodes are walked"),
    }
}

/// Fit `prob` by L-BFGS if it has a decomposition; `None` leaves it to the ordinary route,
/// which then continues from the best point recorded here.
pub(crate) fn fit(prob: &mut Problem, theta0: &[f64], tr: &mut Tracker) -> Option<Status> {
    let links = prob.links.clone()?;
    let limited = tr.max_nfev.is_some() || tr.max_iterations.is_some();
    if limited || prob.m < 2 * prob.p || prob.weighted() || tr.check().is_err() {
        return None;
    }
    let (a, norm) = design(&links, prob)?;
    let start: Vec<f64> = links
        .params
        .iter()
        .zip(&norm)
        .map(|(&j, n)| theta0[j] * n)
        .collect();
    let mut theta = theta0.to_vec();
    let mut link = Link::new(&links, &a, prob);
    let evaluate = |beta: &[f64], theta: &mut [f64]| {
        for ((&j, b), n) in links.params.iter().zip(beta).zip(&norm) {
            theta[j] = b / n;
        }
        link.evaluate(beta)
    };
    // One evaluation per parameter costs about as much as a few Jacobian steps.
    minimize(&start, &mut theta, tr, prob.p, evaluate)
}

/// The design with unit-norm columns, and the norms; `None` if it is not worth using.
fn design(links: &Links, prob: &Problem) -> Option<(DMatrix<f64>, Vec<f64>)> {
    let tape = Bound::new(links.design.clone(), prob.variables(), prob.m, 0).ok()?;
    let mut a = DMatrix::zeros(prob.m, prob.p);
    let mut norm = vec![1.0; prob.p];
    for (c, mut column) in a.column_iter_mut().enumerate() {
        tape.output_into(c, column.as_mut_slice());
        let n = column.norm();
        if !n.is_finite() {
            return None;
        }
        if n > 0.0 {
            norm[c] = n;
            column /= n;
        }
    }
    // Nearly collinear columns need far more gradient steps than a Jacobian costs.
    let mut first = 0;
    for &width in &links.widths {
        if spread(&a, first, width) > LINKS_MAX_SPREAD {
            return None;
        }
        first += width;
    }
    Some((a, norm))
}

/// The link bound to one fit's data.
struct Link<'a> {
    links: &'a Links,
    a: &'a DMatrix<f64>,
    variables: &'a [Vec<f64>],
    y: &'a [f64],
    /// The current block of the variables, then of each predictor.
    inputs: Vec<Vec<f64>>,
}

impl<'a> Link<'a> {
    fn new(links: &'a Links, a: &'a DMatrix<f64>, prob: &'a Problem) -> Self {
        let variables = prob.variables();
        let inputs = vec![Vec::new(); variables.len() + links.widths.len()];
        Link {
            links,
            a,
            variables,
            y: prob.targets(),
            inputs,
        }
    }

    /// Σ r² and Xᵀ(r ∘ ∂h/∂z), one row block at a time so the design is streamed once.
    fn evaluate(&mut self, beta: &[f64]) -> Option<(f64, DVector<f64>)> {
        let (mut sse, mut grad) = (0.0, DVector::zeros(beta.len()));
        for (row, y) in (0..).step_by(BLOCK).zip(self.y.chunks(BLOCK)) {
            let len = y.len();
            for (input, full) in self.inputs.iter_mut().zip(self.variables) {
                input.clear();
                input.extend_from_slice(&full[row..row + len]);
            }
            let mut first = 0;
            for (k, &width) in self.links.widths.iter().enumerate() {
                let b = DVectorView::from_slice(&beta[first..first + width], width);
                let z = self.a.view((row, first), (len, width)) * b;
                self.inputs[self.variables.len() + k] = z.data.into();
                first += width;
            }
            let tape = Bound::new(self.links.link.clone(), &self.inputs, len, 0).ok()?;
            let (mut r, mut d) = (DVector::zeros(len), DVector::zeros(len));
            tape.output_into(0, r.as_mut_slice());
            r -= DVectorView::from_slice(y, len);
            sse += r.norm_squared();
            let mut first = 0;
            for (k, &width) in self.links.widths.iter().enumerate() {
                tape.output_into(k + 1, d.as_mut_slice());
                d.component_mul_assign(&r);
                let block = self.a.view((row, first), (len, width));
                grad.rows_mut(first, width).gemv_tr(1.0, &block, &d, 1.0);
                first += width;
            }
        }
        Some((sse, grad))
    }
}

/// Largest eigenvalue of AᵀA over one unit-column block, by power iteration. It is 1 for
/// orthogonal columns and near the column count when they are all alike.
fn spread(a: &DMatrix<f64>, first: usize, width: usize) -> f64 {
    let block = a.columns(first, width);
    let mut v = DVector::from_fn(width, |i, _| 1.0 + ((i + 1) as f64).sin()).normalize();
    let mut eigenvalue = 0.0;
    for _ in 0..8 {
        let next = block.tr_mul(&(block * &v));
        eigenvalue = next.norm();
        if eigenvalue == 0.0 {
            break;
        }
        v = next / eigenvalue;
    }
    eigenvalue
}

/// L-BFGS with ten pairs and backtracking; `None` when it gives up.
fn minimize(
    start: &[f64],
    theta: &mut [f64],
    tr: &mut Tracker,
    cap: usize,
    mut f: impl FnMut(&[f64], &mut [f64]) -> Option<(f64, DVector<f64>)>,
) -> Option<Status> {
    let mut x = DVector::from_column_slice(start);
    let (mut direction, mut g) = (DVector::<f64>::zeros(x.len()), DVector::zeros(x.len()));
    let (mut prev, mut step) = (f64::INFINITY, 0.0_f64);
    // (coefficient step, gradient change, reciprocal curvature, scratch scalar)
    let mut memory: Vec<(DVector<f64>, DVector<f64>, f64, f64)> = Vec::new();
    for _ in 0..cap {
        let trial = &x + step * &direction;
        let Ok(result) = tr.timed(|| f(trial.as_slice(), theta)) else {
            return Some(Status::Deadline);
        };
        let (sse, grad) = result?;
        tr.record(theta, sse);
        if !sse.is_finite() || sse >= prev {
            step *= 0.5;
            if prev == f64::INFINITY || step < 1e-14 {
                return None;
            }
            continue;
        }
        tr.steps += usize::from(prev.is_finite());
        if tr.best_loss <= LOSS_FLOOR {
            return Some(tr.converged("exact"));
        }
        // Store only positive-curvature secant pairs for the two-loop recursion.
        let mut scale = sse / grad.norm_squared();
        if prev.is_finite() {
            let s = &trial - &x;
            let delta = &grad - &g;
            let sy = s.dot(&delta);
            if sy > 0.0 && sy.is_finite() {
                scale = sy / delta.norm_squared();
                memory.drain(..memory.len().saturating_sub(9));
                memory.push((s, delta, 1.0 / sy, 0.0));
            }
        }
        (x, prev, g, step) = (trial, sse, grad, 1.0);
        direction = -&g;
        for (s, y, rho, alpha) in memory.iter_mut().rev() {
            *alpha = *rho * s.dot(&direction);
            direction.axpy(-*alpha, y, 1.0);
        }
        direction *= scale;
        for (s, y, rho, alpha) in &memory {
            direction.axpy(alpha - rho * y.dot(&direction), s, 1.0);
        }
        // The quasi-Newton model predicts that a full step lowers the SSE by -gᵀd.
        // A zero gradient may be a saddle that the ordinary route can leave.
        if g.norm() == 0.0 {
            return None;
        }
        if direction.dot(&g).abs() <= FTOL * sse {
            return Some(tr.converged("ftol"));
        }
        if direction.norm() <= XTOL * (XTOL + x.norm()) {
            return Some(tr.converged("xtol"));
        }
        if !direction.iter().all(|v| v.is_finite()) {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;

    fn sum(n: usize) -> String {
        let terms: Vec<String> = (0..n).map(|j| format!("x{j}*a{j}")).collect();
        terms.join("+")
    }

    fn run(expr: &str, column: impl Fn(usize, usize) -> f64) -> (Option<Status>, Tracker) {
        let (n, m) = (LINKS_MIN_P, 4 * LINKS_MIN_P);
        let vars: Vec<String> = (0..n).map(|j| format!("x{j}")).collect();
        let c = compile(expr, &vars, None).unwrap();
        let x: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..m).map(|i| column(i, j)).collect())
            .collect();
        let truth = vec![0.05; c.params.len()];
        let mut y = vec![0.0; m];
        let mut prob = Problem::new(&c, x.clone(), y.clone(), None).unwrap();
        prob.residual(&truth, &mut y);
        let mut prob = Problem::new(&c, x, y, None).unwrap();
        let mut tr = Tracker::new(10_000.0, prob.inv_scale);
        let status = fit(&mut prob, &vec![0.0; truth.len()], &mut tr);
        (status, tr)
    }

    fn independent(i: usize, j: usize) -> f64 {
        let hash = (((i * 193 + j * 389 + 1) as f64) * 12.9898).sin() * 43758.5453;
        (hash - hash.floor() - 0.5) * 10.0_f64.powi(j as i32 % 3 - 1)
    }

    #[test]
    fn a_link_of_a_linear_predictor_is_solved_without_a_jacobian() {
        for expr in [
            format!("tanh({})", sum(LINKS_MIN_P)),
            format!("1/(1+exp(-({}+b)))+x0", sum(LINKS_MIN_P)),
        ] {
            let (status, tr) = run(&expr, independent);
            assert_eq!(status, Some(Status::Converged), "{expr}");
            assert!(tr.best_loss < 1e-12, "{expr}: {}", tr.best_loss);
        }
    }

    #[test]
    fn other_models_and_collinear_columns_keep_the_ordinary_route() {
        let product = format!("tanh({})*tanh({})", sum(LINKS_MIN_P), sum(LINKS_MIN_P));
        for expr in [sum(LINKS_MIN_P), product, format!("tanh({})", sum(4))] {
            assert_eq!(run(&expr, independent).0, None, "{expr}");
        }
        let alike = |i: usize, j: usize| (i as f64).sin() + 1e-3 * independent(i, j);
        let (status, tr) = run(&format!("tanh({})", sum(LINKS_MIN_P)), alike);
        assert_eq!((status, tr.nfev), (None, 0));
    }
}
