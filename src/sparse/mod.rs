//! Models that are sums of local terms: each term is evaluated only where it is not exactly zero,
//! and LM solves normal equations that are zero outside an envelope around the diagonal. Linear
//! parameters are solved exactly at every trial (variable projection).

mod eval;
mod limits;
mod model;
mod skyline;

use nalgebra::DVector;

use crate::constants::{RANK_RTOL, SMALL_Y};
use crate::expr::terms;
use crate::problem::Problem;
use crate::solvers::core::{Damping, Opts};
use crate::solvers::Status;
use crate::tracker::{Stop, Tracker};
use limits::Limits;
use model::{Model, Point};
use skyline::Skyline;

/// One column's products with the linear columns, by row.
#[derive(Clone, Default)]
struct Products(Vec<(usize, f64)>);

/// Parameters from which the route is tried, and the most one term may have. Below this it did
/// not clearly beat the dense solve on AMD processors.
pub(crate) const MIN_P: usize = 350;
const TERM_P: usize = 12;
/// Added to the unit diagonal of exactly solved parameters; a failed factorisation raises it.
const RIDGE: f64 = 1e-15;
const MOST_RIDGE: f64 = 1e-6;
/// The same for the column scaling, which needs no more than a few digits.
const PROJECTION_RIDGE: f64 = 1e-12;
/// The least of a column's squared norm that its scale keeps, however much the linear ones absorb.
const NORM_FLOOR: f64 = 1e-4;

/// Zero all that couples a held row, and give it and any empty one a unit diagonal.
fn isolate(a: &mut Skyline, held: &[bool]) {
    for i in 0..held.len() {
        for k in a.first[i]..i {
            if held[i] || held[k] {
                *a.at(i, k) = 0.0;
            }
        }
        if held[i] || *a.at(i, i) == 0.0 {
            *a.at(i, i) = 1.0;
        }
    }
}

/// Fit `prob` here if its model is a large enough sum of local terms, else None. Only fits
/// without transforms.
#[inline(never)]
pub(crate) fn fit(
    prob: &mut Problem,
    theta0: &[f64],
    tr: &mut Tracker,
    o: &Opts,
) -> Option<Status> {
    // The finishing steps for jumps, square roots and tiny data build the full Jacobian or refit
    // with a step limit; such fits keep the dense path, so their labels are unchanged.
    let finished_dense =
        prob.checks.0 || prob.checks.1 || prob.y_eff.iter().all(|y| y.abs() < SMALL_Y);
    // The finishing steps refit with an infinite step limit, which no user can pass.
    let refit = o.step_limit.is_some_and(f64::is_infinite);
    if o.transforms.is_some() || refit || finished_dense || prob.x.is_empty() {
        return None;
    }
    let mut model = Model::new(prob, terms(&prob.f.0, TERM_P)?);
    let start = model.point(theta0.to_vec());
    let Some(at) = model.layout(&start) else {
        // Building this may use up the budget before the dense fit evaluates anything.
        tr.record(&start.theta, start.sse);
        return None;
    };
    if tr.max_nfev == Some(0) {
        return Some(Status::Limit("max_nfev"));
    }
    let limits = Limits::new(o, prob.p);
    let mut linear = vec![false; prob.p];
    // As in the dense solve, a step limit or a bound on a linear parameter turns their exact
    // solution off, so that limits apply to every parameter.
    let projects = limits
        .as_ref()
        .is_none_or(|l| l.cap.is_none() && !prob.lin.iter().any(|&j| l.bounds(j)));
    for &j in prob.lin.iter().filter(|_| projects) {
        linear[j] = true;
    }
    let mut lm = Lm {
        model,
        at,
        linear,
        limits,
        d: vec![0.0; prob.p],
        damping: Damping::default(),
        ridge: RIDGE,
    };
    let start = lm.project(start);
    Some(match lm.solve(start, tr, o) {
        Ok(status) => status,
        Err(Stop::Deadline) => Status::Deadline,
    })
}

/// The LM loop of [`crate::solvers::core`] on sparse normal equations.
struct Lm {
    model: Model,
    /// Each parameter's row in the equations.
    at: Vec<usize>,
    linear: Vec<bool>,
    limits: Option<Limits>,
    /// MINPACK column scaling, by parameter.
    d: Vec<f64>,
    damping: Damping,
    ridge: f64,
}

/// The equations at one point, columns scaled.
struct Equations {
    a: Skyline,
    g: DVector<f64>,
    /// The largest absolute row sum's root, which sets the first damping.
    scale: f64,
    cosine: f64,
}

impl Lm {
    /// `found` with the linear parameters solved exactly, the others held.
    fn project(&mut self, found: Point) -> Point {
        if !found.sse.is_finite() || !self.linear.contains(&true) {
            return found;
        }
        let (mut a, g) = self.model.normal(&found, &self.at);
        let p = found.theta.len();
        let (empty, out) = self.linear_block(&mut a);
        let mut ridge = RIDGE;
        while ridge <= MOST_RIDGE {
            let mut damped = a.clone();
            for i in 0..p {
                *damped.at(i, i) *= 1.0 + ridge;
            }
            let mut step: Vec<f64> = (0..p).map(|i| if out[i] { 0.0 } else { -g[i] }).collect();
            if damped.solve(&mut step) {
                let moved = |j: usize| match empty[self.at[j]] {
                    true => 0.0,
                    false => found.theta[j] + step[self.at[j]],
                };
                let theta = (0..p).map(moved).collect();
                let solved = self.model.point(theta);
                return if solved.sse < found.sse {
                    solved
                } else {
                    found
                };
            }
            ridge *= 100.0;
        }
        found
    }

    /// By row: whether it is not a linear parameter's.
    fn held(&self) -> Vec<bool> {
        let mut held = vec![true; self.at.len()];
        for (&i, &linear) in self.at.iter().zip(&self.linear) {
            held[i] = !linear;
        }
        held
    }

    /// Cut `a` down to the linear columns. By row, whether that column is empty, zero to the
    /// rank cut-off of the dense solve, and whether it is left out (empty or not linear). An
    /// empty column's parameter is 0, as in the dense solve; else it takes a huge value, and
    /// every later step looks small next to it.
    fn linear_block(&self, a: &mut Skyline) -> (Vec<bool>, Vec<bool>) {
        let held = self.held();
        let diagonal: Vec<f64> = (0..self.at.len()).map(|i| *a.at(i, i)).collect();
        let most = (diagonal.iter().zip(&held))
            .filter(|(_, &held)| !held)
            .fold(0.0_f64, |most, (&v, _)| most.max(v));
        let rtol = RANK_RTOL * self.model.y.len().max(self.at.len()) as f64;
        let empty: Vec<bool> = (diagonal.iter().zip(&held))
            .map(|(&v, &held)| !held && v <= rtol * rtol * most)
            .collect();
        let out: Vec<bool> = held.iter().zip(&empty).map(|(h, e)| *h || *e).collect();
        isolate(a, &out);
        (empty, out)
    }

    /// The squared column norms of J, the nonlinear ones with what the linear columns can
    /// absorb taken out, as the dense projection scales them.
    fn column_norms(&self, a: &mut Skyline) -> Vec<f64> {
        let p = self.at.len();
        let mut norms: Vec<f64> = (0..p).map(|i| *a.at(i, i)).collect();
        let held = self.held();
        let mut linear = a.clone();
        let (empty, _) = self.linear_block(&mut linear);
        for i in 0..p {
            *linear.at(i, i) *= 1.0 + PROJECTION_RIDGE;
        }
        if !self.linear.contains(&true) || !linear.factorise() {
            return norms;
        }
        // Each nonlinear column's products with the linear ones.
        let mut with = vec![Products::default(); p];
        for i in 0..p {
            for k in a.first[i]..i {
                if held[i] != held[k] && !empty[i] && !empty[k] {
                    let (column, row) = if held[i] { (i, k) } else { (k, i) };
                    with[column].0.push((row, *a.at(i, k)));
                }
            }
        }
        let mut b = vec![0.0; p];
        for (norm, Products(products)) in norms.iter_mut().zip(&with) {
            let Some(from) = products.iter().map(|&(i, _)| i).min() else {
                continue;
            };
            b.fill(0.0);
            for &(i, v) in products {
                b[i] = v;
            }
            // A column that the linear ones absorb almost whole must not be scaled to nothing.
            let full = *norm;
            *norm = (full - linear.inverse_norm(&mut b, from)).max(full * NORM_FLOOR);
        }
        norms
    }

    /// None if a column is not finite.
    fn equations(&mut self, point: &Point) -> Option<Equations> {
        let (mut a, mut g) = self.model.normal(point, &self.at);
        let p = point.theta.len();
        let mut cosine = 0.0_f64;
        let mut d = vec![0.0; p];
        let norms = self.column_norms(&mut a);
        let mut held = vec![false; p];
        for (j, scale) in self.d.iter_mut().enumerate() {
            let i = self.at[j];
            let norm = norms[i].sqrt();
            if !norm.is_finite() {
                return None;
            }
            *scale = (*scale).max(if norm > 0.0 { norm } else { 1.0 });
            d[i] = *scale;
            let limits = self.limits.as_ref();
            held[i] = limits.is_some_and(|l| l.holds(j, point.theta[j], g[i]));
            if held[i] {
                g[i] = 0.0;
            } else if norm > 0.0 {
                cosine = cosine.max(g[i].abs() / (norm * point.sse.sqrt()));
            }
        }
        if held.contains(&true) {
            isolate(&mut a, &held);
            // Scaled below like any other row, so it stays 1 and does not set the damping.
            for i in (0..p).filter(|&i| held[i]) {
                *a.at(i, i) = d[i] * d[i];
            }
        }
        let mut sums = vec![0.0_f64; p];
        for i in 0..p {
            g[i] /= d[i];
            for j in a.first[i]..=i {
                let v = a.at(i, j);
                *v /= d[i] * d[j];
                sums[i] += v.abs();
                if i != j {
                    sums[j] += v.abs();
                }
            }
        }
        let scale = sums.iter().copied().fold(0.0, f64::max).sqrt();
        Some(Equations {
            a,
            g,
            scale,
            cosine,
        })
    }

    /// The damped step in scaled space, or None if the equations are singular.
    fn step(&mut self, eq: &Equations) -> Option<DVector<f64>> {
        let mut damped = eq.a.clone();
        for (j, &i) in self.at.iter().enumerate() {
            // Linear parameters are solved exactly after each step: damp the others.
            let lambda = if self.linear[j] {
                self.ridge
            } else {
                self.damping.lambda
            };
            *damped.at(i, i) += lambda;
        }
        let mut step = -eq.g.clone();
        if damped.solve(step.as_mut_slice()) {
            return Some(step);
        }
        // Still singular under heavy damping: exact parameters that repeat each other.
        if self.damping.lambda > 1e-3 {
            self.ridge = (self.ridge * 100.0).min(MOST_RIDGE);
        }
        None
    }

    /// The decrease of Σ r² that the equations predict for `step`.
    fn predicted(&self, eq: &Equations, step: &DVector<f64>) -> f64 {
        let damped: f64 = (self.at.iter().zip(&self.linear))
            .filter(|(_, &linear)| !linear)
            .map(|(&i, _)| step[i].powi(2))
            .sum();
        -eq.g.dot(step) + self.damping.lambda * damped
    }

    /// Keep `theta`, a step from `point`, inside the limits; whether it had to be moved.
    fn clip(&self, point: &Point, theta: &mut [f64]) -> bool {
        let Some(limits) = &self.limits else {
            return false;
        };
        let mut moved = false;
        for (j, to) in theta.iter_mut().enumerate() {
            if !self.linear[j] {
                let inside = limits.clip(j, point.theta[j], *to);
                moved |= inside != *to;
                *to = inside;
            }
        }
        moved
    }

    /// The decrease of Σ r² that the equations predict for the step actually taken.
    fn predicted_clipped(&self, eq: &Equations, point: &Point, theta: &[f64]) -> f64 {
        let mut step = DVector::zeros(theta.len());
        for (j, &i) in self.at.iter().enumerate() {
            step[i] = (theta[j] - point.theta[j]) * self.d[j];
        }
        -2.0 * eq.g.dot(&step) - eq.a.quadratic(step.as_slice())
    }

    fn nonlinear_step_is_small(&self, point: &Point, step: &DVector<f64>, xtol: f64) -> bool {
        let moved = (self.linear.iter().enumerate()).filter(|(_, &linear)| !linear);
        let (mut step2, mut x2, mut any) = (0.0, 0.0, false);
        for (j, _) in moved {
            step2 += step[self.at[j]].powi(2);
            x2 += (point.theta[j] * self.d[j]).powi(2);
            any = true;
        }
        any && step2.sqrt() <= xtol * (xtol + x2.sqrt())
    }

    /// The next point, lower than `point`, with its predicted decrease; else why there is none.
    fn advance(
        &mut self,
        point: &Point,
        eq: &Equations,
        tr: &mut Tracker,
        o: &Opts,
    ) -> Result<Result<(Point, f64, bool), Status>, Stop> {
        let p = point.theta.len();
        let xs_norm = (0..p)
            .map(|j| (point.theta[j] * self.d[j]).powi(2))
            .sum::<f64>()
            .sqrt();
        // Once a step has been rejected, judge the size on the nonlinear parameters alone, as
        // the dense projection does: the linear ones follow from them, down to rounding.
        let mut rejected = false;
        let mut retried = false;
        let capped = self.limits.as_ref().is_some_and(|l| l.cap.is_some());
        loop {
            if let Some(step) = self.step(eq) {
                let small = step.norm() <= o.xtol * (o.xtol + xs_norm);
                if small || rejected && self.nonlinear_step_is_small(point, &step, o.xtol) {
                    // After rejected capped trials a tiny step is damping at work.
                    if retried && capped {
                        return Ok(Err(Status::Stalled));
                    }
                    return Ok(Err(tr.converged("xtol")));
                }
                if tr.max_iterations.is_some_and(|m| tr.steps >= m) {
                    return Ok(Err(Status::Limit("max_iterations")));
                }
                if tr.max_nfev.is_some_and(|m| tr.nfev >= m) {
                    return Ok(Err(Status::Limit("max_nfev")));
                }
                let mut pred = self.predicted(eq, &step);
                let mut theta: Vec<f64> = (0..p)
                    .map(|j| point.theta[j] + step[self.at[j]] / self.d[j])
                    .collect();
                let clipped = self.clip(point, &mut theta);
                if clipped {
                    pred = self.predicted_clipped(eq, point, &theta);
                }
                let trial = tr.timed(|| {
                    let found = self.model.point(theta);
                    self.project(found)
                })?;
                tr.record(&trial.theta, trial.sse);
                if trial.sse.is_finite() && trial.sse < point.sse {
                    let rho = if clipped && pred <= 0.0 {
                        0.0
                    } else {
                        (point.sse - trial.sse) / pred
                    };
                    self.damping.accept(rho);
                    return Ok(Ok((trial, pred, clipped && capped)));
                }
                rejected = true;
                retried |= clipped;
            }
            if self.damping.exhausted(eq.scale) {
                return Ok(Err(Status::Stalled));
            }
        }
    }

    fn solve(&mut self, mut point: Point, tr: &mut Tracker, o: &Opts) -> Result<Status, Stop> {
        // Recorded before the deadline check, so a fit out of time still returns its start.
        tr.record(&point.theta, point.sse);
        tr.timed(|| ())?;
        if !point.sse.is_finite() {
            return Ok(Status::Failure("non-finite initial residual".into()));
        }
        let floor = o.loss_floor / tr.inv_scale;
        let mut progressed = false;
        loop {
            if point.sse <= floor {
                return Ok(tr.converged("exact"));
            }
            tr.check()?;
            let Some(eq) = self.equations(&point) else {
                return Ok(tr.nonfinite_abort(progressed));
            };
            if eq.cosine <= o.gtol {
                return Ok(tr.converged("gtol"));
            }
            self.damping.initialize(o.tau, eq.scale);
            let (next, pred, cut) = match self.advance(&point, &eq, tr, o)? {
                Ok(next) => next,
                Err(status) => return Ok(status),
            };
            // A step the cap cut short gains little because of the cap.
            let gain = point.sse - next.sse;
            let small = !cut && gain <= o.ftol * point.sse && pred <= o.ftol * point.sse;
            point = next;
            tr.steps += 1;
            progressed = true;
            if small {
                return Ok(tr.converged("ftol"));
            }
        }
    }
}
