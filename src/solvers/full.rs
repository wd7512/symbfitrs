//! The model's own residual and Jacobian over all p parameters.

use nalgebra::{DMatrix, DVector};
use std::borrow::Cow;

use super::core::{solve, Opts};
use super::{Lsq, Status};
use crate::problem::{Problem, Transform};
use crate::tracker::{to_opt_bounds, to_opt_vec, Res, Tracker};

pub struct FullLsq<'a> {
    pub prob: &'a mut Problem,
    pub tr: &'a mut Tracker,
}

impl Lsq for FullLsq<'_> {
    fn dims(&self) -> (usize, usize) {
        (self.prob.p, self.prob.m)
    }
    fn tracker(&mut self) -> &mut Tracker {
        self.tr
    }
    fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
        let prob = &mut *self.prob;
        let sse = self
            .tr
            .timed(|| prob.residual(x.as_slice(), r.as_mut_slice()))?;
        self.tr.record(x.as_slice(), sse);
        Ok(sse)
    }
    fn jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        let prob = &mut *self.prob;
        self.tr.sampled_check()?;
        prob.jacobian(x.as_slice(), j);
        Ok(true)
    }
    fn keep(&mut self, from: &DVector<f64>, x: &DVector<f64>, sse: f64) -> bool {
        if self.prob.checks.3 {
            return negligible(from.as_slice(), x.as_slice());
        }
        self.tr.record(x.as_slice(), sse);
        true
    }
}

/// Whether a step moves no parameter by as much as the strict accuracy target.
pub(crate) fn negligible(from: &[f64], to: &[f64]) -> bool {
    std::iter::zip(from, to).all(|(a, b)| (a - b).abs() <= (1e-6 * a.abs()).max(1e-12))
}

/// Run `inner` in optimised space, with `cols[c]` the transform of solver
/// column `c` (`None` = identity). The inner solver only ever sees physical
/// values (and records those), while Jacobian columns are scaled by dθ/dz —
/// the chain rule. A transformed linear parameter must not reach an inner
/// VarPro: the caller routes those fits to full LM instead.
pub(crate) struct Transformed<'a> {
    inner: &'a mut dyn Lsq,
    cols: &'a [Option<Transform>],
}

fn phys(cols: &[Option<Transform>], x: &DVector<f64>) -> DVector<f64> {
    DVector::from_iterator(
        x.len(),
        (0..x.len()).map(|c| cols[c].map_or(x[c], |t| t.phys(x[c]))),
    )
}

impl Lsq for Transformed<'_> {
    fn dims(&self) -> (usize, usize) {
        self.inner.dims()
    }
    fn tracker(&mut self) -> &mut Tracker {
        self.inner.tracker()
    }
    fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
        let theta = phys(self.cols, x);
        // A rounded endpoint can have finite loss but a zero Jacobian. Reject
        // it before the inner solver can record it as the best iterate.
        if !crate::tracker::valid_trial(self.cols, theta.as_slice()) {
            let tr = self.tracker();
            tr.timed(|| ())?;
            tr.n_nonfinite += 1;
            return Ok(f64::INFINITY);
        }
        self.inner.residual(&theta, r)
    }
    fn accept(&mut self) {
        self.inner.accept();
    }
    fn keep(&mut self, from: &DVector<f64>, x: &DVector<f64>, sse: f64) -> bool {
        let theta = phys(self.cols, x);
        let from = phys(self.cols, from);
        crate::tracker::valid_trial(self.cols, theta.as_slice())
            && self.inner.keep(&from, &theta, sse)
    }
    fn jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        let ok = self.inner.jacobian(&phys(self.cols, x), j)?;
        if ok {
            for c in 0..x.len() {
                if let Some(t) = self.cols[c] {
                    j.column_mut(c).scale_mut(t.deriv(x[c]));
                }
            }
        }
        Ok(ok)
    }
}

/// Borrowed-or-owned z-space inputs for one fit (see [`z_space`]).
type ZSpace<'a> = Option<(Cow<'a, [f64]>, Cow<'a, Opts>)>;

/// Physical start and bounds → optimised ones, once per fit. No (or all-None)
/// transforms return the inputs borrowed, so the plain path allocates nothing.
pub(crate) fn z_space<'a>(opts: &'a Opts, theta0: &'a [f64]) -> ZSpace<'a> {
    let Some(spec) = opts.transforms.as_deref() else {
        return Some((Cow::Borrowed(theta0), Cow::Borrowed(opts)));
    };
    let (lower, upper) = to_opt_bounds(spec, &opts.lower, &opts.upper)?;
    let mut opts = opts.clone();
    // Logit steps need the clipping loop even without explicit physical bounds.
    (opts.lower, opts.upper) = (Some(lower), Some(upper));
    Some((Cow::Owned(to_opt_vec(spec, theta0)?), Cow::Owned(opts)))
}

/// Select the transformed solver once, with columns in solver order.
pub(crate) fn solve_maybe<F: Lsq>(f: &mut F, x: &DVector<f64>, o: &Opts) -> Status {
    let Some(cols) = o.transforms.as_deref() else {
        return solve(f, x, o);
    };
    solve(&mut Transformed { inner: f, cols }, x, o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;

    fn wrapped(expr: &str, x: Vec<f64>, y: Vec<f64>, z: &[f64]) -> (DMatrix<f64>, DMatrix<f64>) {
        let c = compile(expr, &["x".into()], None).unwrap();
        let mut prob = Problem::new(&c, vec![x], y, None).unwrap();
        let mut tr = Tracker::new(1000.0, prob.inv_scale);
        let spec = vec![None, Some(Transform::Log), Some(Transform::Logit(0.0, 2.0))];
        let mut inner = FullLsq {
            prob: &mut prob,
            tr: &mut tr,
        };
        let mut w = Transformed {
            inner: &mut inner,
            cols: &spec,
        };
        let (n, m) = w.dims();
        let z0 = DVector::from_column_slice(z);
        let mut r = DVector::zeros(m);
        w.residual(&z0, &mut r).unwrap();
        let mut jac = DMatrix::zeros(m, n);
        assert!(w.jacobian(&z0, &mut jac).unwrap());
        let mut fd = DMatrix::zeros(m, n);
        for c in 0..n {
            let (mut zp, mut zm) = (z0.clone(), z0.clone());
            let e = 1e-6 * z0[c].abs().max(1.0);
            zp[c] += e;
            zm[c] -= e;
            let (mut rp, mut rm) = (DVector::zeros(m), DVector::zeros(m));
            w.residual(&zp, &mut rp).unwrap();
            w.residual(&zm, &mut rm).unwrap();
            for row in 0..m {
                fd[(row, c)] = (rp[row] - rm[row]) / (2.0 * e);
            }
        }
        (jac, fd)
    }

    #[test]
    fn transformed_jacobian_matches_finite_differences() {
        let x: Vec<f64> = (0..12).map(|i| i as f64 * 0.3).collect();
        let y: Vec<f64> = x.iter().map(|t| t * 0.0 + 1.0).collect();
        // z = [a, log b, logit_{0,2} c]: chain rule through both transforms.
        let (jac, fd) = wrapped("a*exp(-b*x) + c", x, y, &[1.3, 0.4, -0.2]);
        for (got, want) in jac.iter().zip(fd.iter()) {
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                "{got} vs {want}"
            );
        }
    }
}
