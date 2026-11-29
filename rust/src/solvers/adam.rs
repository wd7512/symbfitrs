//! Adam (Kingma & Ba 2015) on the loss L(θ) = inv_scale · Σ r(θ)², written out by hand.
//!
//! Each step evaluates the residual (recorded as a trial) and the exact Jacobian from the
//! model's derivative tape, takes the gradient g = 2 · inv_scale · Jᵀ r and applies
//!
//!   m ← β₁ m + (1 − β₁) g,   v ← β₂ v + (1 − β₂) g²,
//!   θ ← θ − lr · m̂ / (√v̂ + ε),   m̂ = m / (1 − β₁ᵗ),  v̂ = v / (1 − β₂ᵗ).
//!
//! Every step is accepted (Adam does not line-search), so the loss need not fall monotonically;
//! the tracker keeps the best point seen. Bounds are kept by projecting θ into the box after each
//! step. A step that lands on a non-finite loss is undone and the learning rate halved; the fit
//! stops as stalled once it has been halved 30 times. Adam has no natural convergence test: it
//! stops on a zero gradient, the loss floor, `max_steps` or the deadline.

use nalgebra::{DMatrix, DVector};

use super::core::Opts;
use super::{Lsq, Status};
use crate::tracker::Stop;

#[derive(Debug, Clone)]
pub struct AdamOpts {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
}

impl Default for AdamOpts {
    fn default() -> Self {
        AdamOpts { lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8 }
    }
}

pub fn solve<F: Lsq>(f: &mut F, x0: &DVector<f64>, o: &Opts, a: &AdamOpts) -> Status {
    match run(f, x0, o, a) {
        Ok(s) => s,
        Err(Stop::Deadline) => Status::Deadline,
    }
}

fn run<F: Lsq>(f: &mut F, x0: &DVector<f64>, o: &Opts, a: &AdamOpts) -> Result<Status, Stop> {
    let (m, n) = (f.m(), f.n());
    if !(a.lr > 0.0 && a.lr.is_finite()) || !(0.0..1.0).contains(&a.beta1) || !(0.0..1.0).contains(&a.beta2) || a.eps.is_nan() || a.eps <= 0.0 {
        return Ok(Status::Failure("Adam needs lr > 0, 0 <= beta1, beta2 < 1 and eps > 0".into()));
    }
    let lo = o.lower.clone().unwrap_or_else(|| vec![f64::NEG_INFINITY; n]);
    let hi = o.upper.clone().unwrap_or_else(|| vec![f64::INFINITY; n]);
    let project = |x: &mut DVector<f64>| {
        for j in 0..n {
            x[j] = x[j].clamp(lo[j], hi[j]);
        }
    };
    let mut x = x0.clone();
    project(&mut x);
    let mut r = DVector::zeros(m);
    let sse0 = f.residual(&x, &mut r)?;
    if !sse0.is_finite() {
        return Ok(Status::Failure("non-finite initial residual".into()));
    }
    f.accept();
    if f.tracker().accept_step(true) {
        return Ok(Status::MaxSteps);
    }
    let scale = 2.0 * f.tracker().inv_scale();
    let floor = o.loss_floor / f.tracker().inv_scale();
    let mut sse = sse0;
    let mut jac = DMatrix::zeros(m, n);
    let mut mom: DVector<f64> = DVector::zeros(n); // first moment
    let mut vel: DVector<f64> = DVector::zeros(n); // second moment
    let (mut b1t, mut b2t) = (1.0, 1.0); // β₁ᵗ, β₂ᵗ
    let mut lr = a.lr;
    let mut halvings = 0;
    let mut x_prev = x.clone();
    loop {
        if sse <= floor {
            return Ok(Status::Converged);
        }
        if !f.jacobian(&x, &mut jac)? {
            return Ok(Status::Failure("non-finite Jacobian".into()));
        }
        let g = jac.tr_mul(&r) * scale;
        if g.iter().all(|&v| v == 0.0) {
            return Ok(Status::Converged);
        }
        b1t *= a.beta1;
        b2t *= a.beta2;
        for j in 0..n {
            mom[j] = a.beta1 * mom[j] + (1.0 - a.beta1) * g[j];
            vel[j] = a.beta2 * vel[j] + (1.0 - a.beta2) * g[j] * g[j];
        }
        x_prev.copy_from(&x);
        loop {
            for j in 0..n {
                let mhat = mom[j] / (1.0 - b1t);
                let vhat = vel[j] / (1.0 - b2t);
                x[j] = x_prev[j] - lr * mhat / (vhat.sqrt() + a.eps);
            }
            project(&mut x);
            let sse_t = f.residual(&x, &mut r)?;
            if sse_t.is_finite() {
                sse = sse_t;
                break;
            }
            halvings += 1; // undo the step, halve the rate and retry from the same moments
            lr *= 0.5;
            if halvings > 30 {
                return Ok(Status::Stalled);
            }
        }
        f.accept();
        if f.tracker().accept_step(false) {
            return Ok(Status::MaxSteps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;
    use crate::problem::Problem;
    use crate::solvers::full::FullLsq;
    use crate::tracker::Tracker;

    #[test]
    fn adam_fits_a_line_and_respects_bounds() {
        let c = compile("a*x + b", &["x".into()], None).unwrap();
        let x: Vec<f64> = (0..20).map(|i| i as f64 / 10.0).collect();
        let y: Vec<f64> = x.iter().map(|v| 0.7 * v - 0.3).collect();
        let mut prob = Problem::new(&c, &[x], y, None).unwrap();
        let mut tr = Tracker::new(2000.0, &[], prob.inv_scale);
        tr.enable_trace(false, Some(20_000));
        let a = AdamOpts { lr: 0.01, ..AdamOpts::default() };
        let st = solve(&mut FullLsq { prob: &mut prob, tr: &mut tr }, &DVector::from_vec(vec![0.0, 0.0]), &Opts::default(), &a);
        assert!(matches!(st, Status::MaxSteps | Status::Converged), "{st:?}");
        assert!(tr.best_loss < 1e-8, "{}", tr.best_loss);
        let b = tr.best_theta.clone().unwrap();
        assert!((b[0] - 0.7).abs() < 1e-3 && (b[1] + 0.3).abs() < 1e-3, "{b:?}");

        let mut tr = Tracker::new(2000.0, &[], prob.inv_scale);
        tr.enable_trace(false, Some(5_000));
        let o = Opts { lower: Some(vec![f64::NEG_INFINITY, 0.0]), ..Opts::default() };
        solve(&mut FullLsq { prob: &mut prob, tr: &mut tr }, &DVector::from_vec(vec![0.0, 1.0]), &o, &a);
        assert!(tr.best_theta.unwrap()[1] >= 0.0);
    }
}
