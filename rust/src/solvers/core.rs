//! Levenberg–Marquardt.
//!
//! Every iteration factorises the column-scaled Jacobian once (QR→SVD, see [`crate::linalg`]);
//! retries with a larger damping reuse that factorisation. A trial is accepted iff its residual
//! sum of squares is finite and strictly smaller.

use nalgebra::{DMatrix, DVector};

use super::adam::AdamOpts;
use super::full::Prior;
use super::{Lsq, Status};
use crate::linalg::{factor_gram, factor_with_g};
use crate::tracker::Stop;

/// Which solver `fit` runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Method {
    /// Levenberg–Marquardt with variable projection (the default).
    #[default]
    Lm,
    /// Adam on all parameters (no variable projection); see [`super::adam`].
    Adam,
}

impl Method {
    pub fn parse(s: &str) -> Result<Method, String> {
        match s {
            "lm" => Ok(Method::Lm),
            "adam" => Ok(Method::Adam),
            _ => Err(format!("unknown method {s:?}: use \"lm\" or \"adam\"")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Opts {
    pub method: Method,
    pub adam: AdamOpts,
    /// A Gaussian prior on the parameters (MAP fit; turns variable projection off).
    pub prior: Option<Prior>,
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub tau: f64,
    pub loss_floor: f64,
    /// Box constraints on the variables (one entry each, ±∞ = free). Active-set: a variable on a
    /// bound whose descent direction points outward is held fixed for that iteration, and every
    /// trial point is clipped into the box. `None` on both = unbounded (the default behaviour).
    pub lower: Option<Vec<f64>>,
    pub upper: Option<Vec<f64>>,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { method: Method::Lm, adam: AdamOpts::default(), prior: None, ftol: 1e-15, xtol: 1e-15, gtol: 1e-15, tau: 1e-3, loss_floor: 1e-32, lower: None, upper: None }
    }
}

pub fn solve<F: Lsq>(f: &mut F, x0: &DVector<f64>, o: &Opts) -> Status {
    match run(f, x0, o) {
        Ok(s) => s,
        Err(Stop::Deadline) => Status::Deadline,
    }
}

fn run<F: Lsq>(f: &mut F, x0: &DVector<f64>, o: &Opts) -> Result<Status, Stop> {
    let (m, n) = (f.m(), f.n());
    let bounded = o.lower.is_some() || o.upper.is_some();
    // the box only exists when bounds were given: an unbounded fit allocates nothing for it
    let (lo, hi) = if bounded {
        let lo = DVector::from_vec(o.lower.clone().unwrap_or_else(|| vec![f64::NEG_INFINITY; n]));
        let hi = DVector::from_vec(o.upper.clone().unwrap_or_else(|| vec![f64::INFINITY; n]));
        if lo.len() != n || hi.len() != n || (0..n).any(|j| lo[j].is_nan() || hi[j].is_nan() || lo[j] > hi[j]) {
            return Ok(Status::Failure("bounds must have one entry per parameter, with lower <= upper".into()));
        }
        (lo, hi)
    } else {
        (DVector::zeros(0), DVector::zeros(0))
    };
    let mut x = x0.clone();
    if bounded {
        for j in 0..n {
            x[j] = x[j].clamp(lo[j], hi[j]); // the start is projected into the box
        }
    }
    let mut r = DVector::zeros(m);
    let mut sse = f.residual(&x, &mut r)?;
    if !sse.is_finite() {
        return Ok(Status::Failure("non-finite initial residual".into()));
    }
    f.accept();
    if f.tracker().accept_step(true) {
        return Ok(Status::MaxSteps);
    }
    let floor = o.loss_floor / f.tracker().inv_scale();
    let mut jac = DMatrix::zeros(m, n);
    // The original Jacobian is only needed by the bounded, clipped-step path. Unbounded fits
    // can column-scale it in place instead of allocating and copying a second m × n matrix.
    let mut js = if bounded { DMatrix::zeros(m, n) } else { DMatrix::zeros(0, 0) };
    let mut d: DVector<f64> = DVector::from_element(n, 0.0);
    let mut delta = DVector::zeros(n);
    let mut step = DVector::zeros(n);
    let mut xt = DVector::zeros(n);
    let mut rt = DVector::zeros(m);
    let mut lam = -1.0; // initialised from the first factorisation that needs it
    let mut nu = 2.0;
    loop {
        if sse <= floor {
            return Ok(Status::Converged);
        }
        let mut fast_fac = None;
        if !bounded && n >= 4 {
            if let Some((mut gm, mut gr)) = f.normal_equations(&x, &r)? {
                // Column scales and the cosine test from the Gram diagonal, which holds the
                // squared column norms.
                let mut dt = d.clone();
                let mut ok = true;
                for j in 0..n {
                    let v = gm[(j, j)];
                    let cn = if v > 0.0 { v.sqrt() } else { 0.0 };
                    if !cn.is_finite() {
                        ok = false;
                        break;
                    }
                    dt[j] = dt[j].max(if cn > 0.0 { cn } else { 1.0 });
                }
                if ok {
                    for j in 0..n {
                        gr[j] /= dt[j];
                    }
                    for i in 0..n {
                        for j in 0..n {
                            gm[(i, j)] /= dt[i] * dt[j];
                        }
                    }
                    let rn = r.norm();
                    let gmax = (0..n)
                        .map(|j| {
                            let v = gm[(j, j)];
                            let cn = if v > 0.0 { v.sqrt() } else { 0.0 };
                            if cn > 0.0 { gr[j].abs() / (cn * rn) } else { 0.0 }
                        })
                        .fold(0.0, f64::max);
                    if gmax <= o.gtol {
                        return Ok(Status::Converged);
                    }
                    if let Some(fac) = factor_gram(gm, gr) {
                        fast_fac = Some(fac);
                        d = dt;
                    }
                }
            }
        }
        let (fac, free, all_free) = if let Some(fac) = fast_fac {
            (fac, Vec::new(), true)
        } else {
            'old: {
        if !f.jacobian_unchecked(&x, &mut jac)? {
            return Ok(Status::Failure("non-finite Jacobian".into()));
        }
        // MINPACK scaling: d_j = max over iterations of ‖J_j‖ (1 for zero columns)
        for j in 0..n {
            let cn = jac.column(j).norm();
            // A non-finite norm means either a non-finite entry or (rarely) overflow while
            // squaring a large finite column; only the former is a failed Jacobian.
            if !cn.is_finite() && !jac.column(j).iter().all(|v| v.is_finite()) {
                return Ok(Status::Failure("non-finite Jacobian".into()));
            }
            d[j] = d[j].max(if cn > 0.0 { cn } else { 1.0 });
            if bounded {
                let mut col = js.column_mut(j);
                col.copy_from(&jac.column(j));
                col.unscale_mut(d[j]);
            } else {
                jac.column_mut(j).unscale_mut(d[j]);
            }
        }
        let js: &DMatrix<f64> = if bounded { &js } else { &jac };
        // gradient (cosine) test on the scaled problem
        let rn = r.norm();
        let grad = js.tr_mul(&r);
        // variables held fixed this iteration: on a bound with the descent direction pointing
        // outward (unbounded fits skip this, with no allocation per iteration)
        let held = |j: usize| bounded && ((x[j] <= lo[j] && grad[j] > 0.0) || (x[j] >= hi[j] && grad[j] < 0.0));
        let free: Vec<usize> = if bounded { (0..n).filter(|&j| !held(j)).collect() } else { Vec::new() };
        let all_free = !bounded || free.len() == n;
        let gmax: f64 = (0..n)
            .filter(|&j| !held(j))
            .map(|j| {
                let cn = js.column(j).norm();
                if cn > 0.0 { grad[j].abs() / (cn * rn) } else { 0.0_f64 }
            })
            .fold(0.0, f64::max);
        if gmax <= o.gtol {
            return Ok(Status::Converged);
        }
        let jf;
        let jsr: &DMatrix<f64> = if all_free {
            &js
        } else {
            jf = js.select_columns(free.iter());
            &jf
        };
        let gfree;
        let g_hint = if all_free {
            Some(&grad)
        } else {
            gfree = grad.select_rows(&free);
            Some(&gfree)
        };
        let Some(fac) = factor_with_g(jsr, &r, false, g_hint) else {
            return Ok(Status::Failure("factorisation failed".into()));
        };
                break 'old (fac, free, all_free);
            }
        };
        let mut stepf = if all_free { DVector::zeros(0) } else { DVector::zeros(free.len()) };
        let xs_norm = x.component_mul(&d).norm();
        if lam < 0.0 {
            lam = o.tau * fac.smax * fac.smax;
        }
        let (pred, sse_t) = loop {
            let mut pred = if all_free {
                fac.step(lam, &mut step)
            } else {
                let pf = fac.step(lam, &mut stepf);
                step.fill(0.0);
                for (k, &j) in free.iter().enumerate() {
                    step[j] = stepf[k];
                }
                pf
            };
            if step.norm() <= o.xtol * (o.xtol + xs_norm) {
                return Ok(Status::Converged);
            }
            for j in 0..n {
                delta[j] = step[j] / d[j];
            }
            let mut modified = false;
            for j in 0..n {
                xt[j] = x[j] + delta[j];
            }
            if bounded {
                for &j in &free {
                    let c = xt[j].clamp(lo[j], hi[j]);
                    if c != xt[j] {
                        xt[j] = c;
                        modified = true;
                    }
                }
            }
            if modified {
                // the step was clipped into the box: its predicted reduction is that of the step actually taken
                for j in 0..n {
                    delta[j] = xt[j] - x[j];
                    step[j] = delta[j] * d[j];
                }
                let jd = &jac * &delta;
                pred = -2.0 * r.dot(&jd) - jd.norm_squared();
            }
            let sse_t = f.residual(&xt, &mut rt)?;
            if sse_t.is_finite() && sse_t < sse {
                let rho = if modified && pred <= 0.0 { 0.0 } else { (sse - sse_t) / pred };
                lam *= f64::max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0).powi(3));
                nu = 2.0;
                break (pred, sse_t);
            }
            lam *= nu;
            nu *= 2.0;
            if !lam.is_finite() || lam > 1e32 * fac.smax * fac.smax {
                return Ok(Status::Stalled);
            }
        };
        // accepted
        let actual = sse - sse_t;
        let small_f = actual <= o.ftol * sse && pred <= o.ftol * sse;
        let small_x = step.norm() <= o.xtol * (o.xtol + xs_norm);
        std::mem::swap(&mut x, &mut xt);
        std::mem::swap(&mut r, &mut rt);
        sse = sse_t;
        f.accept();
        let capped = f.tracker().accept_step(false);
        if small_f || small_x {
            return Ok(Status::Converged);
        }
        if capped {
            return Ok(Status::MaxSteps);
        }
    }
}
