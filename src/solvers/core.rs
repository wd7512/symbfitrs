//! Levenberg–Marquardt.
//!
//! Every iteration factorises the column-scaled Jacobian once (QR→SVD, see [`crate::linalg`]);
//! retries with a larger damping reuse that factorisation. A trial is accepted iff its residual
//! sum of squares is finite and strictly smaller.

use nalgebra::{DMatrix, DVector};

use super::{Bounds, Lsq, Status};
use crate::linalg::LmFactor;
use crate::tracker::Stop;

/// Step-control strategy chosen by the routing tree.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Strategy {
    /// Damped retries on small problems, MINPACK's trust region on large ones.
    #[default]
    Auto,
    /// Grow λ after a rejected trial; cheapest on tiny dense problems.
    Damped,
    /// Solve the step-bound subproblem before every trial.
    Trust,
}

#[derive(Debug, Clone)]
pub struct Opts {
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub tau: f64,
    pub loss_floor: f64,
    /// Box constraints on the variables, one entry each (±∞ = free). `None` on both sides is
    /// unbounded and takes the original path.
    pub lower: Option<Vec<f64>>,
    pub upper: Option<Vec<f64>>,
    /// Step control selected by the routing tree.
    pub strategy: Strategy,
    /// Factorisation selected by the routing tree.
    pub factor: crate::linalg::FactorChoice,
    /// Stop after this many accepted steps (a load-independent phase boundary).
    pub max_steps: Option<usize>,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            ftol: 1e-15,
            xtol: 1e-15,
            gtol: 1e-15,
            tau: 1e-3,
            loss_floor: 1e-32,
            lower: None,
            upper: None,
            strategy: Strategy::Auto,
            factor: crate::linalg::FactorChoice::Auto,
            max_steps: None,
        }
    }
}

pub fn solve<F: Lsq>(f: &mut F, x0: &DVector<f64>, o: &Opts) -> Status {
    let solved = if o.lower.is_none() && o.upper.is_none() {
        run::<F, false>(f, x0, o)
    } else {
        run::<F, true>(f, x0, o)
    };
    match solved {
        Ok(s) => s,
        Err(Stop::Deadline) => Status::Deadline,
    }
}

/// The LM loop. `BOUNDED` is a const parameter so the default unbounded path compiles to the
/// original closed-form loop; only the bounded instantiation carries the active-set work.
#[allow(clippy::too_many_lines)]
fn run<F: Lsq, const BOUNDED: bool>(
    f: &mut F,
    x0: &DVector<f64>,
    o: &Opts,
) -> Result<Status, Stop> {
    let (n, m) = f.dims();
    let bounds = if BOUNDED {
        Bounds::new(n, &o.lower, &o.upper)
    } else {
        None
    };
    let mut x = x0.clone();
    if BOUNDED {
        if let Some(b) = &bounds {
            for j in 0..n {
                x[j] = x[j].clamp(b.lo[j], b.hi[j]);
            }
        }
    }
    let mut r = DVector::zeros(m);
    let fused = f.fused();
    let mut js = DMatrix::zeros(m, n);
    let mut jt = DMatrix::zeros(m, n);
    // A fused problem hands us J at the start point for free; keep it for the first iteration.
    let mut sse = if fused {
        f.residual_jacobian(&x, &mut r, &mut js)?
    } else {
        f.residual(&x, &mut r)?
    };
    let mut js_fresh = fused;
    if !sse.is_finite() {
        return Ok(Status::Failure("non-finite initial residual".into()));
    }
    f.accept();
    let floor = o.loss_floor / f.tracker().inv_scale;
    let mut d: DVector<f64> = DVector::from_element(n, 0.0);
    let mut cnorm = DVector::zeros(n);
    let mut delta = DVector::zeros(n);
    let mut step = DVector::zeros(n);
    let mut xt = DVector::zeros(n);
    let mut rt = DVector::zeros(m);
    let steps0 = f.tracker().steps;
    let mut fuse_first = fused;
    let mut damping = Damping::default();
    // Large problems amortise the subproblem solve: use MINPACK's trust region there. On
    // small problems the extra solves cost more than the step-quality gain. The router can
    // override either way.
    let use_trust = !BOUNDED
        && match o.strategy {
            Strategy::Auto => m >= 256,
            Strategy::Damped => false,
            Strategy::Trust => true,
        };
    let mut trust = TrustRegion::default();
    loop {
        if sse <= floor {
            return Ok(Status::Converged);
        }
        if js_fresh {
            js_fresh = false;
        } else if !f.jacobian(&x, &mut js)? {
            return Ok(Status::Failure("non-finite Jacobian".into()));
        }
        let Some((base, grad)) = scale_and_max_cosine(&mut js, &mut d, &r, sse, &mut cnorm)
        else {
            return Ok(Status::Failure("non-finite Jacobian".into()));
        };
        let (free, cosine) = if BOUNDED {
            let b = bounds.as_ref().expect("bounded run has bounds");
            let (free, cosine) = b.free_and_cosine(&x, &js, &r);
            (Some(free), cosine)
        } else {
            (None, base)
        };
        if cosine <= o.gtol {
            return Ok(Status::Converged);
        }
        let selected = if BOUNDED {
            let free = free.as_ref().expect("bounded run has a free set");
            (free.len() < n).then(|| js.select_columns(free.iter()))
        } else {
            None
        };
        let jsr = selected.as_ref().unwrap_or(&js);
        // The normal path reuses the already-scaled columns' largest norm and Jᵀr; a bounded
        // subset has different columns, so it recomputes g itself.
        let scale = cnorm.max().max(1e-300);
        let g = selected.is_none().then_some(&grad);
        let Some((scale, fac)) = LmFactor::new(jsr, &r, o.factor, scale, g) else {
            return Ok(Status::Failure("factorisation failed".into()));
        };
        let xs_norm = x.component_mul(&d).norm();
        damping.initialize(o.tau, scale);
        trust.initialize(xs_norm);
        // Only the first trial is likely to be accepted; fuse its Jacobian so an accepted
        // step feeds the next iteration without a second tape pass. After a rejected first
        // trial the damping persists, so the next one is likely rejected too: skip the
        // derivative work until a first trial is accepted again.
        let fuse_this = fused && fuse_first;
        let mut trial_no = 0usize;
        let (pred, sse_t) = loop {
            let (mut pred, pnorm) = if BOUNDED {
                let p = fac.step_free(jsr, damping.lambda, free.as_deref(), &mut step);
                (p, step.norm())
            } else if use_trust {
                trust.solve(&fac, jsr, &mut step)
            } else {
                let p = fac.step(jsr, damping.lambda, &mut step);
                (p, step.norm())
            };
            if step.norm() <= o.xtol * (o.xtol + xs_norm) {
                return Ok(Status::Converged);
            }
            for i in 0..n {
                xt[i] = x[i] + step[i] / d[i];
            }
            let clipped = if BOUNDED {
                let (b, free) = (
                    bounds.as_ref().expect("bounded run has bounds"),
                    free.as_ref().expect("bounded run has a free set"),
                );
                free.iter().fold(false, |moved, &j| {
                    let value = xt[j].clamp(b.lo[j], b.hi[j]);
                    let changed = value != xt[j];
                    xt[j] = value;
                    moved | changed
                })
            } else {
                false
            };
            if clipped {
                // the step was clipped into the box: predict from the step actually taken
                delta.copy_from(&(&xt - &x));
                step.copy_from(&delta.component_mul(&d));
                let jd = &js * &step;
                pred = -2.0 * r.dot(&jd) - jd.norm_squared();
            }
            let used_fused = fuse_this && trial_no == 0;
            let sse_t = if used_fused {
                f.residual_jacobian(&xt, &mut rt, &mut jt)?
            } else {
                f.residual(&xt, &mut rt)?
            };
            let rho = if pred > 0.0 && sse_t.is_finite() {
                (sse - sse_t) / pred
            } else {
                -1.0
            };
            if sse_t.is_finite() && sse_t < sse {
                let rho = if clipped && pred <= 0.0 { 0.0 } else { rho };
                if used_fused {
                    std::mem::swap(&mut js, &mut jt);
                    js_fresh = true;
                }
                if use_trust {
                    trust.update(rho, pnorm, sse, sse_t, pred);
                } else {
                    damping.accept(rho);
                }
                fuse_first = fused && trial_no == 0;
                break (pred, sse_t);
            }
            trial_no += 1;
            if use_trust {
                if trust.update(rho, pnorm, sse, sse_t, pred) {
                    return Ok(Status::Stalled);
                }
            } else if damping.exhausted(o.tau, scale) {
                return Ok(Status::Stalled);
            }
        };
        // accepted
        let small_f = sse - sse_t <= o.ftol * sse && pred <= o.ftol * sse;
        std::mem::swap(&mut x, &mut xt);
        std::mem::swap(&mut r, &mut rt);
        sse = sse_t;
        f.accept();
        f.tracker().steps += 1;
        if o.max_steps
            .is_some_and(|k| f.tracker().steps - steps0 >= k)
        {
            // Phase boundary, not a numerical stall; the caller decides what runs next.
            return Ok(Status::Stalled);
        }
        if small_f {
            return Ok(Status::Converged);
        }
    }
}

fn scale_and_max_cosine(
    js: &mut DMatrix<f64>,
    d: &mut DVector<f64>,
    r: &DVector<f64>,
    sse: f64,
    cnorm: &mut DVector<f64>,
) -> Option<(f64, DVector<f64>)> {
    // MINPACK scaling: d_j = max over iterations of ‖J_j‖ (1 for zero columns)
    for (j, (mut column, scale)) in js.column_iter_mut().zip(d.iter_mut()).enumerate() {
        let norm = column.norm();
        if !norm.is_finite() {
            return None;
        }
        *scale = (*scale).max(if norm > 0.0 { norm } else { 1.0 });
        column.unscale_mut(*scale);
        cnorm[j] = if norm > 0.0 { norm / *scale } else { 0.0 };
    }
    // gradient (cosine) test on the scaled problem, reusing the released norms
    let rn = sse.sqrt();
    let grad = js.tr_mul(r);
    let max_cosine = (0..js.ncols())
        .map(|j| {
            if cnorm[j] > 0.0 {
                grad[j].abs() / (cnorm[j] * rn)
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max);
    Some((max_cosine, grad))
}

/// LM damping. The first trial is an undamped Gauss–Newton step; λ only turns on after that
/// step is rejected. MINPACK behaves this way (λ = 0 on entry), and an unconditional
/// λ = τ·max‖J_j‖² is actively harmful on ill-conditioned Jacobians: the damped normal
/// equations take a large step along the near-null directions where the GN step is small.
struct Damping {
    lambda: f64,
    growth: f64,
}

impl Default for Damping {
    fn default() -> Self {
        Self {
            lambda: -1.0,
            growth: 2.0,
        }
    }
}

impl Damping {
    fn initialize(&mut self, _tau: f64, _smax: f64) {
        if self.lambda < 0.0 {
            self.lambda = 0.0;
        }
    }

    fn accept(&mut self, rho: f64) {
        self.lambda *= f64::max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0).powi(3));
        self.growth = 2.0;
    }

    fn exhausted(&mut self, tau: f64, smax: f64) -> bool {
        if self.lambda <= 0.0 {
            self.lambda = tau * smax * smax;
        } else {
            self.lambda *= self.growth;
            self.growth *= 2.0;
        }
        !self.lambda.is_finite() || self.lambda > 1e32 * smax * smax
    }
}


/// MINPACK's trust-region control. The step solves `min ‖A p + r‖²` subject to `‖p‖ ≤ delta`,
/// with columns already scaled by [`scale_and_max_cosine`]. A Gauss–Newton step (λ = 0) is
/// tried first; a larger λ is found by bisection only when that step exceeds the radius.
struct TrustRegion {
    delta: f64,
    lambda: f64,
    floor: f64,
    initialized: bool,
    first: bool,
}

impl Default for TrustRegion {
    fn default() -> Self {
        Self {
            delta: 0.0,
            lambda: 0.0,
            floor: 0.0,
            initialized: false,
            first: true,
        }
    }
}

impl TrustRegion {
    fn initialize(&mut self, xs_norm: f64) {
        if !self.initialized {
            self.delta = if xs_norm.is_finite() && xs_norm > 0.0 {
                100.0 * xs_norm
            } else {
                100.0
            };
            self.floor = 1e-14 * (1.0 + xs_norm.abs());
            self.initialized = true;
        }
    }

    /// MINPACK's first-step shrink: after the first subproblem, the radius is no larger
    /// than the step actually taken.
    fn finish(&mut self, pnorm: f64, pred: f64) -> (f64, f64) {
        if self.first {
            if pnorm < self.delta {
                self.delta = pnorm;
            }
            self.first = false;
        }
        (pred, pnorm)
    }

    /// Solve the subproblem, writing the scaled step to `out`; returns `(pred, ‖out‖)`.
    fn solve(&mut self, fac: &LmFactor, a: &DMatrix<f64>, out: &mut DVector<f64>) -> (f64, f64) {
        let pred0 = fac.step(a, 0.0, out);
        let n0 = out.norm();
        if n0.is_finite() && n0 <= 1.1 * self.delta {
            self.lambda = 0.0;
            return self.finish(n0, pred0);
        }
        let mut hi = if self.lambda > 0.0 {
            self.lambda
        } else {
            self.delta.max(1.0) * 1e-8
        };
        let mut p = out.clone();
        let mut best = (pred0, n0, hi);
        let mut feasible = false;
        for _ in 0..80 {
            let pred = fac.step(a, hi, &mut p);
            let n = p.norm();
            if n.is_finite() && n <= 1.1 * self.delta {
                best = (pred, n, hi);
                feasible = true;
                break;
            }
            hi *= 4.0;
            if !hi.is_finite() {
                break;
            }
        }
        if !feasible {
            out.copy_from(&p);
            self.lambda = hi;
            return self.finish(best.1, best.0);
        }
        // MINPACK solves ‖p(λ)‖ = Δ by an approximate Newton iteration on the nearly
        // linear 1/‖p‖ − 1/Δ. A secant on the same function converges in a few steps,
        // where plain bisection needed up to twenty factor solves.
        let mut lo = 0.0;
        let mut phi_lo = 1.0 / n0 - 1.0 / self.delta;
        let mut lam_hi = best.2;
        let mut phi_hi = 1.0 / best.1 - 1.0 / self.delta;
        for _ in 0..8 {
            let mut new = (lo * phi_hi - lam_hi * phi_lo) / (phi_hi - phi_lo);
            if !new.is_finite() || new <= lo || new >= lam_hi {
                new = 0.5 * (lo + lam_hi);
            }
            let pred = fac.step(a, new, out);
            let n = out.norm();
            if !n.is_finite() {
                lo = new;
                phi_lo = -1.0 / self.delta;
                continue;
            }
            if n <= 0.0 {
                lam_hi = new;
                phi_hi = f64::INFINITY;
                best = (pred, 0.0, new);
                continue;
            }
            let phi = 1.0 / n - 1.0 / self.delta;
            if phi > 0.0 {
                lam_hi = new;
                phi_hi = phi;
                best = (pred, n, new);
            } else {
                lo = new;
                phi_lo = phi;
            }
            if (n - self.delta).abs() <= 0.05 * self.delta {
                best = (pred, n, new);
                break;
            }
        }
        let _ = fac.step(a, best.2, out);
        self.lambda = best.2;
        self.finish(best.1, best.0)
    }

    /// MINPACK's δ/λ update after a trial. Returns true when the radius has collapsed.
    fn update(&mut self, ratio: f64, pnorm: f64, sse: f64, sse_t: f64, pred: f64) -> bool {
        let ratio = if ratio.is_finite() { ratio } else { -1.0 };
        let actual = if sse_t.is_finite() && sse_t * 0.01 < sse {
            1.0 - sse_t / sse
        } else {
            -1.0
        };
        if ratio <= 0.25 {
            let dir_der = -pred / sse;
            let mut temp = if actual >= 0.0 {
                0.5
            } else if dir_der < 0.0 {
                0.5 * dir_der / (dir_der + 0.5 * actual)
            } else {
                0.1
            };
            if !temp.is_finite() || temp < 0.1 || sse_t * 0.01 >= sse {
                temp = 0.1;
            }
            self.delta = temp * self.delta.min(pnorm * 10.0);
            self.lambda /= temp;
        } else if self.lambda == 0.0 || ratio >= 0.75 {
            self.delta = pnorm / 0.5;
            self.lambda *= 0.5;
        }
        !self.delta.is_finite() || self.delta < self.floor
    }
}
