//! Levenberg–Marquardt.
//!
//! Every iteration factorises the column-scaled Jacobian once (QR→SVD, see [`crate::linalg`]);
//! retries with a larger damping reuse that factorisation. A trial is accepted iff its residual
//! sum of squares is finite and strictly smaller.

use nalgebra::{DMatrix, DVector};

use super::{Bounds, Lsq, Status};
use crate::linalg::LmFactor;
use crate::tracker::Stop;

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
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            ftol: FTOL,
            xtol: XTOL,
            gtol: GTOL,
            tau: TAU,
            loss_floor: LOSS_FLOOR,
            lower: None,
            upper: None,
        }
    }
}

pub fn solve<F: Lsq + SketchTrial>(f: &mut F, x0: &DVector<f64>, o: &Opts) -> Status {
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
// Single LM loop: damping, acceptance and Anderson state are threaded through it; extraction would thread ~20 locals.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
fn run<F: Lsq + SketchTrial, const BOUNDED: bool>(
    f: &mut F,
    x0: &DVector<f64>,
    o: &Opts,
) -> Result<Status, Stop> {
    let (n, m) = f.dims();
    let bounds = Bounds::new(n, &o.lower, &o.upper);
    let mut x = x0.clone(); // the driver clamps the start into any bounds
    let mut r = DVector::zeros(m);
    let mut sse = f.residual(&x, &mut r)?;
    if !sse.is_finite() {
        return Ok(Status::Failure("non-finite initial residual".into()));
    }
    f.accept();
    // Sketch baseline at the accepted iterate (`sketch-trial`): subset SSE of
    // the rows the trial sketch will be paired against. `None` for VarPro and
    // for problems below the row threshold, which disables screening.
    #[cfg(feature = "sketch-trial")]
    let mut sketch_cur: Option<f64> = f.sketch_sse(&x).map(|(s, _)| s);
    #[cfg(feature = "phase-stop")]
    let (floor, ftol, xtol) = (
        crate::constants::PHASE_LOSS_FLOOR.max(o.loss_floor) / f.tracker().inv_scale,
        crate::constants::PHASE_FTOL,
        crate::constants::PHASE_XTOL,
    );
    #[cfg(not(feature = "phase-stop"))]
    let (floor, ftol, xtol) = (o.loss_floor / f.tracker().inv_scale, o.ftol, o.xtol);
    let mut js = DMatrix::zeros(m, n);
    let mut d: DVector<f64> = DVector::from_element(n, 0.0);
    let mut cnorm = DVector::zeros(n);
    let mut grad = DVector::zeros(n);
    let mut delta = DVector::zeros(n);
    let mut step = DVector::zeros(n);
    let mut xt = DVector::zeros(n);
    let mut rt = DVector::zeros(m);
    #[cfg(not(feature = "dogleg"))]
    let mut damping = Damping::default();
    #[cfg(feature = "dogleg")]
    let mut trust = TrustRegion::with_cfg(DoglegCfg::from_env());
    #[cfg(feature = "dogleg")]
    let mut dl_gn = DVector::zeros(n);
    #[cfg(feature = "dogleg")]
    let mut dl_sd = DVector::zeros(n);
    #[cfg(feature = "dogleg")]
    let mut dl_grad = DVector::zeros(n);
    #[cfg(feature = "dogleg")]
    let mut dl_jd = DVector::zeros(m);
    let mut progressed = false;
    #[cfg(feature = "lag-jac")]
    let mut lag_fac: Option<LmFactor> = None;
    #[cfg(feature = "lag-jac")]
    let mut lag_scale = 0.0f64;
    #[cfg(feature = "lag-jac")]
    let mut lag_age = 0usize;
    #[cfg(feature = "lag-jac")]
    let mut lag_force_exact = true;
    #[cfg(feature = "lag-jac")]
    let mut lag_retry = false;
    #[cfg(feature = "lag-jac")]
    let mut lag_rho = 1.0f64;
    #[cfg(feature = "lag-jac")]
    let mut lag_rel_step = f64::INFINITY;
    #[cfg(feature = "anderson")]
    let anderson_cfg = AndersonCfg::from_env();
    #[cfg(feature = "anderson")]
    let mut anderson_hist_x: Vec<DVector<f64>> = Vec::new();
    #[cfg(feature = "anderson")]
    let mut anderson_hist_g: Vec<DVector<f64>> = Vec::new();
    #[cfg(feature = "anderson")]
    let mut anderson_reject_streak = 0usize;
    #[cfg(feature = "anderson")]
    let mut anderson_cooldown_left = 0usize;
    #[cfg(feature = "anderson")]
    let mut anderson_since_attempt = 0usize;
    #[cfg(feature = "anderson")]
    let mut anderson_block_start: Option<DVector<f64>> = None;
    #[cfg(feature = "anderson")]
    let mut anderson_block_len = 0usize;
    #[cfg(feature = "anderson")]
    let mut anderson_just_accepted = false;
    #[cfg(feature = "anderson")]
    let mut xa = DVector::zeros(n);
    #[cfg(feature = "anderson")]
    let mut ra = DVector::zeros(m);
    loop {
        if sse <= floor {
            return Ok(Status::Converged);
        }
        #[cfg(feature = "lag-jac")]
        let use_lag = !BOUNDED
            && m.saturating_mul(n) >= crate::constants::LAG_MIN_WORK
            && !cfg!(feature = "sketch-trial")
            && lag_fac.is_some()
            && lag_age < crate::constants::LAG_MAX
            && !lag_force_exact
            && sse > floor * crate::constants::LAG_NEAR_MULT
            && lag_rel_step > crate::constants::LAG_NEAR_STEP_REL
            && lag_rho >= crate::constants::LAG_MIN_RHO;
        #[cfg(not(feature = "lag-jac"))]
        let use_lag = false;
        let fac: LmFactor;
        let scale: f64;
        let free: Option<Vec<usize>>;
        let selected: Option<DMatrix<f64>>;
        if use_lag {
            #[cfg(feature = "lag-jac")]
            {
                js.tr_mul_to(&r, &mut grad);
                let mut taken = lag_fac.take().expect("use_lag implies a stored factor");
                if !lag_set_grad(&mut taken, &grad) {
                    lag_force_exact = true;
                    continue;
                }
                LAG_ITERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                fac = taken;
                scale = lag_scale;
                free = None;
                selected = None;
            }
            #[cfg(not(feature = "lag-jac"))]
            unreachable!()
        } else {
            #[cfg(feature = "lag-jac")]
            LAG_JAC_EVALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if !f.jacobian(&x, &mut js)? {
                return Ok(f.tracker().nonfinite_abort(progressed));
            }
            let Some(base) =
                scale_and_max_cosine(&mut js, &mut d, &r, sse, (&mut cnorm, &mut grad))
            else {
                return Ok(f.tracker().nonfinite_abort(progressed));
            };
            let (free0, cosine0) = if BOUNDED {
                let b = bounds.as_ref().expect("bounded run has bounds");
                let (free, cosine) = b.free_and_cosine(&x, &js, &r);
                (Some(free), cosine)
            } else {
                (None, base)
            };
            free = free0;
            if cosine0 <= o.gtol {
                return Ok(Status::Converged);
            }
            selected = if BOUNDED {
                let free = free.as_ref().expect("bounded run has a free set");
                (free.len() < n).then(|| js.select_columns(free.iter()))
            } else {
                None
            };
            let jsr0 = selected.as_ref().unwrap_or(&js);
            let Some((scale0, fac0)) = LmFactor::new(jsr0, &r, selected.is_none().then_some(&grad))
            else {
                return Ok(Status::Failure("factorisation failed".into()));
            };
            scale = scale0;
            fac = fac0;
            #[cfg(feature = "lag-jac")]
            {
                lag_scale = scale0;
            }
        }
        let jsr = selected.as_ref().unwrap_or(&js);
        delta.copy_from(&x);
        delta.component_mul_assign(&d);
        let xs_norm = delta.norm();
        #[cfg(not(feature = "dogleg"))]
        damping.initialize(o.tau, scale);
        #[cfg(feature = "dogleg")]
        {
            let _ = scale;
            // Dogleg vertices in the column-scaled step space (the same space
            // `fac.step` works in, so the trial update `x + step / d` and the
            // trust-region norm are consistent): the Gauss-Newton point from
            // the existing factor at lambda = 0, and the Cauchy point
            // `-alpha * g` minimising the GN quadratic model `||r + J s||^2`
            // along the scaled gradient `g = J_scaled^T r` (masked to the
            // free set when bounded; `fac` already encodes that set).
            match free.as_deref() {
                Some(free_idx) if free_idx.len() < n => {
                    dl_grad.fill(0.0);
                    for &j in free_idx {
                        dl_grad[j] = grad[j];
                    }
                }
                _ => dl_grad.copy_from(&grad),
            }
            fac.step_free(jsr, 0.0, free.as_deref(), &mut dl_gn);
            js.mul_to(&dl_grad, &mut dl_jd);
            let gnorm2 = dl_grad.norm_squared();
            let jgnorm2 = dl_jd.norm_squared();
            let alpha = if gnorm2 > 0.0 && jgnorm2 > 0.0 {
                gnorm2 / jgnorm2
            } else {
                0.0
            };
            dl_sd.copy_from(&dl_grad);
            dl_sd.scale_mut(-alpha);
            let initial = dl_sd.norm();
            let initial = if initial > 0.0 { initial } else { dl_gn.norm() };
            trust.initialize(initial);
        }
        #[cfg(feature = "sketch-trial")]
        #[allow(unused_assignments)]
        let mut accepted_sketch: Option<f64> = None;
        let (pred, sse_t) = loop {
            #[cfg(not(feature = "dogleg"))]
            let mut pred = if BOUNDED {
                fac.step_free(jsr, damping.lambda, free.as_deref(), &mut step)
            } else {
                fac.step(jsr, damping.lambda, &mut step)
            };
            #[cfg(feature = "dogleg")]
            let mut pred = {
                dogleg_step(&dl_sd, &dl_gn, trust.radius, &mut step);
                js.mul_to(&step, &mut dl_jd);
                -2.0 * r.dot(&dl_jd) - dl_jd.norm_squared()
            };
            if step.norm() <= xtol * (xtol + xs_norm) {
                #[cfg(feature = "lag-jac")]
                if use_lag {
                    lag_retry = true;
                    break (0.0, sse);
                }
                // Prototype sweep ANDERSON_RETRY_TINY: a tiny first step
                // right after an Anderson jump is evidence about damping
                // mismatch at the landing point, not convergence (lag-jac
                // retries exact the same way); retry once with fresh
                // damping before accepting the tiny-step exit.
                #[cfg(feature = "anderson")]
                if anderson_cfg.retry_tiny && anderson_just_accepted {
                    anderson_just_accepted = false;
                    #[cfg(not(feature = "dogleg"))]
                    {
                        damping.lambda = -1.0;
                        damping.initialize(o.tau, scale);
                    }
                    #[cfg(feature = "dogleg")]
                    {
                        trust.radius = 0.0;
                    }
                    continue;
                }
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
            // Valley guard, pre-evaluation mode (`dogleg`): a trial step
            // far larger than recent accepted steps shrinks the radius and
            // is recomputed without spending a residual evaluation (and
            // without the tracker recording the rejected point).
            #[cfg(feature = "dogleg")]
            if trust.valley_pre() && trust.valley_blocks(step.norm()) {
                if trust.shrink() {
                    return Ok(Status::Stalled);
                }
                continue;
            }
            // Row-sketch screening (`sketch-trial`, Full route only via
            // `SketchTrial`): evaluate the strided subset first and reject
            // without a full evaluation only under the conservative
            // `sketch_reject` predicate. A sketch reject takes exactly the
            // failed-trial path (damping growth / stalled). Anything that
            // passes the sketch is judged by the full residual below, and
            // only a full evaluation can accept — so acceptance semantics
            // (and `Tracker::record`, which lives in `Lsq::residual`) are
            // unchanged. The subset SSE of an accepted trial becomes the
            // paired baseline for the next iteration.
            #[cfg(feature = "sketch-trial")]
            let mut trial_sketch: Option<f64> = None;
            #[cfg(feature = "sketch-trial")]
            if let Some(cur_sub) = sketch_cur {
                if let Some((sub_t, m_sub)) = f.sketch_sse(&xt) {
                    use std::sync::atomic::Ordering;
                    trial_sketch = Some(sub_t);
                    if sketch_reject(sub_t, cur_sub, sse, m, m_sub) {
                        crate::problem::SKETCH_REJECTS.fetch_add(1, Ordering::Relaxed);
                        if crate::problem::SKETCH_VERIFY_REJECTS.load(Ordering::Relaxed) {
                            if let Some(full) = f.full_sse_unrecorded(&xt, &mut rt) {
                                if full.is_finite() && full < sse {
                                    crate::problem::SKETCH_FALSE_REJECTS
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                        #[cfg(not(feature = "dogleg"))]
                        if damping.exhausted(scale) {
                            return Ok(Status::Stalled);
                        }
                        #[cfg(feature = "dogleg")]
                        if trust.shrink() {
                            return Ok(Status::Stalled);
                        }
                        continue;
                    }
                }
            }
            let sse_t = f.residual(&xt, &mut rt)?;
            if sse_t.is_finite() && sse_t < sse {
                // Valley guard, post-evaluation mode (`dogleg`): the trial
                // improved but is far larger than recent accepted steps, so
                // shrink and recompute a smaller step instead of accepting
                // (the tracker has already recorded this trial; see
                // `constants`).
                #[cfg(feature = "dogleg")]
                if !trust.valley_pre() && trust.valley_blocks(step.norm()) {
                    if trust.shrink() {
                        return Ok(Status::Stalled);
                    }
                    continue;
                }
                let rho = if clipped && pred <= 0.0 {
                    0.0
                } else {
                    (sse - sse_t) / pred
                };
                #[cfg(not(feature = "dogleg"))]
                damping.accept(rho);
                #[cfg(feature = "dogleg")]
                trust.accept(rho, step.norm());
                #[cfg(feature = "lag-jac")]
                {
                    lag_rho = rho;
                }
                #[cfg(feature = "sketch-trial")]
                {
                    accepted_sketch = trial_sketch;
                }
                break (pred, sse_t);
            }
            #[cfg(not(feature = "dogleg"))]
            let exhausted = damping.exhausted(scale);
            #[cfg(feature = "dogleg")]
            let exhausted = trust.shrink();
            if exhausted {
                #[cfg(feature = "lag-jac")]
                if use_lag {
                    lag_retry = true;
                    break (0.0, sse);
                }
                return Ok(Status::Stalled);
            }
        };
        // accepted
        let small_f = sse - sse_t <= ftol * sse && pred <= ftol * sse;
        #[cfg(feature = "lag-jac")]
        if lag_retry {
            lag_force_exact = true;
            lag_retry = false;
            #[cfg(not(feature = "dogleg"))]
            {
                damping.lambda = -1.0;
            }
            #[cfg(feature = "dogleg")]
            {
                trust.radius = 0.0;
            }
            LAG_RETRIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        #[cfg(feature = "lag-jac")]
        {
            if use_lag {
                lag_age += 1;
            } else {
                lag_age = 0;
                lag_force_exact = false;
            }
            lag_rel_step = step.norm() / (xs_norm + xtol);
            if use_lag && small_f {
                lag_force_exact = true;
            }
            lag_fac = Some(fac);
        }
        std::mem::swap(&mut x, &mut xt);
        std::mem::swap(&mut r, &mut rt);
        sse = sse_t;
        f.accept();
        #[cfg(feature = "sketch-trial")]
        if let Some(s) = accepted_sketch {
            sketch_cur = Some(s);
        }
        f.tracker().steps += 1;
        progressed = true;
        // Anderson acceleration (`anderson` only): extrapolate the accepted
        // LM fixed-point sequence `(x_i, G(x_i))` held in the history (after
        // the swap above, `xt` is the pre-step iterate and `x` its image).
        // The proposal is judged by the exact LM rule (finite, strictly
        // smaller SSE at one extra residual evaluation); a rejected proposal
        // does not move `x`. Bounded runs never extrapolate (the candidate
        // could leave the box and the clipped map is not the smooth map the
        // least squares assumes). An accepted jump does not increment
        // `tracker.steps` (that counts LM steps; Anderson accepts are in
        // `ANDERSON_ACCEPTS` and every evaluation, accepted or not, is in
        // `nfev`).
        #[cfg(feature = "anderson")]
        if !BOUNDED && !small_f {
            anderson_just_accepted = false;
            // Prototype sweep ANDERSON_SPAN>1 stores pseudo-pairs
            // (x_t, x_{t+span}) of the span-step map instead of per-step
            // pairs, so history differences span macroscopic movement.
            let pushed = if anderson_cfg.span <= 1 {
                anderson_hist_x.push(xt.clone());
                anderson_hist_g.push(x.clone());
                true
            } else {
                if anderson_block_start.is_none() {
                    anderson_block_start = Some(xt.clone());
                }
                anderson_block_len += 1;
                if anderson_block_len >= anderson_cfg.span {
                    anderson_hist_x.push(anderson_block_start.take().expect("block start"));
                    anderson_hist_g.push(x.clone());
                    anderson_block_len = 0;
                    true
                } else {
                    false
                }
            };
            if anderson_hist_x.len() > anderson_cfg.k_max {
                anderson_hist_x.remove(0);
                anderson_hist_g.remove(0);
            }
            anderson_cooldown_left = anderson_cooldown_left.saturating_sub(1);
            anderson_since_attempt += 1;
            let eligible = pushed
                && anderson_cooldown_left == 0
                && f.tracker().steps >= anderson_cfg.min_steps
                && anderson_since_attempt >= anderson_cfg.every
                && anderson_hist_x.len() >= anderson_cfg.min_pairs;
            if eligible {
                match anderson_candidate(&anderson_hist_x, &anderson_hist_g, &d, &anderson_cfg) {
                    Some(cand) => {
                        anderson_since_attempt = 0;
                        ANDERSON_ATTEMPTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        xa.copy_from(&cand);
                        let sse_before = sse;
                        let sse_a = f.residual(&xa, &mut ra)?;
                        if sse_a.is_finite() && sse_a < sse {
                            // Damping follows the extrapolated step's own
                            // rho: its reduction predicted by the last scaled
                            // Jacobian `js` at the pre-step iterate (the model
                            // is only a damping heuristic; acceptance above
                            // was exact). Unusable prediction (pred <= 0 or
                            // non-finite) resets lambda/radius to restart
                            // damping where the jump landed; `keep` leaves
                            // the LM step's update untouched.
                            #[cfg(not(feature = "dogleg"))]
                            match anderson_cfg.lambda_mode {
                                AndersonLambda::Keep => {}
                                AndersonLambda::Reset => damping.lambda = -1.0,
                                AndersonLambda::Rho => {
                                    let jump = (&xa - &x).component_mul(&d);
                                    let jd = &js * &jump;
                                    let pred_extra = -2.0 * r.dot(&jd) - jd.norm_squared();
                                    if pred_extra > 0.0 && pred_extra.is_finite() {
                                        damping.accept((sse_before - sse_a) / pred_extra);
                                    } else {
                                        damping.lambda = -1.0;
                                    }
                                }
                            }
                            #[cfg(feature = "dogleg")]
                            match anderson_cfg.lambda_mode {
                                AndersonLambda::Keep => {}
                                AndersonLambda::Reset => trust.radius = 0.0,
                                AndersonLambda::Rho => {
                                    let jump = (&xa - &x).component_mul(&d);
                                    let jd = &js * &jump;
                                    let pred_extra = -2.0 * r.dot(&jd) - jd.norm_squared();
                                    if pred_extra > 0.0 && pred_extra.is_finite() {
                                        trust
                                            .accept((sse_before - sse_a) / pred_extra, jump.norm());
                                    } else {
                                        trust.radius = 0.0;
                                    }
                                }
                            }
                            std::mem::swap(&mut x, &mut xa);
                            std::mem::swap(&mut r, &mut ra);
                            sse = sse_a;
                            f.accept();
                            #[cfg(feature = "sketch-trial")]
                            {
                                sketch_cur = None;
                            }
                            #[cfg(feature = "lag-jac")]
                            {
                                lag_force_exact = true;
                            }
                            ANDERSON_ACCEPTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            // The extrapolated point breaks the LM-map
                            // sequence: pairs spanning it are invalid.
                            // (Prototype sweep ANDERSON_KEEP_HIST keeps them:
                            // each pair is a valid (x, G(x)) sample on its
                            // own, and immediate re-extrapolation is then
                            // possible without a rebuild window.)
                            if !anderson_cfg.keep_hist {
                                anderson_hist_x.clear();
                                anderson_hist_g.clear();
                            }
                            anderson_block_start = None;
                            anderson_block_len = 0;
                            anderson_reject_streak = 0;
                            anderson_just_accepted = true;
                        } else {
                            ANDERSON_REJECTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            // Restore trial state a rejected evaluation may
                            // have overwritten (VarPro's stored projection):
                            // re-evaluating the accepted iterate and accepting
                            // it is the identity on every solver.
                            f.trial_restore(&x, &mut ra)?;
                            anderson_reject_streak += 1;
                            if anderson_reject_streak >= anderson_cfg.max_rejects {
                                anderson_hist_x.clear();
                                anderson_hist_g.clear();
                                anderson_block_start = None;
                                anderson_block_len = 0;
                                anderson_reject_streak = 0;
                                anderson_cooldown_left = anderson_cfg.cooldown;
                            }
                        }
                    }
                    None => {
                        // The LS solve itself was the attempt's cost: pace
                        // further solves by EVERY from here too.
                        anderson_since_attempt = 0;
                        ANDERSON_SKIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        }
        if small_f && !use_lag {
            return Ok(Status::Converged);
        }
    }
}

fn scale_and_max_cosine(
    js: &mut DMatrix<f64>,
    d: &mut DVector<f64>,
    r: &DVector<f64>,
    sse: f64,
    (cnorm, grad): (&mut DVector<f64>, &mut DVector<f64>),
) -> Option<f64> {
    // MINPACK scaling: d_j = max over iterations of ‖J_j‖ (1 for zero columns)
    for (j, (mut column, scale)) in js.column_iter_mut().zip(d.iter_mut()).enumerate() {
        let mut norm = column.norm();
        if !norm.is_finite() {
            // Finite entries can still overflow when squared: rescale by the largest one.
            let big = column.amax();
            if !column.iter().all(|v| v.is_finite()) || big == 0.0 {
                return None;
            }
            norm = big * column.iter().map(|v| (v / big).powi(2)).sum::<f64>().sqrt();
        }
        *scale = (*scale).max(if norm > 0.0 { norm } else { 1.0 });
        column.unscale_mut(*scale);
        cnorm[j] = if norm > 0.0 { norm / *scale } else { 0.0 };
    }
    // gradient (cosine) test on the scaled problem, reusing the released norms
    let rn = sse.sqrt();
    js.tr_mul_to(r, grad);
    let max_cosine = (0..js.ncols())
        .map(|j| {
            if cnorm[j] > 0.0 {
                grad[j].abs() / (cnorm[j] * rn)
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max);
    Some(max_cosine)
}

#[cfg(not(feature = "dogleg"))]
struct Damping {
    lambda: f64,
    growth: f64,
    // Env-configurable sweep policy (`lm-damping` only; absent — and the
    // arithmetic below bit-identical — in the default build).
    #[cfg(feature = "lm-damping")]
    policy: LmDampPolicy,
    #[cfg(feature = "lm-damping")]
    rejects: usize,
    #[cfg(feature = "lm-damping")]
    nu: f64,
}

#[cfg(not(feature = "dogleg"))]
impl Default for Damping {
    fn default() -> Self {
        #[cfg(not(feature = "lm-damping"))]
        {
            Self {
                lambda: -1.0,
                growth: 2.0,
            }
        }
        #[cfg(feature = "lm-damping")]
        {
            Self {
                lambda: -1.0,
                growth: crate::constants::LMDAMP_GROWTH_START,
                policy: LmDampPolicy::from_env(),
                rejects: 0,
                nu: crate::constants::LMDAMP_GROWTH_START,
            }
        }
    }
}

#[cfg(not(feature = "dogleg"))]
impl Damping {
    #[cfg(all(feature = "lm-damping", test))]
    fn with_policy(policy: LmDampPolicy) -> Self {
        let nu = crate::constants::LMDAMP_GROWTH_START;
        Self {
            lambda: -1.0,
            growth: crate::constants::LMDAMP_GROWTH_START,
            policy,
            rejects: 0,
            nu,
        }
    }

    fn initialize(&mut self, tau: f64, smax: f64) {
        if self.lambda < 0.0 {
            #[cfg(feature = "lm-damping")]
            let tau = self.policy.tau_override.unwrap_or(tau);
            self.lambda = tau * smax * smax;
        }
    }

    fn accept(&mut self, rho: f64) {
        #[cfg(not(feature = "lm-damping"))]
        {
            self.lambda *= f64::max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0).powi(3));
            self.growth = 2.0;
        }
        #[cfg(feature = "lm-damping")]
        {
            let rejects = self.rejects;
            self.rejects = 0;
            self.nu = crate::constants::LMDAMP_GROWTH_START;
            if self.policy.reset_after > 0 && rejects >= self.policy.reset_after {
                // Accepted only after many rejections: discard the inflated
                // lambda; the sentinel makes `initialize` recompute
                // `tau * smax^2` from the next iteration's smax.
                self.lambda = -1.0;
                self.growth = crate::constants::LMDAMP_GROWTH_START;
                return;
            }
            match self.policy.accept {
                LmDampAccept::RhoCubic { floor } => {
                    self.lambda *= f64::max(floor, 1.0 - (2.0 * rho - 1.0).powi(3));
                }
                LmDampAccept::DivideBy(d) => {
                    self.lambda /= d;
                }
            }
            self.growth = crate::constants::LMDAMP_GROWTH_START;
        }
    }

    fn exhausted(&mut self, smax: f64) -> bool {
        #[cfg(not(feature = "lm-damping"))]
        {
            self.lambda *= self.growth;
            self.growth *= 2.0;
            !self.lambda.is_finite() || self.lambda > LAMBDA_CEIL * smax * smax
        }
        #[cfg(feature = "lm-damping")]
        {
            self.rejects += 1;
            match self.policy.reject {
                LmDampReject::Growth { cap } => {
                    self.lambda *= self.growth;
                    self.growth = (self.growth * 2.0).min(cap);
                }
                LmDampReject::Constant(mult) => {
                    self.lambda *= mult;
                }
                LmDampReject::Nielsen { cap } => {
                    self.lambda *= self.nu;
                    self.nu = (self.nu * 2.0).min(cap);
                }
            }
            !self.lambda.is_finite() || self.lambda > LAMBDA_CEIL * smax * smax
        }
    }
}

/// Dogleg radius-growth knobs (`dogleg` only): `constants` values with env
/// overrides for the round-3 A/B sweep (`DOGLEG_CAP_FACTOR`,
/// `DOGLEG_GROW_CONSEC`, `DOGLEG_GROW_FACTOR`, `DOGLEG_RHO_HIGH`,
/// `DOGLEG_RHO_LOW`, `DOGLEG_VALLEY_MULT`, `DOGLEG_VALLEY_N`,
/// `DOGLEG_VALLEY_MIN`, `DOGLEG_VALLEY_PRE`, `DOGLEG_TRACE`). Defaults are
/// exactly the constants (standard dogleg at the shipped constants).
#[cfg(feature = "dogleg")]
struct DoglegCfg {
    cap_factor: f64,
    grow_consec: usize,
    grow_factor: f64,
    rho_high: f64,
    rho_low: f64,
    valley_mult: f64,
    valley_window: usize,
    valley_min_hist: usize,
    valley_pre: bool,
    trace: bool,
}

#[cfg(feature = "dogleg")]
fn dogleg_env_f64(name: &str, def: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(def)
}

#[cfg(feature = "dogleg")]
fn dogleg_env_usize(name: &str, def: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(def)
}

#[cfg(feature = "dogleg")]
impl Default for DoglegCfg {
    fn default() -> Self {
        use crate::constants::*;
        Self {
            cap_factor: DOGLEG_CAP_FACTOR,
            grow_consec: DOGLEG_GROW_CONSEC,
            grow_factor: DOGLEG_GROW,
            rho_high: DOGLEG_RHO_HIGH,
            rho_low: DOGLEG_RHO_LOW,
            valley_mult: DOGLEG_VALLEY_MULT,
            valley_window: DOGLEG_VALLEY_WINDOW,
            valley_min_hist: DOGLEG_VALLEY_MIN_HIST,
            valley_pre: DOGLEG_VALLEY_PRE,
            trace: false,
        }
    }
}

#[cfg(feature = "dogleg")]
impl DoglegCfg {
    fn from_env() -> Self {
        let mut cfg = Self::default();
        cfg.cap_factor = dogleg_env_f64("DOGLEG_CAP_FACTOR", cfg.cap_factor);
        cfg.grow_consec = dogleg_env_usize("DOGLEG_GROW_CONSEC", cfg.grow_consec).clamp(1, 16);
        cfg.grow_factor = dogleg_env_f64("DOGLEG_GROW_FACTOR", cfg.grow_factor).max(1.0);
        cfg.rho_high = dogleg_env_f64("DOGLEG_RHO_HIGH", cfg.rho_high);
        cfg.rho_low = dogleg_env_f64("DOGLEG_RHO_LOW", cfg.rho_low);
        cfg.valley_mult = dogleg_env_f64("DOGLEG_VALLEY_MULT", cfg.valley_mult);
        cfg.valley_window = dogleg_env_usize("DOGLEG_VALLEY_N", cfg.valley_window).clamp(1, 16);
        cfg.valley_min_hist =
            dogleg_env_usize("DOGLEG_VALLEY_MIN", cfg.valley_min_hist).clamp(1, cfg.valley_window);
        cfg.valley_pre = std::env::var("DOGLEG_VALLEY_PRE").is_ok_and(|v| v != "0")
            || cfg.valley_pre && std::env::var("DOGLEG_VALLEY_PRE").is_err();
        cfg.trace = std::env::var("DOGLEG_TRACE").is_ok();
        cfg
    }
}

/// Trust-region radius for the dogleg path (`dogleg` only), in the
/// column-scaled step space. Persists across iterations like
/// `Damping::lambda`; `radius == 0` means uninitialised (initialised from
/// the first Cauchy-point norm, which also seeds the growth cap base
/// `delta0`). Standard rule: grow 2x when `rho > DOGLEG_RHO_HIGH` at the
/// boundary, halve on a poor accepted step, shrink 4x on a rejected trial.
#[cfg(feature = "dogleg")]
struct TrustRegion {
    radius: f64,
    delta0: f64,
    consec_good: usize,
    recent_steps: Vec<f64>,
    cfg: DoglegCfg,
}

#[cfg(feature = "dogleg")]
impl Default for TrustRegion {
    fn default() -> Self {
        Self {
            radius: 0.0,
            delta0: 0.0,
            consec_good: 0,
            recent_steps: Vec::new(),
            cfg: DoglegCfg::default(),
        }
    }
}

#[cfg(feature = "dogleg")]
impl TrustRegion {
    fn with_cfg(cfg: DoglegCfg) -> Self {
        Self {
            cfg,
            ..Self::default()
        }
    }

    fn initialize(&mut self, initial: f64) {
        if !(self.radius > 0.0 && self.radius.is_finite()) {
            self.radius = if initial > 0.0 && initial.is_finite() {
                initial
            } else {
                1.0
            };
            self.delta0 = self.radius;
            self.consec_good = 0;
            self.recent_steps.clear();
        }
    }

    fn valley_pre(&self) -> bool {
        self.cfg.valley_pre
    }

    /// Median of the recent accepted scaled step norms, if enough exist.
    fn recent_median(&self) -> Option<f64> {
        if self.recent_steps.len() < self.cfg.valley_min_hist || self.recent_steps.is_empty() {
            return None;
        }
        let mut v = self.recent_steps.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Some(v[v.len() / 2])
    }

    /// Valley guard: true when the guard is on and `step_norm` exceeds
    /// `valley_mult` times the median recent accepted step norm.
    fn valley_blocks(&self, step_norm: f64) -> bool {
        if self.cfg.valley_mult.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
            || !step_norm.is_finite()
        {
            return false;
        }
        match self.recent_median() {
            Some(med) if med > 0.0 && med.is_finite() => {
                let blocked = step_norm > self.cfg.valley_mult * med;
                if blocked && self.cfg.trace {
                    eprintln!(
                        "[dogleg] valley-block step={step_norm:.6e} median={med:.6e} mult={:.3} hist={:?}",
                        self.cfg.valley_mult, self.recent_steps
                    );
                }
                blocked
            }
            _ => false,
        }
    }

    fn accept(&mut self, rho: f64, step_norm: f64) {
        let before = self.radius;
        if self.cfg.valley_mult > 0.0 || self.cfg.trace {
            self.recent_steps.push(step_norm);
            while self.recent_steps.len() > self.cfg.valley_window {
                self.recent_steps.remove(0);
            }
        }
        if rho > self.cfg.rho_high && step_norm >= 0.9 * self.radius {
            self.consec_good += 1;
            if self.consec_good >= self.cfg.grow_consec {
                let cap = if self.delta0 > 0.0 && self.delta0.is_finite() {
                    (self.delta0 * self.cfg.cap_factor).min(crate::constants::DOGLEG_RADIUS_MAX)
                } else {
                    crate::constants::DOGLEG_RADIUS_MAX
                };
                self.radius = (self.radius * self.cfg.grow_factor).min(cap);
                self.consec_good = 0;
            }
        } else {
            self.consec_good = 0;
            if rho < self.cfg.rho_low {
                self.radius *= 0.5;
            }
        }
        if self.cfg.trace {
            eprintln!(
                "[dogleg] accept rho={rho:.4} step={step_norm:.6e} radius {before:.6e}->{:.6e} consec={} delta0={:.6e} med={:?}",
                self.radius,
                self.consec_good,
                self.delta0,
                self.recent_median()
            );
        }
    }

    /// Shrink after a rejected trial; returns true only when the radius
    /// underflowed or went non-finite. A merely collapsed radius is left to
    /// the loop's tiny-step convergence check on the next trial (see the
    /// constant docs): dogleg steps never exceed the radius, so repeated
    /// shrinking reaches that check in O(log) trials.
    fn shrink(&mut self) -> bool {
        let before = self.radius;
        self.consec_good = 0;
        self.radius *= crate::constants::DOGLEG_SHRINK;
        if self.cfg.trace {
            eprintln!("[dogleg] shrink radius {before:.6e}->{:.6e}", self.radius);
        }
        !(self.radius.is_finite() && self.radius > 0.0)
    }
}

/// Powell's dogleg path from the Cauchy point `sd` to the Gauss-Newton
/// point `gn`, truncated at `||step|| = radius` (`dogleg` only): the GN
/// point when it lies inside the radius, the scaled steepest-descent
/// boundary point when the Cauchy point lies outside it, otherwise the
/// point where the segment `sd -> gn` crosses the trust boundary.
#[cfg(feature = "dogleg")]
fn dogleg_step(sd: &DVector<f64>, gn: &DVector<f64>, radius: f64, out: &mut DVector<f64>) {
    if gn.norm() <= radius {
        out.copy_from(gn);
        return;
    }
    let sd_norm = sd.norm();
    if sd_norm >= radius && sd_norm > 0.0 {
        out.copy_from(sd);
        out.scale_mut(radius / sd_norm);
        return;
    }
    // ||sd + tau (gn - sd)||^2 = radius^2: a tau^2 + b tau + c = 0 with
    // c < 0 in this branch, so the larger root is the crossing in [0, 1].
    // `out` temporarily holds `gn - sd`.
    let (mut a, mut b) = (0.0f64, 0.0f64);
    for i in 0..out.len() {
        let diff = gn[i] - sd[i];
        out[i] = diff;
        a += diff * diff;
        b += 2.0 * sd[i] * diff;
    }
    if a <= 0.0 {
        out.copy_from(sd);
        return;
    }
    let c = sd_norm * sd_norm - radius * radius;
    let disc = (b * b - 4.0 * a * c).max(0.0);
    let tau = ((-b + disc.sqrt()) / (2.0 * a)).clamp(0.0, 1.0);
    for i in 0..out.len() {
        out[i] = sd[i] + tau * out[i];
    }
}

/// Optional row-sketch screening hook for `Lsq` solvers (`sketch-trial`).
///
/// The proper production shape would be a defaulted method on `Lsq` in
/// `solvers/mod.rs`; this prototype is confined to `core.rs`, so the hook is
/// a separate trait that `core::solve` requires as a bound, implemented for
/// the two in-crate solvers below. Defaults return `None` (no screening),
/// which is the VarPro behaviour: there each residual evaluation also
/// re-solves the linear block on the full Φ, so a row subset is a different
/// (projected) estimator and is deliberately out of scope for v1.
pub trait SketchTrial {
    /// Subset SSE at `x` and the subset row count, or `None` if screening is
    /// unavailable for this solver/problem. Must never be recorded as a loss.
    fn sketch_sse(&mut self, _x: &DVector<f64>) -> Option<(f64, usize)> {
        None
    }

    /// Full SSE at `x` written into `r`, without `Tracker` timing/recording.
    /// Used only by the sketch verification counter (`SKETCH_VERIFY_REJECTS`).
    fn full_sse_unrecorded(&mut self, _x: &DVector<f64>, _r: &mut DVector<f64>) -> Option<f64> {
        None
    }

    /// Undo the trial state of a rejected Anderson evaluation (`anderson`
    /// only): restoring the accepted iterate is the identity for solvers
    /// without pending-trial state (the default), while VarPro overrides it
    /// to re-evaluate at `x` and accept, because a rejected evaluation
    /// overwrites the stored projection its Jacobian reads.
    #[cfg(feature = "anderson")]
    fn trial_restore(
        &mut self,
        _x: &DVector<f64>,
        _r: &mut DVector<f64>,
    ) -> crate::tracker::Res<f64> {
        Ok(0.0)
    }
}

impl SketchTrial for super::full::FullLsq<'_> {
    fn sketch_sse(&mut self, _x: &DVector<f64>) -> Option<(f64, usize)> {
        #[cfg(feature = "sketch-trial")]
        return self.prob.sketch_sse(_x.as_slice());
        #[cfg(not(feature = "sketch-trial"))]
        return None;
        #[allow(unreachable_code)]
        None
    }

    fn full_sse_unrecorded(&mut self, _x: &DVector<f64>, _r: &mut DVector<f64>) -> Option<f64> {
        #[cfg(feature = "sketch-trial")]
        return Some(self.prob.residual(_x.as_slice(), _r.as_mut_slice()));
        #[cfg(not(feature = "sketch-trial"))]
        return None;
        #[allow(unreachable_code)]
        None
    }
}

/// VarPro: no screening in v1 (see the trait docs); defaults apply, except
/// the Anderson trial restore, which must refresh the stored projection.
impl SketchTrial for super::varpro::VarPro<'_> {
    #[cfg(feature = "anderson")]
    fn trial_restore(
        &mut self,
        x: &DVector<f64>,
        r: &mut DVector<f64>,
    ) -> crate::tracker::Res<f64> {
        let sse = Lsq::residual(self, x, r)?;
        self.accept();
        Ok(sse)
    }
}

/// Conservative sketch-reject predicate (`sketch-trial`). A trial is rejected
/// without a full evaluation only if both hold:
///
/// * the scaled subset estimate `sub_t · m/m_sub` exceeds the current full
///   SSE by more than the margin factor `1 + SKETCH_MARGIN` (2x); and
/// * the trial is worse than the current iterate on the *same* rows
///   (`sub_t > sub_cur`), which cancels subset-specific scale (e.g. the
///   strided rows systematically carrying larger residuals).
///
/// A non-finite subset SSE always rejects: the offending row is in the full
/// SSE too, so the full trial could not have been accepted either. Anything
/// else falls through to the exact full evaluation.
#[cfg(feature = "sketch-trial")]
fn sketch_reject(sub_t: f64, sub_cur: f64, sse_cur: f64, m: usize, m_sub: usize) -> bool {
    if !sub_t.is_finite() {
        return true;
    }
    if !(sub_cur.is_finite() && sub_cur > 0.0 && sse_cur > 0.0 && m_sub > 0) {
        return false;
    }
    let scaled = sub_t * (m as f64 / m_sub as f64);
    scaled > sse_cur * (1.0 + crate::constants::SKETCH_MARGIN) && sub_t > sub_cur
}

// Imported here, after all production code, so that adding it moves no production line:
// panic locations, and so the build hash, stay unchanged.
#[cfg_attr(feature = "dogleg", allow(unused_imports))]
use crate::constants::{FTOL, GTOL, LAMBDA_CEIL, LOSS_FLOOR, TAU, XTOL};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracker::{Res, Tracker};

    // One variable, one residual r(x) = x, so x0 = 2 gives r = 2, J = 1 and SSE = 4.
    // The scaled Jacobian is 1, its singular value is 1, and the first damping is
    // lambda = tau * 1^2 = 1e-3, so the damped step is -2 / (1 + 1e-3) and the
    // accepted iterate is x1 = 2 - 2 / 1.001 = 2 / 1001 with loss x1^2.
    struct Stub {
        tr: Tracker,
        fail_at: Option<usize>,
        bad_matrix: bool,
        nonfinite_initial: bool,
        jac_calls: usize,
    }

    impl Lsq for Stub {
        fn dims(&self) -> (usize, usize) {
            (1, 1)
        }

        fn tracker(&mut self) -> &mut Tracker {
            &mut self.tr
        }

        fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
            r[0] = x[0];
            let nonfinite_initial = self.nonfinite_initial;
            let sse = self.tr.timed(|| {
                if nonfinite_initial {
                    f64::INFINITY
                } else {
                    x[0] * x[0]
                }
            })?;
            self.tr.record(x.as_slice(), sse);
            Ok(sse)
        }

        fn jacobian(&mut self, _x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
            self.tr.check()?;
            self.jac_calls += 1;
            if self.fail_at == Some(self.jac_calls) {
                if self.bad_matrix {
                    j[(0, 0)] = f64::INFINITY;
                    return Ok(true);
                }
                return Ok(false);
            }
            j[(0, 0)] = 1.0;
            Ok(true)
        }
    }

    // No screening for the stub: the trait defaults apply.
    impl SketchTrial for Stub {}

    fn run_stub(
        fail_at: Option<usize>,
        bad_matrix: bool,
        nonfinite_initial: bool,
    ) -> (Status, Stub) {
        let mut stub = Stub {
            tr: Tracker::new(1000.0, 1.0),
            fail_at,
            bad_matrix,
            nonfinite_initial,
            jac_calls: 0,
        };
        let status = solve(&mut stub, &DVector::from_element(1, 2.0), &Opts::default());
        (status, stub)
    }

    fn assert_before_progress(status: &Status, stub: &Stub) {
        assert_eq!(*status, Status::Failure("non-finite Jacobian".into()));
        assert_eq!(stub.tr.steps, 0);
        assert_eq!(stub.tr.n_nonfinite, 1);
        assert_eq!(stub.tr.best_theta, Some(vec![2.0]));
        assert_eq!(stub.tr.best_loss, 4.0);
    }

    // LM-specific: the first damped step lands at 2/1001, so a Jacobian
    // failure on the second call stalls after one step. Under `dogleg` the
    // first step is the full GN step to the exact solution instead (see
    // `dogleg_takes_the_full_gn_step_on_the_linear_stub`), so these
    // expectations are gated out there rather than weakened.
    #[cfg(not(feature = "dogleg"))]
    fn assert_after_progress(status: &Status, stub: &Stub) {
        assert_eq!(*status, Status::Stalled);
        assert_eq!(stub.tr.steps, 1);
        assert_eq!(stub.tr.n_nonfinite, 1);
        let want = 2.0 / 1001.0;
        let theta = stub
            .tr
            .best_theta
            .as_ref()
            .expect("the accepted step recorded a best point");
        assert_eq!(theta.len(), 1);
        assert!(
            (theta[0] - want).abs() < 1e-12,
            "best theta {} != {want}",
            theta[0]
        );
        assert!(
            (stub.tr.best_loss - want * want).abs() < 1e-15,
            "best loss {} != {}",
            stub.tr.best_loss,
            want * want
        );
    }

    #[test]
    fn jacobian_false_before_first_step_is_failure() {
        let (status, stub) = run_stub(Some(1), false, false);
        assert_before_progress(&status, &stub);
    }

    #[cfg(not(feature = "dogleg"))]
    #[test]
    fn jacobian_false_after_first_step_is_stalled() {
        let (status, stub) = run_stub(Some(2), false, false);
        assert_after_progress(&status, &stub);
    }

    #[test]
    fn nonfinite_jacobian_entries_before_first_step_is_failure() {
        let (status, stub) = run_stub(Some(1), true, false);
        assert_before_progress(&status, &stub);
    }

    #[cfg(not(feature = "dogleg"))]
    #[test]
    fn nonfinite_jacobian_entries_after_first_step_is_stalled() {
        let (status, stub) = run_stub(Some(2), true, false);
        assert_after_progress(&status, &stub);
    }

    #[cfg(feature = "dogleg")]
    #[test]
    fn dogleg_takes_the_full_gn_step_on_the_linear_stub() {
        // r(x) = x at x0 = 2: J = 1, g = 2, the Cauchy point and the GN
        // point coincide at -2, and the initial radius (the Cauchy norm)
        // admits the full GN step, landing exactly on the solution in one
        // step where LM's first damped step lands at 2/1001.
        let (status, stub) = run_stub(None, false, false);
        assert_eq!(status, Status::Converged);
        assert_eq!(stub.tr.steps, 1);
        assert_eq!(stub.tr.best_theta, Some(vec![0.0]));
        assert_eq!(stub.tr.best_loss, 0.0);
    }

    #[test]
    fn nonfinite_initial_residual_stays_failure() {
        let (status, stub) = run_stub(None, false, true);
        assert_eq!(
            status,
            Status::Failure("non-finite initial residual".into())
        );
        assert_eq!(stub.tr.steps, 0);
        assert_eq!(stub.tr.n_nonfinite, 1);
        assert_eq!(stub.tr.best_theta, None);
    }

    #[cfg(feature = "sketch-trial")]
    #[test]
    fn sketch_reject_needs_scaled_and_paired_worse_beyond_margin() {
        // m = 4000, m_sub = 1000 (q = 4); current full SSE 100, subset 25.
        let (m, m_sub, cur, sub_cur) = (4000, 1000, 100.0, 25.0);
        // scaled estimate 300 (> 2x current) and paired worse (75 > 25): reject.
        assert!(sketch_reject(75.0, sub_cur, cur, m, m_sub));
        // scaled estimate 150 (1.5x, inside the margin): keep, full eval decides.
        assert!(!sketch_reject(37.5, sub_cur, cur, m, m_sub));
        // scaled estimate passes but the trial is better on the same rows
        // (subset rows carry systematically larger residuals): keep.
        assert!(!sketch_reject(60.0, 80.0, cur, m, m_sub));
        // Non-finite subset SSE: the bad row is in the full sum too, reject.
        assert!(sketch_reject(f64::INFINITY, sub_cur, cur, m, m_sub));
        assert!(sketch_reject(f64::NAN, sub_cur, cur, m, m_sub));
        // Degenerate baselines never reject on ratio grounds.
        assert!(!sketch_reject(1e30, 0.0, cur, m, m_sub));
        assert!(!sketch_reject(1e30, sub_cur, 0.0, m, m_sub));
    }

    #[cfg(any(feature = "lag-jac", feature = "dogleg", feature = "anderson"))]
    struct ExpStub {
        tr: Tracker,
        ts: Vec<f64>,
        ys: Vec<f64>,
        jac_calls: usize,
    }

    #[cfg(any(feature = "lag-jac", feature = "dogleg", feature = "anderson"))]
    impl Lsq for ExpStub {
        fn dims(&self) -> (usize, usize) {
            (2, self.ts.len())
        }
        fn tracker(&mut self) -> &mut Tracker {
            &mut self.tr
        }
        fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
            for (i, &t) in self.ts.iter().enumerate() {
                let e = (-x[1] * t).exp();
                r[i] = x[0] * e - self.ys[i];
            }
            let raw = r.norm_squared();
            let sse = self.tr.timed(|| raw)?;
            self.tr.record(x.as_slice(), sse);
            Ok(sse)
        }
        fn jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
            self.tr.check()?;
            self.jac_calls += 1;
            for (i, &t) in self.ts.iter().enumerate() {
                let e = (-x[1] * t).exp();
                j[(i, 0)] = e;
                j[(i, 1)] = -x[0] * t * e;
            }
            Ok(true)
        }
    }

    #[cfg(any(feature = "lag-jac", feature = "dogleg", feature = "anderson"))]
    impl SketchTrial for ExpStub {}

    #[cfg(feature = "lag-jac")]
    #[test]
    fn lagged_exp_fit_matches_truth_with_fewer_jacobians() {
        let truth = [1.3f64, 0.7f64];
        let ts: Vec<f64> = (0..60).map(|i| 3.0 * i as f64 / 59.0).collect();
        let ys: Vec<f64> = ts
            .iter()
            .map(|&t| truth[0] * (-truth[1] * t).exp())
            .collect();
        let mut stub = ExpStub {
            tr: Tracker::new(1000.0, 1.0),
            ts,
            ys,
            jac_calls: 0,
        };
        let status = solve(
            &mut stub,
            &DVector::from_vec(vec![1.0, 1.1]),
            &Opts::default(),
        );
        assert_eq!(status, Status::Converged, "jac_calls={}", stub.jac_calls);
        assert!(
            stub.tr.best_loss <= 1e-20,
            "best loss {} above 1e-20",
            stub.tr.best_loss
        );
        let theta = stub.tr.best_theta.expect("a best point was recorded");
        assert!(
            (theta[0] - truth[0]).abs() <= 1e-6 && (theta[1] - truth[1]).abs() <= 1e-6,
            "theta {theta:?} != truth {truth:?}"
        );
        assert!(
            stub.jac_calls < stub.tr.steps + 1,
            "lagging saved no jacobian: calls={} steps={}",
            stub.jac_calls,
            stub.tr.steps
        );
    }

    #[cfg(feature = "dogleg")]
    #[test]
    fn dogleg_exp_fit_converges_to_the_lm_loss() {
        // Same exponential fit as the lag-jac test above: LM (and lag-jac)
        // reach best loss <= 1e-20 at the truth; the dogleg trust region
        // must reach the same loss (same ftol/xtol stopping rules) with a
        // fresh Jacobian per iteration (no lagging under this feature).
        let truth = [1.3f64, 0.7f64];
        let ts: Vec<f64> = (0..60).map(|i| 3.0 * i as f64 / 59.0).collect();
        let ys: Vec<f64> = ts
            .iter()
            .map(|&t| truth[0] * (-truth[1] * t).exp())
            .collect();
        let mut stub = ExpStub {
            tr: Tracker::new(1000.0, 1.0),
            ts,
            ys,
            jac_calls: 0,
        };
        let status = solve(
            &mut stub,
            &DVector::from_vec(vec![1.0, 1.1]),
            &Opts::default(),
        );
        assert_eq!(status, Status::Converged, "jac_calls={}", stub.jac_calls);
        assert!(
            stub.tr.best_loss <= 1e-20,
            "best loss {} above 1e-20",
            stub.tr.best_loss
        );
        let theta = stub.tr.best_theta.expect("a best point was recorded");
        assert!(
            (theta[0] - truth[0]).abs() <= 1e-6 && (theta[1] - truth[1]).abs() <= 1e-6,
            "theta {theta:?} != truth {truth:?}"
        );
        // Without lagging, dogleg evaluates a fresh Jacobian per iteration.
        #[cfg(not(feature = "lag-jac"))]
        assert!(
            stub.jac_calls >= stub.tr.steps,
            "dogleg evaluated fewer jacobians than steps: calls={} steps={}",
            stub.jac_calls,
            stub.tr.steps
        );
    }

    #[cfg(feature = "dogleg")]
    #[test]
    fn dogleg_radius_growth_is_capped_at_the_default_factor() {
        // Default policy: radius may grow (2x per qualifying step) but
        // never past DOGLEG_CAP_FACTOR * Delta0 (Delta0 = first radius).
        let mut trust = TrustRegion::default();
        trust.initialize(2.0);
        assert_eq!(trust.delta0, 2.0);
        trust.accept(0.9, 2.0);
        assert_eq!(trust.radius, 4.0);
        trust.accept(0.9, 4.0);
        assert_eq!(trust.radius, 2.0 * crate::constants::DOGLEG_CAP_FACTOR);
        trust.accept(0.9, trust.radius);
        assert_eq!(trust.radius, 2.0 * crate::constants::DOGLEG_CAP_FACTOR);
    }

    #[cfg(feature = "dogleg")]
    #[test]
    fn dogleg_growth_needs_consecutive_good_boundary_steps() {
        let cfg = DoglegCfg {
            grow_consec: 2,
            ..DoglegCfg::default()
        };
        let mut trust = TrustRegion::with_cfg(cfg);
        trust.initialize(1.0);
        trust.accept(0.9, 1.0);
        assert_eq!(trust.radius, 1.0, "one good step must not grow yet");
        trust.accept(0.9, 1.0);
        assert_eq!(trust.radius, 2.0, "second consecutive good step grows");
        // A non-boundary (or poor-rho) accepted step breaks the streak.
        trust.accept(0.9, 2.0);
        assert_eq!(trust.consec_good, 1);
        trust.accept(0.5, 2.0);
        assert_eq!(trust.consec_good, 0);
        assert_eq!(trust.radius, 2.0);
        // A rejected-trial shrink also breaks the streak.
        trust.accept(0.9, 2.0);
        assert_eq!(trust.consec_good, 1);
        assert!(!trust.shrink());
        assert_eq!(trust.consec_good, 0);
        assert_eq!(trust.radius, 0.5);
    }

    #[cfg(feature = "dogleg")]
    #[test]
    fn dogleg_valley_guard_uses_the_median_recent_step() {
        let cfg = DoglegCfg {
            valley_mult: 4.0,
            valley_window: 5,
            valley_min_hist: 3,
            ..DoglegCfg::default()
        };
        let mut trust = TrustRegion::with_cfg(cfg);
        trust.initialize(1.0);
        // Below the minimum history the guard never blocks.
        trust.accept(0.5, 1.0);
        trust.accept(0.5, 1.0);
        assert!(!trust.valley_blocks(100.0));
        trust.accept(0.5, 1.0);
        assert_eq!(trust.recent_median(), Some(1.0));
        assert!(!trust.valley_blocks(4.0));
        assert!(trust.valley_blocks(4.01));
        // Guard off by default.
        let mut plain = TrustRegion::default();
        plain.initialize(1.0);
        for _ in 0..3 {
            plain.accept(0.5, 1.0);
        }
        assert!(!plain.valley_blocks(1e9));
    }

    #[cfg(feature = "phase-stop")]
    #[test]
    fn phase_stop_halts_at_the_phase_floor() {
        let (status, stub) = run_stub(None, false, false);
        assert_eq!(status, Status::Converged);
        assert!(
            stub.tr.best_loss <= crate::constants::PHASE_LOSS_FLOOR,
            "best loss {} above phase floor",
            stub.tr.best_loss
        );
        let theta = stub.tr.best_theta.expect("a best point was recorded");
        assert!(theta[0].abs() <= 1e-8, "theta {theta:?} not at the floor");
    }

    #[cfg(feature = "anderson")]
    #[test]
    fn anderson_extrapolation_is_exact_on_an_affine_map() {
        // G(x) = x* + Q (x - x*) is the local model of a crawl: Anderson
        // with enough pairs minimises ||sum alpha_i (G(x_i) - x_i)|| at zero,
        // and every zero-residual alpha mixture gives sum alpha_i G(x_i) =
        // x* exactly. Scalar rate 0.99 (alphas of order 100) and a 2-D
        // diagonal map with rates 0.9/0.5.
        let cfg = AndersonCfg::from_env();
        for q in [0.9f64, 0.99] {
            let (mut xs, mut gs) = (Vec::new(), Vec::new());
            for i in 0..4 {
                xs.push(DVector::from_vec(vec![2.0 * q.powi(i)]));
                gs.push(DVector::from_vec(vec![2.0 * q.powi(i + 1)]));
            }
            let cand = anderson_candidate(&xs, &gs, &DVector::from_vec(vec![1.0]), &cfg)
                .expect("geometric history extrapolates");
            assert!(cand[0].abs() <= 1e-9, "q={q}: candidate {cand:?} != 0");
        }
        let star = [1.0f64, -2.0];
        let rates = [0.9f64, 0.5];
        let (mut xs, mut gs) = (Vec::new(), Vec::new());
        for i in 0..5 {
            xs.push(DVector::from_vec(vec![
                star[0] + 3.0 * rates[0].powi(i),
                star[1] - 1.0 * rates[1].powi(i),
            ]));
            gs.push(DVector::from_vec(vec![
                star[0] + 3.0 * rates[0].powi(i + 1),
                star[1] - 1.0 * rates[1].powi(i + 1),
            ]));
        }
        let cand = anderson_candidate(&xs, &gs, &DVector::from_vec(vec![1.0, 1.0]), &cfg)
            .expect("2-D affine history extrapolates");
        assert!(
            (cand[0] - star[0]).abs() <= 1e-8 && (cand[1] - star[1]).abs() <= 1e-8,
            "candidate {cand:?} != {star:?}"
        );
    }

    #[cfg(feature = "anderson")]
    #[test]
    fn anderson_exp_fit_matches_the_lm_loss_without_oscillation() {
        // Same exponential fit as the lag-jac/dogleg tests: plain LM reaches
        // best loss <= 1e-20 at the truth. With Anderson active the fit must
        // reach the same loss (same ftol/xtol rules, acceptance always on
        // true residuals, so the loss sequence cannot oscillate) at the
        // truth, in a bounded number of LM steps. (This fit converges in
        // 7 LM steps, below the MIN_STEPS gate, so it checks the untouched
        // path; the Rosenbrock test below exercises triggered Anderson.)
        let truth = [1.3f64, 0.7f64];
        let ts: Vec<f64> = (0..60).map(|i| 3.0 * i as f64 / 59.0).collect();
        let ys: Vec<f64> = ts
            .iter()
            .map(|&t| truth[0] * (-truth[1] * t).exp())
            .collect();
        let mut stub = ExpStub {
            tr: Tracker::new(1000.0, 1.0),
            ts,
            ys,
            jac_calls: 0,
        };
        let status = solve(
            &mut stub,
            &DVector::from_vec(vec![1.0, 1.1]),
            &Opts::default(),
        );
        assert_eq!(status, Status::Converged, "jac_calls={}", stub.jac_calls);
        assert!(
            stub.tr.best_loss <= 1e-20,
            "best loss {} above 1e-20",
            stub.tr.best_loss
        );
        let theta = stub.tr.best_theta.expect("a best point was recorded");
        assert!(
            (theta[0] - truth[0]).abs() <= 1e-6 && (theta[1] - truth[1]).abs() <= 1e-6,
            "theta {theta:?} != truth {truth:?}"
        );
        assert!(
            stub.tr.steps <= 200,
            "fit did not settle: steps={} jac_calls={}",
            stub.tr.steps,
            stub.jac_calls
        );
    }

    // Rosenbrock residuals [1 - x, 10 (y - x^2)]: the curved-valley crawl
    // LM is known for, used here to exercise Anderson end-to-end (the exp
    // fit above converges in 7 LM steps, below the MIN_STEPS gate).
    #[cfg(feature = "anderson")]
    struct RosenbrockStub {
        tr: Tracker,
        jac_calls: usize,
    }

    #[cfg(feature = "anderson")]
    impl Lsq for RosenbrockStub {
        fn dims(&self) -> (usize, usize) {
            (2, 2)
        }
        fn tracker(&mut self) -> &mut Tracker {
            &mut self.tr
        }
        fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
            r[0] = 1.0 - x[0];
            r[1] = 10.0 * (x[1] - x[0] * x[0]);
            let raw = r.norm_squared();
            let sse = self.tr.timed(|| raw)?;
            self.tr.record(x.as_slice(), sse);
            Ok(sse)
        }
        fn jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
            self.tr.check()?;
            self.jac_calls += 1;
            j[(0, 0)] = -1.0;
            j[(0, 1)] = 0.0;
            j[(1, 0)] = -20.0 * x[0];
            j[(1, 1)] = 10.0;
            Ok(true)
        }
    }

    #[cfg(feature = "anderson")]
    impl SketchTrial for RosenbrockStub {}

    #[cfg(feature = "anderson")]
    #[test]
    fn anderson_rosenbrock_valley_fit_converges_without_oscillation() {
        let mut stub = RosenbrockStub {
            tr: Tracker::new(1000.0, 1.0),
            jac_calls: 0,
        };
        let status = solve(
            &mut stub,
            &DVector::from_vec(vec![-1.2, 1.0]),
            &Opts::default(),
        );
        assert_eq!(status, Status::Converged, "jac_calls={}", stub.jac_calls);
        assert!(
            stub.tr.best_loss <= 1e-18,
            "best loss {} above 1e-18",
            stub.tr.best_loss
        );
        let theta = stub.tr.best_theta.expect("a best point was recorded");
        assert!(
            (theta[0] - 1.0).abs() <= 1e-6 && (theta[1] - 1.0).abs() <= 1e-6,
            "theta {theta:?} != (1, 1)"
        );
        assert!(
            stub.tr.steps <= 200,
            "fit did not settle: steps={} jac_calls={}",
            stub.tr.steps,
            stub.jac_calls
        );
    }

    #[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
    #[test]
    fn lmdamp_baseline_matches_the_shipped_schedule() {
        let mut d = Damping::with_policy(LmDampPolicy::default());
        d.initialize(1e-3, 10.0);
        assert_eq!(d.lambda, 1e-3 * 100.0);
        d.accept(1.0);
        assert!((d.lambda - 0.1 / 3.0).abs() < 1e-15, "lambda={}", d.lambda);
        assert_eq!(d.growth, 2.0);
        let before = d.lambda;
        assert!(!d.exhausted(10.0));
        assert_eq!(d.lambda, before * 2.0);
        assert!(!d.exhausted(10.0));
        assert_eq!(d.lambda, before * 2.0 * 4.0);
        assert!(!d.exhausted(10.0));
        assert_eq!(d.lambda, before * 2.0 * 4.0 * 8.0);
    }

    #[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
    #[test]
    fn lmdamp_marquardt_ten_divides_on_accept_and_multiplies_on_reject() {
        let policy = LmDampPolicy::from_preset("marquardt10");
        assert_eq!(policy.accept, LmDampAccept::DivideBy(10.0));
        assert_eq!(policy.reject, LmDampReject::Constant(10.0));
        let mut d = Damping::with_policy(policy);
        d.lambda = 10.0;
        d.accept(0.2);
        assert_eq!(d.lambda, 1.0);
        assert!(!d.exhausted(10.0));
        assert_eq!(d.lambda, 10.0);
    }

    #[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
    #[test]
    fn lmdamp_nielsen_nu_is_capped_at_2_to_the_10() {
        let mut d = Damping::with_policy(LmDampPolicy::from_preset("nielsen"));
        d.lambda = 1.0;
        for _ in 0..12 {
            assert!(!d.exhausted(1e9));
        }
        assert_eq!(d.nu, crate::constants::LMDAMP_NU_CAP);
        d.accept(1.0);
        assert_eq!(d.nu, crate::constants::LMDAMP_GROWTH_START);
    }

    #[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
    #[test]
    fn lmdamp_growthcap4_caps_the_reject_growth_sequence() {
        let mut d = Damping::with_policy(LmDampPolicy::from_preset("growthcap4"));
        d.lambda = 1.0;
        for want in [2.0f64, 8.0, 32.0, 128.0] {
            assert!(!d.exhausted(1e9));
            assert_eq!(d.lambda, want);
        }
    }

    #[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
    #[test]
    fn lmdamp_shrink_floor_01_shrinks_to_a_tenth_at_rho_one() {
        let policy = LmDampPolicy::from_preset("shrink01+growthcap4");
        assert_eq!(
            policy.accept,
            LmDampAccept::RhoCubic {
                floor: crate::constants::LMDAMP_SHRINK_FLOOR_LOOSE
            }
        );
        assert_eq!(policy.reject, LmDampReject::Growth { cap: 4.0 });
        let mut d = Damping::with_policy(policy);
        d.lambda = 1.0;
        d.accept(1.0);
        assert_eq!(d.lambda, 0.1);
    }

    #[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
    #[test]
    fn lmdamp_tau_override_replaces_the_initial_damping() {
        let mut d = Damping::with_policy(LmDampPolicy::from_preset("tau1e-6"));
        d.initialize(1e-3, 10.0);
        assert_eq!(d.lambda, 1e-6 * 100.0);
    }

    #[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
    #[test]
    fn lmdamp_reset_after_many_rejections_reinitialises_lambda() {
        let mut d = Damping::with_policy(LmDampPolicy::from_preset("reset3"));
        d.lambda = 100.0;
        for _ in 0..3 {
            assert!(!d.exhausted(1e9));
        }
        d.accept(1.0);
        assert_eq!(
            d.lambda, -1.0,
            "reset must leave the uninitialised sentinel"
        );
        d.initialize(1e-3, 10.0);
        assert_eq!(d.lambda, 1e-3 * 100.0);
    }

    #[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
    #[test]
    fn lmdamp_empty_preset_is_the_baseline() {
        assert_eq!(LmDampPolicy::from_preset(""), LmDampPolicy::default());
        assert_eq!(
            LmDampPolicy::from_preset("baseline"),
            LmDampPolicy::default()
        );
    }
}

// Lagged-Jacobian instrumentation and gradient refresh (lag-jac only), placed
// after the test module like the imports above so default-build production
// lines are untouched. Counters are process-global; benchmarks snapshot
// deltas around each case (same pattern as the sketch counters).
#[cfg(feature = "lag-jac")]
pub static LAG_JAC_EVALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "lag-jac")]
pub static LAG_ITERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "lag-jac")]
pub static LAG_RETRIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(feature = "lag-jac")]
fn lag_svd_set(f: &mut crate::linalg::Factor, grad: &DVector<f64>) -> bool {
    if f.v.ncols() != f.s.len() || f.g.len() != f.s.len() || f.v.nrows() != grad.len() {
        return false;
    }
    let tmp = f.v.tr_mul(grad);
    for i in 0..f.s.len() {
        f.g[i] = if f.s[i] > f.tol && f.s[i] > 0.0 {
            tmp[i] / f.s[i]
        } else {
            0.0
        };
    }
    true
}

/// Refresh a stored factorisation's gradient for the current residual under the
/// frozen Jacobian: `g_new = J_old^T r_new` in parameter space for the normal
/// variants, and `U_old^T r_new = Sigma_old^+ V_old^T g_new` (zero on truncated
/// components, which the step ignores) for the SVD variants. Returns false on
/// a shape mismatch, in which case the caller retries with an exact Jacobian.
#[cfg(feature = "lag-jac")]
fn lag_set_grad(fac: &mut LmFactor, grad: &DVector<f64>) -> bool {
    match fac {
        LmFactor::Normal { g, .. } => {
            if g.len() == grad.len() {
                g.copy_from(grad);
            } else if g.is_empty() {
                // Small-n variant whose gradient lives in scratch storage:
                // populating `g` makes `step` take its regular-g path.
                *g = grad.clone();
            } else {
                return false;
            }
            true
        }
        LmFactor::Svd(f) => lag_svd_set(f, grad),
        #[cfg(feature = "mixedprec")]
        LmFactor::Normal32 { g, .. } => {
            if g.len() != grad.len() {
                return false;
            }
            g.copy_from(grad);
            true
        }
        #[cfg(feature = "mixedprec-refine")]
        LmFactor::Svd32 { factor, grad: g } => {
            if g.len() != grad.len() || !lag_svd_set(factor, grad) {
                return false;
            }
            g.copy_from(grad);
            true
        }
    }
}

// Anderson acceleration (`anderson` only), placed after the test module like
// the lag-jac helpers so default-build production lines are untouched.
// Counters are process-global; benchmarks snapshot deltas around each case.
#[cfg(feature = "anderson")]
pub static ANDERSON_ATTEMPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "anderson")]
pub static ANDERSON_ACCEPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "anderson")]
pub static ANDERSON_REJECTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "anderson")]
pub static ANDERSON_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How damping reacts to an accepted Anderson jump (see the call site).
#[cfg(feature = "anderson")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum AndersonLambda {
    Rho,
    Reset,
    Keep,
}

/// Prototype knobs, from `constants` with env overrides for A/B sweeps
/// (`ANDERSON_K`, `ANDERSON_MIN_PAIRS`, `ANDERSON_MIN_STEPS`,
/// `ANDERSON_EVERY`, `ANDERSON_COOLDOWN`, `ANDERSON_MAX_REJECTS`,
/// `ANDERSON_RANK_RTOL`, `ANDERSON_MAX_ALPHA`, `ANDERSON_MAX_JUMP`,
/// `ANDERSON_PRED_RATIO`, `ANDERSON_LAMBDA=rho|reset|keep`,
/// `ANDERSON_RELAX`, `ANDERSON_SPAN`, `ANDERSON_KEEP_HIST`,
/// `ANDERSON_RETRY_TINY`; defaults are the constants plus relax=1,
/// lambda=rho, span=1, keep-history/retry-tiny off). The env reads are
/// sweep scaffolding for this feature-gated prototype only; a production
/// version would take the constants as-is.
#[cfg(feature = "anderson")]
struct AndersonCfg {
    k_max: usize,
    min_pairs: usize,
    min_steps: usize,
    every: usize,
    cooldown: usize,
    max_rejects: usize,
    rank_rtol: f64,
    max_alpha_sum: f64,
    max_jump_mult: f64,
    pred_ratio: f64,
    lambda_mode: AndersonLambda,
    relax: f64,
    keep_hist: bool,
    span: usize,
    retry_tiny: bool,
}

#[cfg(feature = "anderson")]
fn anderson_env_usize(name: &str, def: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(def)
}

#[cfg(feature = "anderson")]
fn anderson_env_f64(name: &str, def: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(def)
}

#[cfg(feature = "anderson")]
impl AndersonCfg {
    fn from_env() -> Self {
        use crate::constants::*;
        let k_max = anderson_env_usize("ANDERSON_K", ANDERSON_K_MAX).clamp(2, 16);
        let lambda_mode = match std::env::var("ANDERSON_LAMBDA").as_deref() {
            Ok("reset") => AndersonLambda::Reset,
            Ok("keep") => AndersonLambda::Keep,
            _ => AndersonLambda::Rho,
        };
        AndersonCfg {
            k_max,
            min_pairs: anderson_env_usize("ANDERSON_MIN_PAIRS", ANDERSON_MIN_PAIRS).clamp(2, k_max),
            min_steps: anderson_env_usize("ANDERSON_MIN_STEPS", ANDERSON_MIN_STEPS),
            every: anderson_env_usize("ANDERSON_EVERY", ANDERSON_EVERY).max(1),
            cooldown: anderson_env_usize("ANDERSON_COOLDOWN", ANDERSON_COOLDOWN),
            max_rejects: anderson_env_usize("ANDERSON_MAX_REJECTS", ANDERSON_MAX_REJECTS).max(1),
            rank_rtol: anderson_env_f64("ANDERSON_RANK_RTOL", ANDERSON_RANK_RTOL),
            max_alpha_sum: anderson_env_f64("ANDERSON_MAX_ALPHA", ANDERSON_MAX_ALPHA_SUM),
            max_jump_mult: anderson_env_f64("ANDERSON_MAX_JUMP", ANDERSON_MAX_JUMP_MULT),
            pred_ratio: anderson_env_f64("ANDERSON_PRED_RATIO", ANDERSON_PRED_RATIO),
            lambda_mode,
            relax: anderson_env_f64("ANDERSON_RELAX", 1.0),
            keep_hist: std::env::var("ANDERSON_KEEP_HIST").is_ok(),
            span: anderson_env_usize("ANDERSON_SPAN", 1).max(1),
            retry_tiny: std::env::var("ANDERSON_RETRY_TINY").is_ok(),
        }
    }
}

/// Truncated-pseudoinverse Anderson coefficients `a` minimising
/// `||f_last + DF a||` (Gram SVD, rank-truncated); `None` on a degenerate Gram.
#[cfg(feature = "anderson")]
fn anderson_coefficients(
    dfm: &DMatrix<f64>,
    f_last: &DVector<f64>,
    cfg: &AndersonCfg,
) -> Option<DVector<f64>> {
    let c = dfm.ncols();
    let gram = dfm.tr_mul(dfm);
    let rhs = &dfm.tr_mul(f_last) * -1.0;
    let svd = gram.svd(true, true);
    let Some(v_t) = &svd.v_t else { return None };
    let sing = &svd.singular_values;
    let smax = sing.iter().copied().fold(0.0f64, f64::max);
    if !(smax > 0.0 && smax.is_finite()) || !sing.iter().all(|v| v.is_finite()) {
        return None;
    }
    // Gram = V diag(sing) V^T (PSD), `v_t` rows are the eigenvectors:
    // a = sum_{kept i} (v_i^T rhs / sing_i) v_i.
    let tmp = v_t * &rhs;
    let mut a: DVector<f64> = DVector::zeros(c);
    for i in 0..c {
        if sing[i] > cfg.rank_rtol * smax && sing[i] > 0.0 {
            let coef = tmp[i] / sing[i];
            for j in 0..c {
                a[j] += v_t[(i, j)] * coef;
            }
        }
    }
    if !a.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(a)
}

/// Anderson (type-II) candidate from the last `p` accepted-step pairs
/// `(hist_x[i], hist_g[i] = G(hist_x[i]))`, oldest first, in the column-scaled
/// metric `d`: eliminate `alpha_last = 1 - sum alpha_i` from
/// `sum alpha_i = 1`, solve `min ||f_last + DF a||` with `DF` columns
/// `f_i - f_last` (scaled fixed-point residuals `f_i = (G(x_i) - x_i) * d`)
/// by truncated pseudoinverse of the Gram matrix, and mix
/// `candidate = sum alpha_i G(x_i)`. Returns `None` (no evaluation spent)
/// when the history is degenerate, the predicted fixed-point residual does
/// not shrink enough, or the coefficients/jump exceed their caps.
#[cfg(feature = "anderson")]
fn anderson_candidate(
    hist_x: &[DVector<f64>],
    hist_g: &[DVector<f64>],
    d: &DVector<f64>,
    cfg: &AndersonCfg,
) -> Option<DVector<f64>> {
    let p = hist_x.len();
    if p < cfg.min_pairs || hist_g.len() != p || p < 2 {
        return None;
    }
    let n = d.len();
    if hist_x.iter().chain(hist_g.iter()).any(|v| v.len() != n) {
        return None;
    }
    // Scaled fixed-point residuals, oldest first.
    let mut fs: Vec<DVector<f64>> = Vec::with_capacity(p);
    for i in 0..p {
        fs.push((&hist_g[i] - &hist_x[i]).component_mul(d));
    }
    if fs.iter().any(|v| !v.iter().all(|x| x.is_finite())) {
        return None;
    }
    let f_last = &fs[p - 1];
    let f_last_norm = f_last.norm();
    if !(f_last_norm > 0.0 && f_last_norm.is_finite()) {
        return None;
    }
    let c = p - 1;
    let mut dfm = DMatrix::zeros(n, c);
    for j in 0..c {
        for i in 0..n {
            dfm[(i, j)] = fs[j][i] - f_last[i];
        }
    }
    let a = anderson_coefficients(&dfm, f_last, cfg)?;
    // Predicted fixed-point residual after mixing; spend no evaluation
    // unless the model says it shrinks clearly.
    let resid = f_last + &dfm * &a;
    let pred_ratio_val = resid.norm() / f_last_norm;
    if !matches!(
        pred_ratio_val.partial_cmp(&cfg.pred_ratio),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    ) {
        return None;
    }
    let alpha_last: f64 = 1.0 - a.iter().sum::<f64>();
    let alpha_sum: f64 = a.iter().map(|v| v.abs()).sum::<f64>() + alpha_last.abs();
    if !(alpha_sum.is_finite() && alpha_sum <= cfg.max_alpha_sum) {
        return None;
    }
    let mut cand = DVector::zeros(n);
    for i in 0..c {
        cand += &hist_g[i] * a[i];
    }
    cand += &hist_g[p - 1] * alpha_last;
    if !cand.iter().all(|v| v.is_finite()) {
        return None;
    }
    // Optional relaxation of the jump (prototype sweep): cand = g_last +
    // relax * (mixed - g_last); relax=1 is plain type-II Anderson.
    cand -= &hist_g[p - 1];
    cand.scale_mut(cfg.relax);
    cand += &hist_g[p - 1];
    let jump_norm = (&cand - &hist_g[p - 1]).component_mul(d).norm();
    if !(jump_norm > 0.0 && jump_norm <= cfg.max_jump_mult * f_last_norm) {
        return None;
    }
    Some(cand)
}

// LM damping-schedule sweep (`lm-damping` only), placed after the test
// module like the lag-jac/anderson helpers so default-build production
// lines are untouched. The policy is read once per solve from the
// environment (sweep scaffolding; a production version would take its
// constants as-is):
//
//   LMDAMP=<preset>[+<preset>...]   '+'-joined tokens apply in order
//     baseline|current       shipped schedule (the default, also empty)
//     marquardt|marquardt10  lambda*=10 reject, /=10 accept
//     marquardt10_3          lambda*=10 reject, /=3 accept
//     marquardt3             lambda*=3 reject, /=3 accept
//     nielsen                rho-cubic accept (floor 1/3), nu*=2 reject,
//                            nu capped at LMDAMP_NU_CAP (2^10), nu reset on accept
//     growthcap<N>           baseline but reject growth capped at N (e.g. 4)
//     shrink01|floor01       rho-cubic accept with floor 0.1 instead of 1/3
//     shrink<floor>          rho-cubic accept with that floor (e.g. shrink0.1)
//     tau<v>                 initial-lambda override, e.g. tau1e-6, tau1e-1
//     reset[<N>]             on an accept after >=N rejections (default 3),
//                            reset lambda to tau*smax^2 (via the -1 sentinel,
//                            recomputed from the next iteration's smax)
//   Individual overrides (applied after the preset):
//     LMDAMP_TAU, LMDAMP_ACCEPT_FLOOR, LMDAMP_ACCEPT_DIV,
//     LMDAMP_REJECT_MULT, LMDAMP_GROWTH_CAP, LMDAMP_NU_CAP,
//     LMDAMP_RESET_AFTER
#[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
#[derive(Clone, Copy, Debug, PartialEq)]
enum LmDampAccept {
    RhoCubic { floor: f64 },
    DivideBy(f64),
}

#[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
#[derive(Clone, Copy, Debug, PartialEq)]
enum LmDampReject {
    Growth { cap: f64 },
    Constant(f64),
    Nielsen { cap: f64 },
}

#[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
#[derive(Clone, Copy, Debug, PartialEq)]
struct LmDampPolicy {
    tau_override: Option<f64>,
    accept: LmDampAccept,
    reject: LmDampReject,
    reset_after: usize,
}

#[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
impl Default for LmDampPolicy {
    fn default() -> Self {
        use crate::constants::*;
        Self {
            tau_override: None,
            accept: LmDampAccept::RhoCubic {
                floor: LMDAMP_ACCEPT_FLOOR,
            },
            reject: LmDampReject::Growth { cap: f64::INFINITY },
            reset_after: 0,
        }
    }
}

#[cfg(all(feature = "lm-damping", not(feature = "dogleg")))]
impl LmDampPolicy {
    fn apply_token(&mut self, token: &str) {
        use crate::constants::*;
        let tok = token.trim().to_ascii_lowercase();
        match tok.as_str() {
            "" | "baseline" | "current" | "1" => *self = Self::default(),
            "marquardt" | "marquardt10" | "2" => {
                self.accept = LmDampAccept::DivideBy(LMDAMP_MARQUARDT);
                self.reject = LmDampReject::Constant(LMDAMP_MARQUARDT);
            }
            "marquardt10_3" => {
                self.accept = LmDampAccept::DivideBy(3.0);
                self.reject = LmDampReject::Constant(LMDAMP_MARQUARDT);
            }
            "marquardt3" => {
                self.accept = LmDampAccept::DivideBy(3.0);
                self.reject = LmDampReject::Constant(3.0);
            }
            "nielsen" | "3" => {
                self.accept = LmDampAccept::RhoCubic {
                    floor: LMDAMP_ACCEPT_FLOOR,
                };
                self.reject = LmDampReject::Nielsen { cap: LMDAMP_NU_CAP };
            }
            "shrink01" | "floor01" | "shrinkfloor01" | "5" => {
                self.accept = LmDampAccept::RhoCubic {
                    floor: LMDAMP_SHRINK_FLOOR_LOOSE,
                };
            }
            "reset" => self.reset_after = LMDAMP_RESET_AFTER,
            _ => {
                if let Some(rest) = tok.strip_prefix("growthcap") {
                    if let Ok(cap) = rest.parse::<f64>() {
                        if cap > 0.0 && cap.is_finite() {
                            self.reject = LmDampReject::Growth { cap };
                        }
                    }
                } else if let Some(rest) = tok.strip_prefix("shrinkfloor") {
                    if let Ok(floor) = rest.parse::<f64>() {
                        if floor > 0.0 && floor.is_finite() {
                            self.accept = LmDampAccept::RhoCubic { floor };
                        }
                    }
                } else if let Some(rest) = tok.strip_prefix("shrink") {
                    if let Ok(floor) = rest.parse::<f64>() {
                        if floor > 0.0 && floor.is_finite() {
                            self.accept = LmDampAccept::RhoCubic { floor };
                        }
                    }
                } else if let Some(rest) = tok.strip_prefix("tau") {
                    if let Ok(tau) = rest.parse::<f64>() {
                        if tau > 0.0 && tau.is_finite() {
                            self.tau_override = Some(tau);
                        }
                    }
                } else if let Some(rest) = tok.strip_prefix("reset") {
                    if let Ok(n) = rest.parse::<usize>() {
                        self.reset_after = n;
                    }
                }
            }
        }
    }

    fn from_preset(spec: &str) -> Self {
        let mut policy = Self::default();
        for token in spec.split('+') {
            policy.apply_token(token);
        }
        policy
    }

    fn from_env() -> Self {
        fn env_f64(name: &str) -> Option<f64> {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v: &f64| *v > 0.0 && v.is_finite())
        }
        fn env_usize(name: &str) -> Option<usize> {
            std::env::var(name).ok().and_then(|v| v.parse().ok())
        }
        let mut policy = match std::env::var("LMDAMP") {
            Ok(spec) if !spec.trim().is_empty() => Self::from_preset(&spec),
            _ => Self::default(),
        };
        if let Some(tau) = env_f64("LMDAMP_TAU") {
            policy.tau_override = Some(tau);
        }
        if let Some(floor) = env_f64("LMDAMP_ACCEPT_FLOOR") {
            policy.accept = LmDampAccept::RhoCubic { floor };
        }
        if let Some(div) = env_f64("LMDAMP_ACCEPT_DIV") {
            policy.accept = LmDampAccept::DivideBy(div);
        }
        if let Some(mult) = env_f64("LMDAMP_REJECT_MULT") {
            policy.reject = LmDampReject::Constant(mult);
        }
        if let Some(cap) = env_f64("LMDAMP_GROWTH_CAP") {
            policy.reject = LmDampReject::Growth { cap };
        }
        if let Some(cap) = env_f64("LMDAMP_NU_CAP") {
            policy.reject = LmDampReject::Nielsen { cap };
        }
        if let Some(n) = env_usize("LMDAMP_RESET_AFTER") {
            policy.reset_after = n;
        }
        policy
    }
}
