//! Generic black-box linearisation starts (exploration prototype behind the
//! `lin-init` feature).
//!
//! Some models have the form `f(theta) = g(A theta + z0)` for an invertible
//! scalar link `g` applied elementwise and a static design `A` the caller
//! never has to reveal: `tanh(D theta)`, `sin(D theta)`, `exp(D theta)`,
//! a sigmoid of a static design, or a purely affine model (`g` = identity).
//! For those, `g^{-1}(f(theta))` is affine in `theta`, so one linear
//! least-squares solve against `g^{-1}(y)` recovers a start at (near) the
//! exact optimum — no expression inspection, only evaluations of the model
//! tape at probe points.
//!
//! The driver probes the bound problem's `f` at `theta = 0` and at one
//! deterministic pseudo-random `theta` (xorshift, fixed seed, components
//! in `[-1, 1]`), plus one Jacobian evaluation at `0` (through the main
//! problem, so no second tape bind; residuals/Jacobian rows are
//! unweighted by the fit weights, and zero-weight rows are excluded).
//! For a link-affine model the Jacobian columns at `0` are
//! `g'(z0_i) * A[:, j]` row-wise, so
//! `A[:, j] = J[:, j] / g'(z0)` (elementwise per row) — the same design
//! the `p` basis probes `g^{-1}(f(e_j)) - z0` would give, at the cost of
//! a single tape-sized evaluation instead of `p` evaluations plus `m*p`
//! link inverses (measured: the basis-probe variant's overhead ate most
//! of the saving at p=99; the Jacobian probe does not). For each
//! candidate link (identity, tanh, sin, exp, sigmoid, in that order) it
//! forms `z0 = g^{-1}(f(0))` and `A` as above, and checks affinity at the
//! pseudo-random point:
//! `||z(theta) - (z0 + A theta)|| / (1 + ||z(theta)||) < 1e-8`.
//! A link failing the check (or whose inverse is undefined/non-finite on a
//! probe or on the data) is rejected and the next is tried; if no link
//! passes, there is no candidate and the caller's start is kept unchanged.
//! The affinity check is what makes this safe as a black box: clipping,
//! branch folding (`asin(sin(z))` outside the principal branch), overflow,
//! and genuinely non-linearisable models all show up as a large residual
//! at the random probe and are rejected rather than trusted.
//!
//! Links and inverses (clipping only where the inverse is bounded):
//! * identity: `z = v`
//! * tanh: `z = atanh(clamp(v, -0.999, 0.999))`
//! * sin: `z = asin(clamp(v, -1, 1))`
//! * exp: `z = ln(v)`, requiring every probed/data value `> 0`
//! * sigmoid: `z = logit(clamp(v, 0.001, 0.999))`
//!
//! The candidate is `argmin ||A theta - (g^{-1}(y) - z0)||` (rows weighted
//! by the fit weights when present), solved by normal equations with a
//! Cholesky pivot guard and a truncated-SVD (nalgebra, singular values
//! below `1e-12 * smax` dropped) fallback when the Gram matrix is not
//! safely positive definite. The driver additionally clamps the candidate
//! into any bound box and accepts it only when its (weighted) loss is
//! finite and strictly below the start it replaces.
//!
//! Everything is deterministic: fixed probes and a fixed-seed pseudo-random
//! point. Cost is two `f` evaluations, one Jacobian evaluation, and one
//! `O(m p^2 + p^3)` solve, charged against the fit budget by the caller.

use nalgebra::{Cholesky, DMatrix, DVector};

use crate::problem::Problem;

/// Relative affinity tolerance at the pseudo-random probe point.
const AFFINITY_TOL: f64 = 1e-8;
/// Truncated-SVD rank threshold, relative to the largest singular value.
const SVD_RANK_REL: f64 = 1e-12;
/// Cholesky pivot guard: fall back to SVD when the squared ratio of the
/// smallest to largest Cholesky diagonal (a condition proxy for the Gram
/// matrix) drops below this.
const PIVOT_RATIO_SQ_MIN: f64 = 1e-12;
/// Fixed seed for the pseudo-random affinity probe (nonzero xorshift state).
const PROBE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Clone, Copy)]
enum Link {
    Identity,
    Tanh,
    Sin,
    Exp,
    Sigmoid,
}

/// Candidate links in trial order. Identity first: an exactly affine model
/// is the degenerate case and needs no clipping; for a genuinely coupled
/// `g(D theta)` model its affinity residual is O(nonlinearity), far above
/// the tolerance, so it cannot shadow the real link.
const LINKS: [Link; 5] = [
    Link::Identity,
    Link::Tanh,
    Link::Sin,
    Link::Exp,
    Link::Sigmoid,
];

/// `g^{-1}(v)` for one element; `None` outside the link's domain.
fn invert(link: Link, v: f64) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    let z = match link {
        Link::Identity => v,
        Link::Tanh => v.clamp(-0.999, 0.999).atanh(),
        Link::Sin => v.clamp(-1.0, 1.0).asin(),
        Link::Exp => {
            if v <= 0.0 {
                return None;
            }
            v.ln()
        }
        Link::Sigmoid => {
            let c = v.clamp(0.001, 0.999);
            (c / (1.0 - c)).ln()
        }
    };
    z.is_finite().then_some(z)
}

/// `g'(z)` at a link-space point `z` (from `invert`): the row scale between
/// the Jacobian at `0` and the design `A` for link-affine models.
fn link_deriv(link: Link, z: f64) -> f64 {
    match link {
        Link::Identity => 1.0,
        Link::Tanh => {
            let t = z.tanh();
            1.0 - t * t
        }
        Link::Sin => z.cos(),
        Link::Exp => z.exp(),
        Link::Sigmoid => {
            let s = 1.0 / (1.0 + (-z).exp());
            s * (1.0 - s)
        }
    }
}

/// Deterministic xorshift64* stream mapped to `[0, 1)` (the generator shape
/// used by the exploration bench bins).
struct ProbeRng(u64);

impl ProbeRng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Raw model values at `theta` from the bound problem's residuals:
/// `residual = w*f - y_eff`, so `f = (residual + y_eff) / w` row-wise
/// (zero-weight rows are unobserved and returned as 0; callers skip them
/// via the dead-row mask derived from the same weights).
fn eval_model(prob: &mut Problem, theta: &[f64], w: Option<&[f64]>, dead: &[bool]) -> Vec<f64> {
    let mut out = vec![0.0; prob.m];
    prob.residual(theta, &mut out);
    for i in 0..prob.m {
        out[i] = if dead[i] {
            0.0
        } else {
            let wi = w.map_or(1.0, |w| w[i]);
            (out[i] + prob.y_eff[i]) / wi
        };
    }
    out
}

/// `invert_slice` with dead (zero-weight) rows pinned to 0 without
/// inverting them (their raw values are unobservable by construction).
fn invert_masked(link: Link, src: &[f64], dead: &[bool]) -> Option<Vec<f64>> {
    src.iter()
        .zip(dead)
        .map(|(&v, &d)| if d { Some(0.0) } else { invert(link, v) })
        .collect()
}

/// Least squares `a theta ~= b` (`a` already row-weighted by the caller):
/// normal equations + Cholesky when the Gram matrix passes the pivot
/// guard, truncated SVD otherwise. `None` on any failure/non-finite result.
fn solve_ls(a: &DMatrix<f64>, b: &[f64]) -> Option<Vec<f64>> {
    let p = a.ncols();
    if p == 0 || b.len() != a.nrows() {
        return None;
    }
    let bv = DVector::from_vec(b.to_vec());
    let gram = a.tr_mul(a);
    let rhs = a.tr_mul(&bv);
    if gram.iter().all(|v| v.is_finite()) && rhs.iter().all(|v| v.is_finite()) {
        if let Some(chol) = Cholesky::new(gram) {
            let l = chol.l();
            let (mut dmin, mut dmax) = (f64::INFINITY, 0.0f64);
            for j in 0..p {
                let d = l[(j, j)];
                dmin = dmin.min(d);
                dmax = dmax.max(d);
            }
            let pivot_ok = dmax > 0.0
                && dmin > 0.0
                && (dmin / dmax) * (dmin / dmax) >= PIVOT_RATIO_SQ_MIN;
            if pivot_ok {
                let theta: Vec<f64> = chol.solve(&rhs).iter().copied().collect();
                if theta.iter().all(|v| v.is_finite()) {
                    return Some(theta);
                }
            }
        }
    }
    // Truncated-SVD fallback (rank-deficient or ill-conditioned Gram).
    let svd = a.clone().svd(true, true);
    let smax = svd
        .singular_values
        .iter()
        .cloned()
        .fold(0.0f64, f64::max);
    if !smax.is_finite() || smax <= 0.0 {
        return None;
    }
    let theta: Vec<f64> = svd.solve(&bv, smax * SVD_RANK_REL).ok()?.iter().copied().collect();
    theta.iter().all(|v| v.is_finite()).then_some(theta)
}

/// Candidate start from the black-box linearisation, or `None` when no link
/// passes the affinity check (the caller then keeps its own start).
/// Probes go through the already-bound fitting problem itself (one tape
/// bind total); `y`/`w` are the raw targets/weights (the caller retains
/// them before moving the data into the problem). Rows with weight 0 are
/// unobserved: excluded from the affinity check and zeroed in the solve.
pub fn linearised_start(
    prob: &mut Problem,
    y: &[f64],
    w: Option<&[f64]>,
) -> Option<Vec<f64>> {
    let (p, m) = (prob.p, prob.m);
    if p == 0 || m == 0 || y.len() != m {
        return None;
    }
    let weights = w.filter(|w| w.len() == m && w.iter().all(|v| v.is_finite()));
    let dead: Vec<bool> = weights.map_or_else(
        || vec![false; m],
        |w| w.iter().map(|&wi| wi == 0.0).collect(),
    );

    let zero = vec![0.0; p];
    let f0 = eval_model(prob, &zero, weights, &dead);
    let mut jac0 = DMatrix::<f64>::zeros(m, p);
    prob.jacobian(&zero, &mut jac0);
    // Unweight Jacobian rows (weighted tape output), dead rows stay 0.
    if let Some(w) = weights {
        for i in 0..m {
            if !dead[i] {
                for j in 0..p {
                    jac0[(i, j)] /= w[i];
                }
            }
        }
    }
    let mut rng = ProbeRng(PROBE_SEED);
    let theta_probe: Vec<f64> = (0..p).map(|_| 2.0 * rng.unit() - 1.0).collect();
    let f_probe = eval_model(prob, &theta_probe, weights, &dead);

    for link in LINKS {
        let Some(z0) = invert_masked(link, &f0, &dead) else {
            continue;
        };
        // Design from the Jacobian at 0: A[:, j] = J[:, j] / g'(z0) row-wise.
        let mut a = DMatrix::<f64>::zeros(m, p);
        let mut ok = true;
        for i in 0..m {
            let gp = link_deriv(link, z0[i]);
            if !gp.is_finite() || gp == 0.0 {
                ok = false;
                break;
            }
            for j in 0..p {
                let v = jac0[(i, j)] / gp;
                if !v.is_finite() {
                    ok = false;
                    break;
                }
                a[(i, j)] = v;
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        let Some(z_probe) = invert_masked(link, &f_probe, &dead) else {
            continue;
        };
        // Affinity at the pseudo-random point (unweighted, raw link space;
        // zero-weight rows skipped — they constrain nothing).
        let (mut diff_sq, mut norm_sq) = (0.0f64, 0.0f64);
        for i in 0..m {
            if dead[i] {
                continue;
            }
            let pred: f64 = (0..p).map(|j| a[(i, j)] * theta_probe[j]).sum::<f64>() + z0[i];
            let d = z_probe[i] - pred;
            diff_sq += d * d;
            norm_sq += z_probe[i] * z_probe[i];
        }
        if !diff_sq.is_finite() || diff_sq.sqrt() / (1.0 + norm_sq.sqrt()) >= AFFINITY_TOL {
            continue;
        }
        let Some(z_data) = invert_masked(link, y, &dead) else {
            continue;
        };
        let mut b: Vec<f64> = z_data.iter().zip(&z0).map(|(&zd, &z)| zd - z).collect();
        if let Some(w) = weights {
            for i in 0..m {
                for j in 0..p {
                    a[(i, j)] *= w[i];
                }
                b[i] *= w[i];
            }
        }
        if let Some(theta) = solve_ls(&a, &b) {
            return Some(theta);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{compile, Data, FitOptions};
    use crate::expr::Compiled;

    fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
    }

    /// `link(sum_k t_k cos(k pi x) / sqrt(p))` with the bin-suite spacing.
    fn coupled(link: &str, truth: &[f64]) -> (Compiled, Vec<f64>, Vec<f64>) {
        let p = truth.len();
        let m = 64usize.max(4 * p);
        let x = linspace(m, 0.0, 1.0);
        let pi = std::f64::consts::PI;
        let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
        let terms: Vec<String> = (0..p)
            .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
            .collect();
        let inner = format!("({})/{:.17e}", terms.join("+"), (p as f64).sqrt());
        let expr = match link {
            "sigmoid" => format!("1/(1+exp(-{inner}))"),
            _ => format!("{link}({inner})"),
        };
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let z: f64 = (0..p)
                    .map(|k| truth[k] * (pi * k as f64 * xi).cos() / (p as f64).sqrt())
                    .sum();
                match link {
                    "tanh" => z.tanh(),
                    "sin" => z.sin(),
                    "exp" => z.exp(),
                    _ => 1.0 / (1.0 + (-z).exp()),
                }
            })
            .collect();
        let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
        (model, x, y)
    }

    fn candidate(model: &Compiled, x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
        let mut prob = Problem::new(model, vec![x.to_vec()], y.to_vec(), None).unwrap();
        linearised_start(&mut prob, y, None)
    }

    fn max_err(got: &[f64], want: &[f64]) -> f64 {
        got.iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f64, f64::max)
    }

    #[test]
    fn coupled_tanh_candidate_recovers_theta() {
        // tanh(D theta) with known theta: atanh inverts it exactly (no row
        // saturates past the 0.999 clip here), so the probe candidate must
        // land on the truth to ~1e-6 before any LM polish.
        let truth = [0.4, -1.1, 0.9, 0.2, -0.6];
        let (model, x, y) = coupled("tanh", &truth);
        let cand = candidate(&model, &x, &y).expect("tanh link passes affinity");
        assert!(max_err(&cand, &truth) < 1e-6, "cand {cand:?} vs {truth:?}");

        // End-to-end through the driver from a far start: the accepted
        // candidate converges essentially immediately.
        let r = model
            .fit(
                Data {
                    x: vec![x],
                    y,
                    w: None,
                    p0: Some(vec![1.5; truth.len()]),
                },
                &FitOptions {
                    budget_ms: 1000.0,
                    linear_init: true,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        assert!(max_err(&r.params, &truth) < 1e-6, "{r:?}");
    }

    #[test]
    fn sin_exp_and_sigmoid_candidates_recover_theta() {
        // Same static design under the other links: sin stays on the
        // principal branch at this truth scale, exp/sigmoid are exact.
        for (link, truth) in [
            ("sin", &[0.4, -1.1, 0.9, 0.2, -0.6][..]),
            ("exp", &[0.4, -1.1, 0.9, 0.2, -0.6][..]),
            ("sigmoid", &[0.4, -1.1, 0.9, 0.2, -0.6][..]),
        ] {
            let (model, x, y) = coupled(link, truth);
            let cand = candidate(&model, &x, &y)
                .unwrap_or_else(|| panic!("{link} link must pass affinity"));
            assert!(max_err(&cand, truth) < 1e-6, "{link}: {cand:?} vs {truth:?}");
        }
    }

    #[test]
    fn weighted_candidate_recovers_theta() {
        // Weights (including one zero-weight row) must unweight cleanly:
        // residuals/Jacobian rows are divided back, dead rows excluded,
        // and exact data still gives the exact candidate.
        let truth = [0.4, -1.1, 0.9, 0.2, -0.6];
        let (model, x, y) = coupled("tanh", &truth);
        let w: Vec<f64> = (0..y.len()).map(|i| if i == 7 { 0.0 } else { 0.5 + (i % 5) as f64 * 0.31 }).collect();
        let mut prob = Problem::new(&model, vec![x], y.clone(), Some(w.clone())).unwrap();
        let cand = linearised_start(&mut prob, &y, Some(&w)).expect("weighted tanh candidate");
        assert!(max_err(&cand, &truth) < 1e-6, "cand {cand:?} vs {truth:?}");
    }

    #[test]
    fn multivariate_tanh_candidate_recovers_theta() {
        // p=16 (>= LIN_INIT_MIN_P) with three variable columns: the probe
        // must recover theta through Problem::residual/jacobian on all
        // columns (no single-column assumption), and the driver with
        // linear_init on must accept it end-to-end from a far start.
        let p = 16usize;
        let m = 128usize;
        let triples: Vec<(f64, f64, f64)> = (0..p)
            .map(|k| {
                (
                    (k % 4 + 1) as f64,
                    ((k / 4) % 3 + 1) as f64,
                    ((k / 12) % 2 + 1) as f64,
                )
            })
            .collect();
        let mut rng = ProbeRng(0xC0FF_EE12_3456_789A);
        let cols: Vec<Vec<f64>> = (0..3).map(|_| (0..m).map(|_| rng.unit()).collect()).collect();
        let truth: Vec<f64> = (0..p).map(|_| 1.6 * rng.unit() - 0.8).collect();
        let sqrtp = (p as f64).sqrt();
        let terms: Vec<String> = (0..p)
            .map(|k| {
                let (a, b, c) = triples[k];
                format!("t{k}*cos({a:.17e}*x+{b:.17e}*y+{c:.17e}*z)")
            })
            .collect();
        let expr = format!("tanh(({}) / {sqrtp:.17e})", terms.join("+"));
        let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
        let y: Vec<f64> = (0..m)
            .map(|i| {
                let z: f64 = (0..p)
                    .map(|k| {
                        let (a, b, c) = triples[k];
                        truth[k] * (a * cols[0][i] + b * cols[1][i] + c * cols[2][i]).cos()
                    })
                    .sum::<f64>()
                    / sqrtp;
                z.tanh()
            })
            .collect();
        let model = compile(&expr, &["x".to_string(), "y".to_string(), "z".to_string()], Some(&names)).unwrap();
        let mut prob = Problem::new(&model, cols.clone(), y.clone(), None).unwrap();
        let cand = linearised_start(&mut prob, &y, None).expect("multivariate tanh link passes affinity");
        assert!(max_err(&cand, &truth) < 1e-6, "cand {cand:?} vs {truth:?}");

        let r = model
            .fit(
                Data {
                    x: cols,
                    y,
                    w: None,
                    p0: Some(vec![1.5; p]),
                },
                &FitOptions {
                    budget_ms: 1000.0,
                    linear_init: true,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        assert!(max_err(&r.params, &truth) < 1e-6, "{r:?}");
    }

    #[test]
    fn non_affine_model_is_rejected() {
        // Damped oscillation: exp(-a x) sin(b x) + c is not g(affine) for
        // any candidate link, so every affinity check must fail and the
        // caller keeps its start (verified end-to-end below).
        let model = compile("exp(-a*x)*sin(b*x)+c", &["x".to_string()], None).unwrap();
        let x = linspace(200, 0.0, 10.0);
        let truth = [0.8, 2.3, 0.4];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| (-truth[0] * xi).exp() * (truth[1] * xi).sin() + truth[2])
            .collect();
        assert!(candidate(&model, &x, &y).is_none());

        let r = model
            .fit(
                Data {
                    x: vec![x],
                    y,
                    w: None,
                    p0: Some(vec![0.5, 1.5, 0.0]),
                },
                &FitOptions {
                    budget_ms: 1000.0,
                    linear_init: true,
                    ..FitOptions::default()
                },
            )
            .unwrap();
        assert_eq!(r.status, "converged", "{r:?}");
        assert!(max_err(&r.params, &truth) < 1e-6, "{r:?}");
    }
}
