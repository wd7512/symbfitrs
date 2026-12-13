//! High-K profile-likelihood coordinate refinement vs ESPRIT/Prony starts
//! (Round-3 follow-up; see docs/plans/TRIG_APPROX_EXPLORATION.md Round 3).
//!
//! QUESTION: spectral_highk showed high-K ESPRIT is rank-limited (at
//! K=16/32 only ~5 of 16/32 roots are numerically resolvable) and the
//! p32/p64 mixture frontier cases are never solved: the param gate fails
//! even though both arms reach the loss floor. Can PROFILE-LIKELIHOOD
//! COORDINATE REFINEMENT rescue them, where ESPRIT's subspace truncation
//! cannot? Starting from the ESPRIT (sin) / Prony (exp) estimate at K
//! (partial valid roots + deterministic grid fill), refine ALL K
//! frequencies one at a time by golden-section search on the joint
//! linear-LS residual: at every trial frequency vector the linear
//! amplitudes are solved EXACTLY (leave-one-out orthonormal projection, see below), so the objective is
//! the profile SSE  min_a ||y - Phi(w) a||^2  over the nonlinear w only
//! (the same separability the ENSO ensostruct bin exploits in 2-D, here
//! in K=16/32 dimensions by coordinates).
//!
//! ESTIMATOR DESIGN (this bin; deterministic, no RNG in the estimator):
//! * Basis/kind: sin mixtures use Phi_j = sin(w_j x) (the generator has
//!   no cos/phase terms and no constant at even p, so sin-only is the
//!   exact model); exp mixtures use Phi_j = exp(-w_j x).
//! * Leave-one-out orthonormal projection per coordinate: for
//!   coordinate j the OTHER K-1 columns are orthonormalised once
//!   (modified Gram-Schmidt with re-orthogonalisation; a column whose
//!   residual norm falls below 1e-12 of its own norm is deflated —
//!   numerically dependent on the previous columns at double
//!   precision; env HIGHPROF_DEFLATE overrides). With Q_{-j} that
//!   basis and r = y projected off it, the exact joint profile SSE
//!   for a trial column v is ||r - alpha*v_perp||^2 with
//!   alpha = (v_perp.r)/||v_perp||^2, v_perp = v projected off Q_{-j},
//!   evaluated by FORMING the residual vector explicitly — O(mK) per
//!   trial, amplitudes still solved exactly (in
//!   exact arithmetic this IS the joint linear-LS profile SSE; the
//!   orthonormal form avoids the Gram matrix, whose condition number
//!   is the square of the basis condition number and whose Cholesky
//!   pivots fail on every trial here — measured in a pilot: the
//!   sin basis on x in [0,1] with K=16/32 is past double-precision
//!   Gram solvability, the same ill-conditioning that caps ESPRIT).
//!   The explicit-residual form matters: the algebraically equal
//!   ||r||^2 - (v_perp.r)^2/||v_perp||^2 cancels catastrophically
//!   (both terms ~100, their difference ~1e-19 at the ESPRIT start,
//!   whose SVD-LS residual MSE is already ~1e-21..1e-28 — the signal
//!   distinguishing wrong-but-fitting frequency sets from the truth
//!   lives at that scale, below the gain-subtraction noise floor).
//!   Per trial only the new column is generated (m sin/exp evals).
//!   Out-of-bounds trials and near-duplicates of another coordinate
//!   score +inf. Accepted moves replace the stored column; the
//!   profile SSE is monotone non-increasing (a coordinate move is
//!   accepted only if it strictly improves the incumbent's SSE).
//!   Final amplitudes (for the p0 handed to the fit and for the
//!   component-error metric) come from the same SVD-truncated
//!   (1e-13 relative) linear LS the ESPRIT/Prony arms use, at the
//!   refined frequencies, so the arms are comparable; stage/init/
//!   final profile MSEs printed are the actual residuals of those
//!   amplitude solves, not the internal search objective.
//! * Coordinate search (per coordinate, in sorted-frequency order;
//!   frequencies re-sorted between stages):
//!   the search variable is u = w (sin) or u = ln w (exp), bracketed
//!   symmetrically around the incumbent in u, clipped to global
//!   bounds (sin w in [0.2, 4pi+0.5]; exp w in [0.05, 15]). Stage 1
//!   optionally COARSE-SCANS the wide bracket (default 7 points) and
//!   golden-sections inside the best scan cell — plain golden section
//!   on a wide, multimodal bracket has no reason to find the right
//!   basin, and a grid-filled ESPRIT slot may sit ~1 unit from the
//!   missing true frequency. Later stages are plain golden section
//!   (budget = total trial evals incl. the 2 interior points) on
//!   shrinking brackets. The incumbent itself is always an evaluated
//!   candidate, so refinement can never worsen the profile SSE.
//! * Stages by mode (env HIGHPROF_MODE; evals/coordinate count the
//!   per-coordinate incumbent re-eval; totals are x K):
//!   - "prompt" (the suggested cap): 2 stages x 6 golden evals,
//!     no scan. Half-widths sin [0.75, 0.15], exp-log [0.25, 0.05].
//!     = 14 evals/coord (224 @K=16, 448 @K=32).
//!   - "scan" (DEFAULT): stage1 wide scan+golden, then 2 golden
//!     polish stages. Half-widths sin [1.5, 0.35, 0.08],
//!     exp-log [0.45, 0.12, 0.03]; scans [7,0,0]; golden [6,8,8].
//!     = 32 evals/coord (512 @K=16, 1024 @K=32). At the measured
//!     incremental eval cost this is tens of ms, inside 500 ms.
//!   - "generous" (ceiling probe): half-widths sin [2.5,0.5,0.1,0.02],
//!     exp-log [0.7,0.18,0.04,0.01]; scans [13,0,0,0];
//!     golden [12,12,12,12] = 65 evals/coord (2080 @K=32).
//!   The mode/brackets were chosen from pilot runs on these same
//!   seeds (est-only mode), so treat the scan/generous numbers as an
//!   optimistic ceiling for the mechanism, not a tuned production
//!   estimator. Estimator wall (ESPRIT/Prony and refinement, timed by
//!   repetition) is measured and reported per dataset.
//!
//! CASES (fixed seeds 101..=105): sin and exp mixtures p=32 (K=16,
//! m=128) and p=64 (K=32, m=256), generators copied from ../main.rs
//! (m = max(64,4p)). Near and far p0s are the two baseline starts on
//! the same dataset (identical truth/y, as in the generators); the
//! data-driven arms (ESPRIT/Prony-only, refined) do not depend on
//! near/far, so their fits are run once per dataset and mapped onto
//! both records in the class summary (stated wherever counts are
//! record-based).
//!
//! MEASURED: (a) estimator error vs truth before/after refinement
//! (best-permutation bottleneck, freq-only and amp+freq component),
//! plus a leave-one-out diagnostic: the profile SSE with coordinate j
//! REMOVED (median over j) at the start/refined frequencies — if the
//! other K-1 (wrong) columns already span y to ~1e-20 MSE, no
//! coordinate has residual signal left to explain (the mechanism
//! behind a negative result, if that is what happens);
//! (b) actual Model::fit from each start at the frontier 500 ms
//! quality budget: gate = loss <= 1e-16 AND best-perm param err
//! vs truth <= 1e-4 (loss-only counts also printed, since the
//! frontier failure mode is param-gate-at-loss-floor), median
//! steps/wall per arm; (c) plain fits from the near/far p0s (the
//! p32/p64 frontier baseline).
//!
//! 2X CRITERION (defined here): class F = {sin,exp} x {p32,p64} x
//! seeds 101..=105 x {near,far} = 40 frontier records. SPEEDUP PASS
//! iff >=5 records gate under BOTH plain and refined arms and the
//! paired median wall ratio (plain)/(fit+estimator) >= 2.0 with
//! S_refined >= S_plain. RESCUE PASS (the frontier-S notion from
//! Round 3) iff S_refined > S_plain with zero lost records; the S
//! delta, rescue/lost counts and median total walls are reported
//! either way. If the plain arm solves 0, the speedup criterion is
//! n/a by construction and the ceiling statement is S + walls.
//!
//! Run:
//!   cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin highkprofile
//! Env: HIGHPROF_MODE=prompt|scan|generous, HIGHPROF_EST_ONLY=1
//! (estimator-only pilots, no fits), HIGHPROF_SEEDS="101,102,...".

#![allow(dead_code)]

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::{compile, Data, FitOptions};

const FIT_BUDGET_MS: f64 = 500.0;
// Global search bounds for trial frequencies (u = w for sin, ln w for exp).
const SIN_LO: f64 = 0.2;
const SIN_HI: f64 = 4.0 * std::f64::consts::PI + 0.5;
const EXP_LO: f64 = 0.05;
const EXP_HI: f64 = 15.0;
const MIN_SEP_SIN: f64 = 0.005;
const MIN_SEP_EXP_LOG: f64 = 0.002;

// ---------------------------------------------------------------- generators
// Copied from ../main.rs (fitbench) so problems/starts match spectral_highk.

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.next().max(1e-300);
        let u2 = self.next();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

struct Case {
    name: String,
    expr: String,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    theta_true: Vec<f64>,
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// sin mixture like bench/suites/synthetic.py (main.rs verbatim).
fn sin_mixture(p: usize, near: bool, seed: u64) -> Case {
    let k = p / 2;
    let odd = p % 2 == 1;
    let m = 64.max(4 * p);
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let mut theta_true = Vec::new();
    let mut expr = String::new();
    for i in 0..k {
        let a = if rng.next() < 0.5 { -1.0 } else { 1.0 } * rng.range(0.5, 1.5);
        let b = 1.0 + (4.0 * std::f64::consts::PI - 1.0) * (i as f64 + rng.next()) / k as f64;
        theta_true.push(a);
        theta_true.push(b);
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*sin(b{i}*x)"));
    }
    if odd {
        theta_true.push(rng.range(-0.5, 0.5));
        if k > 0 {
            expr.push('+');
        }
        expr.push_str("c");
    }
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let mut s = if odd { *theta_true.last().unwrap() } else { 0.0 };
            for i in 0..k {
                s += theta_true[2 * i] * (theta_true[2 * i + 1] * xi).sin();
            }
            s
        })
        .collect();
    let p0: Vec<f64> = if near {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                let width = if j % 2 == 0 && !(odd && j == p - 1) { 3.0 } else if odd && j == p - 1 { 1.0 } else { 4.0 * std::f64::consts::PI - 1.0 };
                t + 0.05 * width * rng.normal()
            })
            .collect()
    } else {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, _)| {
                if odd && j == p - 1 {
                    rng.range(-0.5, 0.5)
                } else if j % 2 == 0 {
                    rng.range(-1.5, 1.5)
                } else {
                    rng.range(1.0, 4.0 * std::f64::consts::PI)
                }
            })
            .collect()
    };
    Case {
        name: format!("sin_mixture p={p} {}", if near { "near" } else { "far" }),
        expr,
        x,
        y,
        p0,
        theta_true,
    }
}

fn exp_mixture(p: usize, near: bool, seed: u64) -> Case {
    let k = p / 2;
    let m = 64.max(4 * p);
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let mut theta_true = Vec::new();
    let mut expr = String::new();
    for i in 0..k {
        let a = rng.range(0.5, 1.5);
        let b = (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + rng.next()) / k as f64).exp();
        theta_true.push(a);
        theta_true.push(b);
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*exp(-b{i}*x)"));
    }
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            (0..k).map(|i| theta_true[2 * i] * (-theta_true[2 * i + 1] * xi).exp()).sum()
        })
        .collect();
    let p0: Vec<f64> = if near {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, &t)| t + 0.05 * (if j % 2 == 0 { 1.0 } else { 5.7 }) * rng.normal())
            .collect()
    } else {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, _)| if j % 2 == 0 { rng.range(0.5, 1.5) } else { rng.range(0.3, 6.0) })
            .collect()
    };
    Case {
        name: format!("exp_mixture p={p} {} (control)", if near { "near" } else { "far" }),
        expr,
        x,
        y,
        p0,
        theta_true,
    }
}

// ------------------------------------------------------------------- helpers
// median / LS / bottleneck assignment copied from spectral_highk.rs.

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn med_worst(v: &[f64]) -> (f64, f64) {
    (median(v), v.iter().cloned().fold(0.0f64, f64::max))
}

fn solve_ls_eps(a: &DMatrix<f64>, b: &[f64], eps_rel: f64) -> Vec<f64> {
    let n = a.ncols();
    let svd = a.clone().svd(true, true);
    let smax = svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
    let bv = DVector::from_vec(b.to_vec());
    match svd.solve(&bv, smax * eps_rel) {
        Ok(x) => x.iter().copied().collect(),
        Err(_) => vec![0.0; n],
    }
}

fn solve_ls(a: &DMatrix<f64>, b: &[f64]) -> Vec<f64> {
    solve_ls_eps(a, b, 1e-13)
}

fn freq_only(comps: &[(f64, f64)]) -> Vec<(f64, f64)> {
    comps.iter().map(|&(_, b)| (0.0, b)).collect()
}

fn theta_comps(theta: &[f64], k: usize, odd: bool) -> (Vec<(f64, f64)>, f64) {
    let comps: Vec<(f64, f64)> = (0..k).map(|i| (theta[2 * i], theta[2 * i + 1])).collect();
    let c = if odd { theta[2 * k] } else { 0.0 };
    (comps, c)
}

fn comps_to_p0(comps: &[(f64, f64)], c: f64, odd: bool) -> Vec<f64> {
    let mut v = Vec::new();
    for &(a, b) in comps {
        v.push(a);
        v.push(b);
    }
    if odd {
        v.push(c);
    }
    v
}

/// Exact bottleneck (minimise the max per-component max(|da|,|db|))
/// assignment by threshold + bipartite matching (spectral_highk verbatim).
fn best_match_err(est: &[(f64, f64)], tru: &[(f64, f64)], extra: f64) -> f64 {
    let (small, large) = if est.len() <= tru.len() { (est, tru) } else { (tru, est) };
    if small.is_empty() || large.is_empty() {
        return extra;
    }
    let cost: Vec<Vec<f64>> = small
        .iter()
        .map(|s| {
            large
                .iter()
                .map(|t| (s.0 - t.0).abs().max((s.1 - t.1).abs()))
                .collect()
        })
        .collect();
    let mut uniq: Vec<f64> = cost.iter().flat_map(|r| r.iter().copied()).collect();
    uniq.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    uniq.dedup();
    fn augment(
        i: usize,
        cost: &[Vec<f64>],
        t: f64,
        seen: &mut [bool],
        match_l: &mut [Option<usize>],
    ) -> bool {
        for j in 0..cost[i].len() {
            if cost[i][j] <= t && !seen[j] {
                seen[j] = true;
                match match_l[j] {
                    None => {
                        match_l[j] = Some(i);
                        return true;
                    }
                    Some(i2) => {
                        if augment(i2, cost, t, seen, match_l) {
                            match_l[j] = Some(i);
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
    let feasible = |t: f64| -> bool {
        let mut match_l: Vec<Option<usize>> = vec![None; cost[0].len()];
        (0..cost.len()).all(|i| {
            let mut seen = vec![false; cost[0].len()];
            augment(i, &cost, t, &mut seen, &mut match_l)
        })
    };
    let (mut lo, mut hi) = (0usize, uniq.len() - 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if feasible(uniq[mid]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    uniq[lo].max(extra)
}

fn sin_amps(x: &[f64], y: &[f64], freqs: &[f64], include_const: bool) -> (Vec<f64>, f64) {
    let m = x.len();
    let ncol = freqs.len() + include_const as usize;
    let mut a = DMatrix::<f64>::zeros(m, ncol.max(1));
    for (j, &w) in freqs.iter().enumerate() {
        for i in 0..m {
            a[(i, j)] = (w * x[i]).sin();
        }
    }
    if include_const && ncol > 0 {
        for i in 0..m {
            a[(i, ncol - 1)] = 1.0;
        }
    }
    let sol = solve_ls(&a, y);
    let c = if include_const && ncol > 0 { sol[ncol - 1] } else { 0.0 };
    (sol[..freqs.len()].to_vec(), c)
}

fn mse_of(resid: &[f64]) -> f64 {
    resid.iter().map(|r| r * r).sum::<f64>() / resid.len() as f64
}

// ------------------------------------------------- ESPRIT / Prony (copied)
// From spectral_highk.rs: estimate_sin_esprit (rank guard, one reused U1
// SVD, unit-circle filter, grid fill) and estimate_exp_prony (strides
// 1/2/4/8 by full-data residual, log-grid fill). Diagnostics trimmed to
// valid/accepted counts; the numerics are unchanged.

struct Est {
    comps: Vec<(f64, f64)>,
    c: f64,
    valid_roots: usize,
    accepted_roots: usize,
    fallback: bool,
}

const W_LO: f64 = 0.5;
const W_HI: f64 = 4.0 * std::f64::consts::PI;

fn estimate_sin_esprit(x: &[f64], y: &[f64], k: usize, include_const: bool) -> Est {
    let m = y.len();
    let ord = 2 * k;
    let h = if m > 1 { x[1] - x[0] } else { 1.0 };
    let fill_freqs = |have: &[f64]| -> Vec<f64> {
        let mut out = have.to_vec();
        let cand: Vec<f64> = (0..40).map(|i| W_LO + (W_HI - W_LO) * i as f64 / 39.0).collect();
        while out.len() < k {
            let mut best_c = cand[0];
            let mut best_d = f64::NEG_INFINITY;
            for &cv in &cand {
                let d = out.iter().map(|&r| (cv - r).abs()).fold(f64::INFINITY, f64::min);
                if d > best_d {
                    best_d = d;
                    best_c = cv;
                }
            }
            out.push(best_c);
        }
        out
    };
    let fallback = |x: &[f64], y: &[f64]| -> Est {
        let freqs = fill_freqs(&[]);
        let (amps, c) = sin_amps(x, y, &freqs, include_const);
        Est {
            comps: amps.into_iter().zip(freqs).collect(),
            c,
            valid_roots: 0,
            accepted_roots: 0,
            fallback: true,
        }
    };
    let l = m / 2;
    let cols = if m >= l { m - l + 1 } else { 0 };
    if m < ord + 2 || l < 2 || ord >= l || ord >= cols || !(h > 0.0) {
        return fallback(x, y);
    }
    let mut hank = DMatrix::<f64>::zeros(l, cols);
    for i in 0..l {
        for j in 0..cols {
            hank[(i, j)] = y[i + j];
        }
    }
    let svd = hank.svd(true, false);
    let u = match &svd.u {
        Some(u) => u.clone(),
        None => return fallback(x, y),
    };
    let uk: DMatrix<f64> = u.view((0, 0), (l, ord)).clone_owned();
    let u1: DMatrix<f64> = uk.view((0, 0), (l - 1, ord)).clone_owned();
    let u2: DMatrix<f64> = uk.view((1, 0), (l - 1, ord)).clone_owned();
    // One SVD of U1 reused for every column (spectral_highk optimisation).
    let u1_svd = u1.clone().svd(true, true);
    let usmax = u1_svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
    let mut phi = DMatrix::<f64>::zeros(ord, ord);
    for j in 0..ord {
        let col: Vec<f64> = u2.column(j).iter().copied().collect();
        let bv = DVector::from_vec(col);
        let sol = match u1_svd.solve(&bv, usmax * 1e-13) {
            Ok(s) => s,
            Err(_) => DVector::zeros(ord),
        };
        for i in 0..ord {
            phi[(i, j)] = sol[i];
        }
    }
    let eig = phi.complex_eigenvalues();
    let mut freqs: Vec<f64> = Vec::new();
    let mut valid = 0usize;
    for i in 0..ord {
        let z = eig[i];
        let ang = z.im.atan2(z.re);
        let f = ang / h;
        let dev = (z.norm() - 1.0).abs();
        if ang > 1e-9 && dev < 0.25 && f.is_finite() && (0.2..4.0 * std::f64::consts::PI + 0.5).contains(&f) {
            freqs.push(f);
            if dev < 0.1 {
                valid += 1;
            }
        }
    }
    let accepted = freqs.len();
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if freqs.len() > k {
        freqs.truncate(k);
    }
    let freqs = fill_freqs(&freqs);
    let (amps, c) = sin_amps(x, y, &freqs, include_const);
    let mut comps: Vec<(f64, f64)> = amps.into_iter().zip(freqs).collect();
    comps.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    Est {
        comps,
        c,
        valid_roots: valid,
        accepted_roots: accepted,
        fallback: false,
    }
}

fn exp_amps(x: &[f64], y: &[f64], rates: &[f64]) -> (Vec<f64>, f64) {
    let m = x.len();
    let mut a = DMatrix::<f64>::zeros(m, rates.len().max(1));
    for (j, &b) in rates.iter().enumerate() {
        for i in 0..m {
            a[(i, j)] = (-b * x[i]).exp();
        }
    }
    let amps = solve_ls(&a, y);
    let resid: Vec<f64> = x
        .iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            yi - rates
                .iter()
                .zip(&amps)
                .map(|(&b, &amp)| amp * (-b * xi).exp())
                .sum::<f64>()
        })
        .collect();
    (amps, mse_of(&resid))
}

/// Prony copied unchanged from spectral.rs / spectral_highk.rs.
fn estimate_exp_prony(x: &[f64], y: &[f64], k: usize) -> Est {
    let mut best: Option<(f64, Vec<(f64, f64)>, usize, usize)> = None;
    for &stride in &[1usize, 2, 4, 8] {
        let seq: Vec<f64> = y.iter().step_by(stride).copied().collect();
        let n = seq.len();
        if n < 2 * k || n - k < k {
            continue;
        }
        let h = x[stride] - x[0];
        if !(h > 0.0) {
            continue;
        }
        let eqs = n - k;
        let mut a = DMatrix::<f64>::zeros(eqs, k);
        let mut bvec = vec![0.0f64; eqs];
        for (row, t) in (k..n).enumerate() {
            for j in 0..k {
                a[(row, j)] = seq[t - k + j];
            }
            bvec[row] = seq[t];
        }
        let coef = solve_ls(&a, &bvec);
        let mut comp = DMatrix::<f64>::zeros(k, k);
        for i in 1..k {
            comp[(i, i - 1)] = 1.0;
        }
        for i in 0..k {
            comp[(i, k - 1)] = coef[i];
        }
        let eig = comp.complex_eigenvalues();
        let mut rates: Vec<f64> = Vec::new();
        for i in 0..k {
            let z = eig[i];
            let rate_ok = z.im.abs() <= 1e-3 * (1.0 + z.re.abs()) && z.re > 0.02 && z.re < 1.0;
            if rate_ok {
                let b = -(z.re.ln()) / h;
                if b.is_finite() && (0.01..50.0).contains(&b) {
                    rates.push(b);
                }
            }
        }
        let valid = rates.len();
        if rates.len() < k {
            let cand: Vec<f64> = (0..24)
                .map(|i| (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * i as f64 / 23.0).exp())
                .collect();
            while rates.len() < k {
                let mut best_c = cand[0];
                let mut best_d = f64::NEG_INFINITY;
                for &cv in &cand {
                    let d = rates
                        .iter()
                        .map(|&r| (cv.ln() - r.ln()).abs())
                        .fold(f64::INFINITY, f64::min);
                    if d > best_d {
                        best_d = d;
                        best_c = cv;
                    }
                }
                rates.push(best_c);
            }
        }
        rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (amps, resid_mse) = exp_amps(x, y, &rates);
        let comps: Vec<(f64, f64)> = amps.into_iter().zip(rates).collect();
        let replace = match &best {
            None => true,
            Some((bm, _, _, bs)) => resid_mse < *bm * 0.999 || (resid_mse < *bm * 1.001 && stride > *bs),
        };
        if replace {
            best = Some((resid_mse, comps, valid, stride));
        }
    }
    let mk = |comps: Vec<(f64, f64)>, valid: usize, stride: usize| Est {
        comps,
        c: 0.0,
        valid_roots: valid,
        accepted_roots: valid,
        fallback: stride == 0,
    };
    match best {
        Some((_, comps, valid, stride)) => mk(comps, valid, stride),
        None => {
            let rates: Vec<f64> = (0..k)
                .map(|i| (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + 0.5) / k as f64).exp())
                .collect();
            let (amps, _) = exp_amps(x, y, &rates);
            mk(amps.into_iter().zip(rates).collect(), 0, 0)
        }
    }
}

fn timed_est<F: Fn() -> Est>(f: F, reps: usize) -> (Est, f64) {
    let first = f();
    let t0 = Instant::now();
    for _ in 1..reps {
        let _ = f();
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
    (first, ms)
}

// ------------------------------------------------------- profile refinement

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Sin,
    Exp,
}

impl Kind {
    fn label(&self) -> &'static str {
        match self {
            Kind::Sin => "sin",
            Kind::Exp => "exp",
        }
    }
    /// Search variable u: w for sin, ln w for exp.
    fn to_u(&self, w: f64) -> f64 {
        match self {
            Kind::Sin => w,
            Kind::Exp => w.ln(),
        }
    }
    fn from_u(&self, u: f64) -> f64 {
        match self {
            Kind::Sin => u,
            Kind::Exp => u.exp(),
        }
    }
    fn u_bounds(&self) -> (f64, f64) {
        match self {
            Kind::Sin => (SIN_LO, SIN_HI),
            Kind::Exp => (EXP_LO.ln(), EXP_HI.ln()),
        }
    }
    fn min_sep_u(&self) -> f64 {
        match self {
            Kind::Sin => MIN_SEP_SIN,
            Kind::Exp => MIN_SEP_EXP_LOG,
        }
    }
    fn col(&self, x: &[f64], w: f64) -> Vec<f64> {
        match self {
            Kind::Sin => x.iter().map(|&xi| (w * xi).sin()).collect(),
            Kind::Exp => x.iter().map(|&xi| (-w * xi).exp()).collect(),
        }
    }
}

/// Subtract projections onto an orthonormal basis, twice
/// (re-orthogonalisation: DGKS twice-is-enough, keeps Q orthonormal
/// to ~eps even for ill-conditioned column sets).
fn orth_against(v: &mut [f64], qlist: &[Vec<f64>]) {
    for _ in 0..2 {
        for q in qlist {
            let d: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
            for i in 0..v.len() {
                v[i] -= d * q[i];
            }
        }
    }
}

/// SVD-truncated (1e-13 relative, as in the ESPRIT/Prony arms) linear
/// amplitudes at `freqs`, plus the actual residual MSE of that fit.
/// Used for final/stage profile MSEs and the refined p0 amps so the
/// arms are comparable.
fn amps_and_mse(x: &[f64], y: &[f64], kind: Kind, freqs: &[f64]) -> (Vec<f64>, f64) {
    let amps = match kind {
        Kind::Sin => sin_amps(x, y, freqs, false).0,
        Kind::Exp => exp_amps(x, y, freqs).0,
    };
    let mut sse = 0.0f64;
    for i in 0..x.len() {
        let mut fit = 0.0f64;
        for (j, &w) in freqs.iter().enumerate() {
            fit += amps[j] * match kind {
                Kind::Sin => (w * x[i]).sin(),
                Kind::Exp => (-w * x[i]).exp(),
            };
        }
        let r = y[i] - fit;
        sse += r * r;
    }
    (amps, sse / x.len() as f64)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}

/// Deflation threshold (relative residual column norm) for the
/// leave-one-out orthonormal bases; env HIGHPROF_DEFLATE, default 1e-12.
fn deflate_rel() -> f64 {
    use std::sync::OnceLock;
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("HIGHPROF_DEFLATE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1e-12)
    })
}

/// Profile state: stored basis columns (one per frequency). Per
/// coordinate, an orthonormal basis of the OTHER columns is built
/// once; trials then cost O(mK) (see header).
struct Profile<'a> {
    x: &'a [f64],
    y: &'a [f64],
    kind: Kind,
    k: usize,
    cols: Vec<Vec<f64>>,
    freqs: Vec<f64>,
    evals: usize,
}

impl<'a> Profile<'a> {
    fn new(x: &'a [f64], y: &'a [f64], kind: Kind, freqs0: &[f64]) -> Profile<'a> {
        let k = freqs0.len();
        let mut freqs = freqs0.to_vec();
        freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cols: Vec<Vec<f64>> = freqs.iter().map(|&w| kind.col(x, w)).collect();
        Profile {
            x,
            y,
            kind,
            k,
            cols,
            freqs,
            evals: 0,
        }
    }

    /// Orthonormal basis of all columns EXCEPT j (MGS + reorth.;
    /// columns with residual norm <= deflate_rel() * own norm are deflated),
    /// the residual r of y after projection off that basis, and
    /// ||r||^2 (the SSE with coordinate j removed entirely).
    fn basis_others(&self, j: usize) -> (Vec<Vec<f64>>, Vec<f64>, f64) {
        let mut qlist: Vec<Vec<f64>> = Vec::with_capacity(self.k - 1);
        for i in 0..self.k {
            if i == j {
                continue;
            }
            let c = &self.cols[i];
            let orig = dot(c, c).sqrt();
            let mut v = c.clone();
            orth_against(&mut v, &qlist);
            let nrm = dot(&v, &v).sqrt();
            if nrm > deflate_rel() * orig && nrm > 0.0 {
                for t in v.iter_mut() {
                    *t /= nrm;
                }
                qlist.push(v);
            }
        }
        let mut r = self.y.to_vec();
        orth_against(&mut r, &qlist);
        let sse_others = dot(&r, &r);
        (qlist, r, sse_others)
    }

    /// Profile SSE with coordinate j replaced by w, given the
    /// prebuilt others-basis (qlist, r, sse_others from
    /// `basis_others`). Counts one trial eval. +INF for
    /// out-of-bounds / near-duplicate trials; a trial column that is
    /// numerically dependent on the others adds nothing and scores
    /// sse_others (deflation), exactly as in the basis build.
    fn try_sse(&mut self, j: usize, w: f64, qlist: &[Vec<f64>], r: &[f64], sse_others: f64) -> f64 {
        self.evals += 1;
        let (ulo, uhi) = self.kind.u_bounds();
        let u = self.kind.to_u(w);
        if !w.is_finite() || u < ulo || u > uhi {
            return f64::INFINITY;
        }
        let sep = self.kind.min_sep_u();
        for (i, &wi) in self.freqs.iter().enumerate() {
            if i != j && (u - self.kind.to_u(wi)).abs() < sep {
                return f64::INFINITY;
            }
        }
        let mut v = self.kind.col(self.x, w);
        let vnorm = dot(&v, &v).sqrt();
        orth_against(&mut v, qlist);
        let nv2 = dot(&v, &v);
        if !(nv2 > (deflate_rel() * vnorm) * (deflate_rel() * vnorm)) || nv2 <= 0.0 {
            return sse_others;
        }
        // Explicit residual: SSE = ||r - alpha*v_perp||^2 formed
        // directly (no gain subtraction — see header).
        let alpha = dot(&v, r) / nv2;
        let sse: f64 = r
            .iter()
            .zip(v.iter())
            .map(|(ri, vi)| {
                let e = ri - alpha * vi;
                e * e
            })
            .sum();
        if !sse.is_finite() {
            return f64::INFINITY;
        }
        sse
    }

    /// Accept w for coordinate j: replace the stored column.
    fn accept(&mut self, j: usize, w: f64) {
        self.cols[j] = self.kind.col(self.x, w);
        self.freqs[j] = w;
    }

    /// Re-sort columns with their frequencies (between stages).
    fn resort(&mut self) {
        let mut idx: Vec<usize> = (0..self.k).collect();
        idx.sort_by(|&a, &b| self.freqs[a].partial_cmp(&self.freqs[b]).unwrap());
        self.freqs = idx.iter().map(|&i| self.freqs[i]).collect();
        self.cols = idx.iter().map(|&i| self.cols[i].clone()).collect();
    }
}

struct Stage {
    half_sin: f64,
    half_exp_log: f64,
    scan: usize,
    golden: usize, // total trial evals in the golden call (incl. 2 interior)
}

struct RefineCfg {
    name: String,
    stages: Vec<Stage>,
}

fn refine_cfg() -> RefineCfg {
    match std::env::var("HIGHPROF_MODE").ok().as_deref() {
        Some("prompt") => RefineCfg {
            name: "prompt".into(),
            stages: vec![
                Stage { half_sin: 0.75, half_exp_log: 0.25, scan: 0, golden: 6 },
                Stage { half_sin: 0.15, half_exp_log: 0.05, scan: 0, golden: 6 },
            ],
        },
        Some("generous") => RefineCfg {
            name: "generous".into(),
            stages: vec![
                Stage { half_sin: 2.5, half_exp_log: 0.7, scan: 13, golden: 12 },
                Stage { half_sin: 0.5, half_exp_log: 0.18, scan: 0, golden: 12 },
                Stage { half_sin: 0.1, half_exp_log: 0.04, scan: 0, golden: 12 },
                Stage { half_sin: 0.02, half_exp_log: 0.01, scan: 0, golden: 12 },
            ],
        },
        _ => RefineCfg {
            name: "scan".into(),
            stages: vec![
                Stage { half_sin: 1.5, half_exp_log: 0.45, scan: 7, golden: 6 },
                Stage { half_sin: 0.35, half_exp_log: 0.12, scan: 0, golden: 8 },
                Stage { half_sin: 0.08, half_exp_log: 0.03, scan: 0, golden: 8 },
            ],
        },
    }
}

fn evals_per_coord(cfg: &RefineCfg) -> usize {
    // per coordinate per stage: 1 incumbent eval + scan + golden evals
    cfg.stages.iter().map(|s| 1 + s.scan + s.golden).sum()
}

struct Refined {
    comps: Vec<(f64, f64)>,
    freqs: Vec<f64>,
    amps: Vec<f64>,
    init_mse: f64,  // SVD-amp residual MSE at the start frequencies
    final_mse: f64, // SVD-amp residual MSE at the refined frequencies
    stage_mse: Vec<f64>, // SVD-amp residual MSE after each stage
    evals: usize,
}

/// Coordinate refinement of all K frequencies. `freqs0` need not be
/// sorted. Returns refined (amp, freq) components sorted by frequency.
fn profile_refine(x: &[f64], y: &[f64], kind: Kind, freqs0: &[f64], cfg: &RefineCfg) -> Refined {
    let mut prof = Profile::new(x, y, kind, freqs0);
    let (_, init_mse) = amps_and_mse(x, y, kind, &prof.freqs);
    let (ulo, uhi) = kind.u_bounds();
    let gr = (5.0f64.sqrt() - 1.0) / 2.0;
    let mut stage_mse = Vec::new();

    for stage in &cfg.stages {
        let half = match kind {
            Kind::Sin => stage.half_sin,
            Kind::Exp => stage.half_exp_log,
        };
        for j in 0..prof.k {
            // Leave-one-out basis for the other columns (built once
            // per coordinate; all trials below reuse it).
            let (qlist, r_others, sse_others) = prof.basis_others(j);
            // Best-tracked candidate for this coordinate (incumbent first).
            let w_inc = prof.freqs[j];
            let u_inc = kind.to_u(w_inc);
            let mut best_u = u_inc;
            let mut best_sse = prof.try_sse(j, w_inc, &qlist, &r_others, sse_others);
            let inc_sse = best_sse;

            let lo = (u_inc - half).max(ulo);
            let hi = (u_inc + half).min(uhi);
            if hi <= lo {
                continue;
            }
            // Optional coarse scan: golden-section inside the best cell.
            let (mut glo, mut ghi) = (lo, hi);
            if stage.scan >= 3 {
                let n = stage.scan;
                let mut scan_u: Vec<f64> = Vec::with_capacity(n);
                let mut scan_s: Vec<f64> = Vec::with_capacity(n);
                for i in 0..n {
                    let u = lo + (hi - lo) * i as f64 / (n - 1) as f64;
                    let s = prof.try_sse(j, kind.from_u(u), &qlist, &r_others, sse_others);
                    if s < best_sse {
                        best_sse = s;
                        best_u = u;
                    }
                    scan_u.push(u);
                    scan_s.push(s);
                }
                let bi = scan_s
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                glo = if bi > 0 { scan_u[bi - 1] } else { lo };
                ghi = if bi + 1 < n { scan_u[bi + 1] } else { hi };
            }
            // Golden section on [glo, ghi] with a fixed trial budget.
            if stage.golden >= 2 && ghi > glo {
                let mut budget = stage.golden;
                let trial = |prof: &mut Profile, u: f64, best_u: &mut f64, best_sse: &mut f64| -> f64 {
                    let s = prof.try_sse(j, kind.from_u(u), &qlist, &r_others, sse_others);
                    if s < *best_sse {
                        *best_sse = s;
                        *best_u = u;
                    }
                    s
                };
                let mut a = glo;
                let mut b = ghi;
                let mut c = b - gr * (b - a);
                let mut d = a + gr * (b - a);
                let mut fc = trial(&mut prof, c, &mut best_u, &mut best_sse);
                budget -= 1;
                let mut fd = trial(&mut prof, d, &mut best_u, &mut best_sse);
                budget -= 1;
                while budget > 0 && b > a {
                    if fc < fd {
                        b = d;
                        d = c;
                        fd = fc;
                        c = b - gr * (b - a);
                        fc = trial(&mut prof, c, &mut best_u, &mut best_sse);
                    } else {
                        a = c;
                        c = d;
                        fc = fd;
                        d = a + gr * (b - a);
                        fd = trial(&mut prof, d, &mut best_u, &mut best_sse);
                    }
                    budget -= 1;
                }
            }
            // Accept only strict improvements over the incumbent.
            if best_sse < inc_sse && (best_u - u_inc).abs() > 1e-15 {
                prof.accept(j, kind.from_u(best_u));
            }
        }
        prof.resort();
        let (_, mse) = amps_and_mse(x, y, kind, &prof.freqs);
        stage_mse.push(mse);
    }
    let (amps, final_mse) = amps_and_mse(x, y, kind, &prof.freqs);
    let mut comps: Vec<(f64, f64)> = amps.iter().cloned().zip(prof.freqs.iter().cloned()).collect();
    comps.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    Refined {
        comps,
        freqs: prof.freqs.clone(),
        amps,
        init_mse,
        final_mse,
        stage_mse,
        evals: prof.evals,
    }
}

/// Leave-one-out diagnostic (untimed, not part of the estimator):
/// median over j of (profile SSE with coordinate j removed)/m at the
/// given frequencies, using the same orthonormal-projection machinery.
fn loo_median_mse(x: &[f64], y: &[f64], kind: Kind, freqs: &[f64]) -> f64 {
    let prof = Profile::new(x, y, kind, freqs);
    let vals: Vec<f64> = (0..prof.k).map(|j| prof.basis_others(j).2 / x.len() as f64).collect();
    median(&vals)
}

// --------------------------------------------------------------------- fits

#[derive(Clone)]
struct FitRec {
    wall_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    perm_err: f64,
    gate: bool,
    loss_gate: bool,
}

/// Single-rep fit (steps are deterministic unless the 500 ms cap
/// truncates; wall is then ~the cap). Copied semantics from
/// spectral_highk's run_fit_raw with reps=1.
fn run_fit(
    model: &symbfitrs::Model,
    x: &[f64],
    y: &[f64],
    theta_true: &[f64],
    p0: &[f64],
    k: usize,
    budget_ms: f64,
) -> FitRec {
    let (tru_comps, _) = theta_comps(theta_true, k, false);
    let opts = FitOptions { budget_ms, ..Default::default() };
    let data = Data {
        x: vec![x.to_vec()],
        y: y.to_vec(),
        w: None,
        p0: Some(p0.to_vec()),
    };
    let t0 = Instant::now();
    let r = model.fit(data, &opts).unwrap();
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    let (comps, _) = theta_comps(&r.params, k, false);
    let perm_err = best_match_err(&comps, &tru_comps, 0.0);
    let loss_gate = r.loss <= 1e-16;
    FitRec {
        wall_ms: wall,
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        perm_err,
        gate: loss_gate && perm_err <= 1e-4,
        loss_gate,
    }
}

fn est_reps(k: usize) -> usize {
    if k >= 32 { 5 } else if k >= 16 { 7 } else { 20 }
}

fn print_arm(label: &str, recs: &[FitRec], est_med: f64) {
    let walls: Vec<f64> = recs.iter().map(|r| r.wall_ms).collect();
    let steps: Vec<f64> = recs.iter().map(|r| r.steps as f64).collect();
    let losses: Vec<f64> = recs.iter().map(|r| r.loss).collect();
    let perrs: Vec<f64> = recs.iter().map(|r| r.perm_err).collect();
    let gate = recs.iter().filter(|r| r.gate).count();
    let lgate = recs.iter().filter(|r| r.loss_gate).count();
    let est_txt = if est_med > 0.0 {
        format!(" estmed {:.3}ms totmed {:.3}ms", est_med, median(&walls) + est_med)
    } else {
        String::new()
    };
    println!(
        "  {:<26} gate {}/{} lossGate {}/{} medsteps {:>7.0} medwall {:10.3}ms{} medloss {:11.3e} medperr {:9.2e}",
        label,
        gate,
        recs.len(),
        lgate,
        recs.len(),
        median(&steps),
        median(&walls),
        est_txt,
        median(&losses),
        median(&perrs)
    );
}

// ---------------------------------------------------------------------- main

struct Dataset {
    kind: Kind,
    p: usize,
    k: usize,
    seed: u64,
    case_near: Case,
    case_far: Case,
    // estimator outputs
    esp_comps: Vec<(f64, f64)>,
    esp_ms: f64,
    valid_roots: usize,
    accepted_roots: usize,
    fallback: bool,
    refined: Refined,
    refine_ms: f64,
    // fit records (filled unless est-only)
    fit_near: Option<FitRec>,
    fit_far: Option<FitRec>,
    fit_esp: Option<FitRec>,
    fit_ref: Option<FitRec>,
}

fn main() {
    let cfg = refine_cfg();
    let est_only = std::env::var("HIGHPROF_EST_ONLY").is_ok();
    let seeds: Vec<u64> = match std::env::var("HIGHPROF_SEEDS") {
        Ok(s) => s.split(',').filter_map(|t| t.trim().parse().ok()).collect(),
        Err(_) => (101..=105).collect(),
    };
    if seeds.is_empty() {
        eprintln!("highkprofile: no seeds parsed");
        std::process::exit(2);
    }
    println!("== highkprofile: PROFILE-LIKELIHOOD COORDINATE REFINEMENT vs ESPRIT/Prony at high K ==");
    println!(
        "mode={} stages={} evals/coord~{} (xK per dataset); est_only={}",
        cfg.name,
        cfg.stages.len(),
        evals_per_coord(&cfg),
        est_only
    );
    println!("seeds={seeds:?} (fixed); cases sin/exp p=32 (K=16,m=128), p=64 (K=32,m=256), near+far starts");
    println!("estimator: ESPRIT(sin)/Prony(exp) start (spectral_highk code) -> coordinate golden-section on profile SSE,");
    println!("  amplitudes exact by leave-one-out orthonormal projection per trial (see header).");
    println!("gate (fits): loss<=1e-16 AND best-perm param err<=1e-4, fit budget {}ms; estimator wall reported separately.\n", FIT_BUDGET_MS as i64);

    let mut datasets: Vec<Dataset> = Vec::new();

    for &(kind, p) in &[
        (Kind::Sin, 32usize),
        (Kind::Sin, 64),
        (Kind::Exp, 32),
        (Kind::Exp, 64),
    ] {
        let k = p / 2;
        let m = 64.max(4 * p);
        println!(
            "--- {} K={} p={} m={} ({} seeds) ---",
            kind.label(),
            k,
            p,
            m,
            seeds.len()
        );
        // Estimator diagnostics collectors
        let (mut d_esp_freq, mut d_ref_freq, mut d_esp_comp, mut d_ref_comp) =
            (vec![], vec![], vec![], vec![]);
        let (mut d_esp_ms, mut d_ref_ms, mut d_valid, mut d_acc) = (vec![], vec![], vec![], vec![]);
        let (mut d_init_mse, mut d_final_mse) = (vec![], vec![]);
        let (mut d_diag_esp, mut d_diag_ref) = (vec![], vec![]);
        let mut d_stage_mse: Vec<Vec<f64>> = Vec::new();
        let mut d_evals: Vec<f64> = Vec::new();
        let mut n_fallback = 0usize;
        let (mut esp_freq_gate, mut ref_freq_gate) = (0usize, 0usize);
        let (mut esp_comp_gate, mut ref_comp_gate) = (0usize, 0usize);

        let model_expr = match kind {
            Kind::Sin => sin_mixture(p, true, seeds[0]).expr.clone(),
            Kind::Exp => exp_mixture(p, true, seeds[0]).expr.clone(),
        };
        let model = if est_only {
            None
        } else {
            Some(compile(&model_expr, &["x".to_string()], None).unwrap())
        };

        for &seed in &seeds {
            let (case_near, case_far) = match kind {
                Kind::Sin => (sin_mixture(p, true, seed), sin_mixture(p, false, seed)),
                Kind::Exp => (exp_mixture(p, true, seed), exp_mixture(p, false, seed)),
            };
            debug_assert_eq!(case_near.theta_true, case_far.theta_true);
            debug_assert_eq!(case_near.y, case_far.y);
            let (tru_comps, _) = theta_comps(&case_near.theta_true, k, false);

            // --- ESPRIT (sin) / Prony (exp) start, timed by repetition
            let (est, esp_ms) = match kind {
                Kind::Sin => timed_est(
                    || estimate_sin_esprit(&case_near.x, &case_near.y, k, false),
                    est_reps(k),
                ),
                Kind::Exp => timed_est(|| estimate_exp_prony(&case_near.x, &case_near.y, k), est_reps(k)),
            };
            if est.fallback {
                n_fallback += 1;
            }
            let esp_freq_err = best_match_err(&freq_only(&est.comps), &freq_only(&tru_comps), 0.0);
            let esp_comp_err = best_match_err(&est.comps, &tru_comps, 0.0);
            if esp_freq_err <= 1e-4 {
                esp_freq_gate += 1;
            }
            if esp_comp_err <= 1e-4 {
                esp_comp_gate += 1;
            }

            // --- Profile refinement, timed by repetition (3 reps)
            let freqs0: Vec<f64> = est.comps.iter().map(|c| c.1).collect();
            let reps_ref = 3usize;
            let refined_first = profile_refine(&case_near.x, &case_near.y, kind, &freqs0, &cfg);
            let t0 = Instant::now();
            for _ in 1..reps_ref {
                let _ = profile_refine(&case_near.x, &case_near.y, kind, &freqs0, &cfg);
            }
            let refine_ms = t0.elapsed().as_secs_f64() * 1e3 / reps_ref as f64;
            let refined = refined_first;
            let ref_freq_err = best_match_err(&freq_only(&refined.comps), &freq_only(&tru_comps), 0.0);
            let ref_comp_err = best_match_err(&refined.comps, &tru_comps, 0.0);
            if ref_freq_err <= 1e-4 {
                ref_freq_gate += 1;
            }
            if ref_comp_err <= 1e-4 {
                ref_comp_gate += 1;
            }

            println!(
                "  {} seed={} valid {}/{} acc {} fb {} | freqErr esp {:.3e} -> ref {:.3e} | compErr esp {:.3e} -> ref {:.3e} | profileMSE {:.3e} -> {:.3e} | evals {} | esp {:.3}ms ref {:.2}ms",
                kind.label(),
                seed,
                est.valid_roots,
                k,
                est.accepted_roots,
                if est.fallback { 1 } else { 0 },
                esp_freq_err,
                ref_freq_err,
                esp_comp_err,
                ref_comp_err,
                refined.init_mse,
                refined.final_mse,
                refined.evals,
                esp_ms,
                refine_ms
            );

            d_esp_freq.push(esp_freq_err);
            d_ref_freq.push(ref_freq_err);
            d_esp_comp.push(esp_comp_err);
            d_ref_comp.push(ref_comp_err);
            d_esp_ms.push(esp_ms);
            d_ref_ms.push(refine_ms);
            d_valid.push(est.valid_roots as f64);
            d_acc.push(est.accepted_roots as f64);
            d_init_mse.push(refined.init_mse);
            d_final_mse.push(refined.final_mse);
            d_diag_esp.push(loo_median_mse(&case_near.x, &case_near.y, kind, &freqs0));
            d_diag_ref.push(loo_median_mse(&case_near.x, &case_near.y, kind, &refined.freqs));
            d_stage_mse.push(refined.stage_mse.clone());
            d_evals.push(refined.evals as f64);

            // --- Fits (500 ms budget), unless est-only
            let (mut fit_near, mut fit_far, mut fit_esp, mut fit_ref) = (None, None, None, None);
            if let Some(model) = &model {
                let p0_esp = comps_to_p0(&est.comps, est.c, false);
                let p0_ref = comps_to_p0(&refined.comps, 0.0, false);
                fit_near = Some(run_fit(model, &case_near.x, &case_near.y, &case_near.theta_true, &case_near.p0, k, FIT_BUDGET_MS));
                fit_far = Some(run_fit(model, &case_far.x, &case_far.y, &case_far.theta_true, &case_far.p0, k, FIT_BUDGET_MS));
                fit_esp = Some(run_fit(model, &case_near.x, &case_near.y, &case_near.theta_true, &p0_esp, k, FIT_BUDGET_MS));
                fit_ref = Some(run_fit(model, &case_near.x, &case_near.y, &case_near.theta_true, &p0_ref, k, FIT_BUDGET_MS));
            }

            datasets.push(Dataset {
                kind,
                p,
                k,
                seed,
                case_near,
                case_far,
                esp_comps: est.comps.clone(),
                esp_ms,
                valid_roots: est.valid_roots,
                accepted_roots: est.accepted_roots,
                fallback: est.fallback,
                refined,
                refine_ms,
                fit_near,
                fit_far,
                fit_esp,
                fit_ref,
            });
        }

        let (mef, wef) = med_worst(&d_esp_freq);
        let (mrf, wrf) = med_worst(&d_ref_freq);
        let (mec, wec) = med_worst(&d_esp_comp);
        let (mrc, wrc) = med_worst(&d_ref_comp);
        println!(
            "  ESTIMATOR {} K={}: freqErr med {:.3e} [worst {:.3e}] -> med {:.3e} [worst {:.3e}] (<=1e-4: {}/{} -> {}/{}); compErr med {:.3e} [worst {:.3e}] -> med {:.3e} [worst {:.3e}] (<=1e-4: {}/{} -> {}/{}); validRoots med {:.0}/{} acc med {:.0} fallback {}/{}",
            kind.label(), k, mef, wef, mrf, wrf, esp_freq_gate, seeds.len(), ref_freq_gate, seeds.len(),
            mec, wec, mrc, wrc, esp_comp_gate, seeds.len(), ref_comp_gate, seeds.len(),
            median(&d_valid), k, median(&d_acc), n_fallback, seeds.len()
        );
        println!(
            "  ESTIMATOR {} K={}: profileMSE med {:.3e} -> {:.3e}; looMSE(others-only) med {:.3e} -> {:.3e}; espWall med {:.3}ms [max {:.3}] refineWall med {:.2}ms [max {:.2}] evals med {:.0} (expect ~{})",
            kind.label(), k, median(&d_init_mse), median(&d_final_mse), median(&d_diag_esp), median(&d_diag_ref),
            median(&d_esp_ms), d_esp_ms.iter().cloned().fold(0.0f64, f64::max),
            median(&d_ref_ms), d_ref_ms.iter().cloned().fold(0.0f64, f64::max),
            median(&d_evals), evals_per_coord(&cfg) * k
        );
        // Median stage-by-stage profile MSE
        let nstages = cfg.stages.len();
        let stage_line: Vec<String> = (0..nstages)
            .map(|s| {
                let vals: Vec<f64> = d_stage_mse.iter().filter_map(|v| v.get(s).cloned()).collect();
                format!("stage{} {:.3e}", s + 1, median(&vals))
            })
            .collect();
        println!("  ESTIMATOR {} K={}: profileMSE by stage: {} (init med {:.3e})", kind.label(), k, stage_line.join(" "), median(&d_init_mse));

        if !est_only {
            let ds: Vec<&Dataset> = datasets.iter().filter(|d| d.kind == kind && d.p == p).collect();
            let near: Vec<FitRec> = ds.iter().map(|d| d.fit_near.as_ref().unwrap().clone()).collect();
            let far: Vec<FitRec> = ds.iter().map(|d| d.fit_far.as_ref().unwrap().clone()).collect();
            let esp: Vec<FitRec> = ds.iter().map(|d| d.fit_esp.as_ref().unwrap().clone()).collect();
            let rfd: Vec<FitRec> = ds.iter().map(|d| d.fit_ref.as_ref().unwrap().clone()).collect();
            let esp_est_med = median(&ds.iter().map(|d| d.esp_ms).collect::<Vec<_>>());
            let ref_est_med = median(&ds.iter().map(|d| d.esp_ms + d.refine_ms).collect::<Vec<_>>());
            println!("  FITS {} p={} K={} m={} ({}ms budget, {} seeds):", kind.label(), p, k, m, FIT_BUDGET_MS as i64, seeds.len());
            print_arm("plain near", &near, 0.0);
            print_arm("plain far", &far, 0.0);
            print_arm("esprit/prony only", &esp, esp_est_med);
            print_arm("refined", &rfd, ref_est_med);
        }
        println!();
    }

    if est_only {
        println!("DONE highkprofile (est-only; no fits run)");
        return;
    }

    // ---- Class summary: 40 frontier records (near+far per dataset);
    // data-driven arms map onto both records of their dataset.
    let n_ds = datasets.len();
    let mut s_base = 0usize;
    let mut s_esp = 0usize;
    let mut s_ref = 0usize;
    let mut rescue_ref = 0usize;
    let mut lost_ref = 0usize;
    let mut rescue_esp = 0usize;
    let mut lost_esp = 0usize;
    let mut paired_ref: Vec<f64> = Vec::new(); // base wall / (ref fit + est) on common gate records
    let mut paired_esp: Vec<f64> = Vec::new();
    let mut base_walls: Vec<f64> = Vec::new();
    let mut ref_tot_walls: Vec<f64> = Vec::new();
    let mut esp_tot_walls: Vec<f64> = Vec::new();
    for d in &datasets {
        let est_ref = d.esp_ms + d.refine_ms;
        for (base, tag) in [(&d.fit_near, "near"), (&d.fit_far, "far")] {
            let _ = tag;
            let b = base.as_ref().unwrap();
            let e = d.fit_esp.as_ref().unwrap();
            let r = d.fit_ref.as_ref().unwrap();
            base_walls.push(b.wall_ms);
            esp_tot_walls.push(e.wall_ms + d.esp_ms);
            ref_tot_walls.push(r.wall_ms + est_ref);
            if b.gate {
                s_base += 1;
            }
            if e.gate {
                s_esp += 1;
            }
            if r.gate {
                s_ref += 1;
            }
            if !b.gate && r.gate {
                rescue_ref += 1;
            }
            if b.gate && !r.gate {
                lost_ref += 1;
            }
            if !b.gate && e.gate {
                rescue_esp += 1;
            }
            if b.gate && !e.gate {
                lost_esp += 1;
            }
            if b.gate && r.gate {
                paired_ref.push(b.wall_ms / (r.wall_ms + est_ref).max(1e-9));
            }
            if b.gate && e.gate {
                paired_esp.push(b.wall_ms / (e.wall_ms + d.esp_ms).max(1e-9));
            }
        }
    }
    let n_rec = 2 * n_ds;
    println!("== CLASS SUMMARY (frontier records: {} datasets x near/far = {} records) ==", n_ds, n_rec);
    println!("  S_plain {}/{}  S_esprit/prony {}/{} (delta {:+} vs plain; rescue {} lost {})", s_base, n_rec, s_esp, n_rec, s_esp as isize - s_base as isize, rescue_esp, lost_esp);
    println!("  S_refined {}/{} (delta {:+} vs plain; rescue {} lost {})", s_ref, n_rec, s_ref as isize - s_base as isize, rescue_ref, lost_ref);
    println!(
        "  median walls (records): plain {:.3}ms espritTot {:.3}ms refinedTot {:.3}ms (fits + estimator)",
        median(&base_walls), median(&esp_tot_walls), median(&ref_tot_walls)
    );
    let fmt_paired = |v: &[f64]| -> String {
        if v.len() >= 5 {
            format!("{:.2}x (common {})", median(v), v.len())
        } else {
            format!("n/a (common {})", v.len())
        }
    };
    println!("  paired speedup esprit vs plain (common gate): {}", fmt_paired(&paired_esp));
    println!("  paired speedup refined vs plain (common gate): {}", fmt_paired(&paired_ref));
    let ceiling = median(&base_walls) / median(&ref_tot_walls).max(1e-9);
    println!("  descriptive ceiling medBaseWall/medRefinedTotWall = {:.2}x (not a common-gate speedup)", ceiling);
    let speedup_pass = paired_ref.len() >= 5 && median(&paired_ref) >= 2.0 && s_ref >= s_base;
    let rescue_pass = s_ref > s_base && lost_ref == 0;
    if speedup_pass {
        println!("VERDICT vs 2x criterion: PASS (paired median {:.2}x >= 2.0, S {}/{} -> {}/{})", median(&paired_ref), s_base, n_rec, s_ref, n_rec);
    } else if rescue_pass {
        println!("VERDICT vs 2x criterion: NO speedup pass (paired: {}; common {}) BUT RESCUE PASS: S delta {:+} ({} rescued, {} lost) — frontier-S value, walls med plain {:.3}ms refinedTot {:.3}ms", fmt_paired(&paired_ref), paired_ref.len(), s_ref as isize - s_base as isize, rescue_ref, lost_ref, median(&base_walls), median(&ref_tot_walls));
    } else {
        println!("VERDICT vs 2x criterion: NO (S plain {}/{} esprit {}/{} refined {}/{}; rescue {} lost {}; paired refined {})", s_base, n_rec, s_esp, n_rec, s_ref, n_rec, rescue_ref, lost_ref, fmt_paired(&paired_ref));
    }
    println!("DONE highkprofile");
}
