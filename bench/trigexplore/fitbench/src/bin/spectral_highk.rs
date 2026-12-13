//! Spectral-start extension to panel/frontier sizes (Round 3 follow-up).
//!
//! Sibling result (spectral.rs, K=3/5): ESPRIT starts for sin mixtures gave
//! 31x/20x time-to-gate on K=5 crawls; Prony for exp mixtures 7.1x on K=3;
//! MP/periodogram were Rayleigh-limited on x in [0,1] and failed. This bench
//! asks whether the ESPRIT/Prony start idea survives at the sizes that matter
//! for the gate panel and frontier, and under noise. Nothing here edits
//! spectral.rs; the ESPRIT/Prony code below is copied from it (generators
//! copied from ../main.rs / spectral.rs) with the conditioning controls and
//! instrumentation noted inline. MP/PER are not re-run (already refuted).
//!
//! Classes (10 seeds/class, seeds 101..=110 as in spectral.rs):
//! (i)  panel-like sin p=8 (K=4) at m=64 and m=128, near and far starts;
//!      plus the analogous exp p=8 Prony classes (same m, near/far).
//! (ii) frontier-like sin p=32 (K=16, m=128) and p=64 (K=32, m=256), near
//!      starts; exp K=16/32 at the same m (near). m follows the panel rule
//!      max(64, 4p), with the m=128 override for p=8 in (i)/(iii).
//! (iii) noisy sin K=4, p=8, m=128: y += sigma * N(0,1), sigma in
//!      {1e-6,1e-4,1e-3,1e-2} (same seeded noise direction, scaled, per
//!      sigma). Noisy gate target replaces 1e-16 by a best-known reference:
//!      per seed, ref_loss/ref_params = argmin over long (2000 ms) fits from
//!      the near baseline start and from an oracle theta_true start on the
//!      noisy y (the spectral start is NOT used to define the reference).
//!      Noisy success = loss <= 1.05*ref_loss AND bottleneck param err
//!      vs the reference params <= 1e-4. Loss-gate-only counts are also
//!      printed (the param-vs-reference criterion is expected to bind in
//!      flat valleys / at high sigma). Exp Prony under noise is measured
//!      estimator-only at the same sigmas.
//! A rank-deficiency probe (estimator only) feeds assumed K with
//! 2K >= Hankel rows and wrong K at K=4, documenting the fallback.
//!
//! ESPRIT conditioning controls (high K, small m):
//! - Hankel size: L = m/2 rows, cols = m-L+1 (maximises min(L,cols), the
//!   binding dimension for a rank-2K subspace). Guard: if ord=2K >= L or
//!   ord >= cols (or m < ord+2), the U1 shift system would be
//!   underdetermined / the Hankel rank-deficient, so the estimator falls
//!   back to a deterministic farthest-first grid fill (40 fixed points on
//!   [0.5, 4*pi]) + amplitude solve; valid_roots=0, fallback counted.
//!   In the main classes ord/L = 8/32, 8/64, 32/64, 64/128 respectively.
//! - Rank cut: exactly 2K (K parsed from the expression, assumed known),
//!   as in spectral.rs. No adaptive threshold is applied; instead the
//!   singular-value diagnostics (smallest retained s_{2K-1}/s_0, first
//!   discarded s_{2K}/s_0, their ratio, and log10 cond of the shift matrix
//!   U1) are recorded per seed so ill-conditioning at the cut is visible.
//! - Shift solve: one SVD of U1 reused for all ord right-hand sides
//!   (spectral.rs re-factored per column; same 1e-13-relative truncated
//!   LS solution, far cheaper at ord=64).
//! - Unit-circle filter: accept root z only if Im(z)>0 (angle>1e-9),
//!   | |z|-1 | < 0.25, freq=angle/h in [0.2, 4*pi+0.5]; "valid" counts
//!   the stricter | |z|-1 | < 0.1. Eigenvalues of the real Phi come in
//!   conjugate pairs, so accepted <= K always; missing terms (a pair gone
//!   real/spurious) are grid-filled. Accepted/valid medians are printed.
//! - Amplitudes: joint linear LS (SVD truncate 1e-13 relative, as in
//!   spectral.rs). The sin-basis log10 condition number at the estimated
//!   freqs is recorded as a diagnostic (not part of the timed estimator).
//! Prony conditioning: per-stride companion eigenvalues, roots accepted
//! only if near-real in (0.02,1) (rates then in [0.01,50]); stride in
//! {1,2,4,8} picked by full-data residual (copied unchanged from
//! spectral.rs); missing rates log-grid filled on [0.3,6].
//!
//! Determinism: estimators use fixed grids and deterministic SVD/eig;
//! no RNG and no clock dependence inside an estimate (timing is only
//! measured around it). Bench-side truth/noise generation uses the
//! seeded xorshift/Box-Muller copied from fitbench, so runs reproduce.
//!
//! Budgets: LONG = 2000 ms (fits that crawl past it are censored at the
//! cap and counted as gate failures; reps break after the first rep if
//! wall > 80 ms since step counts are deterministic), plus the required
//! gate-like caps 5 ms and 25 ms. Spectral totals add measured estimator
//! time (median of R reps per seed; R=20 for K=4, 7 for K=16, 5 for K=32).
//! Clean gate: loss <= 1e-16 AND bottleneck param err vs truth <= 1e-4.
//! 2x criterion (printed at the end): a class "meets 2x" iff >=5 seeds are
//! gate-successful under BOTH starts in the long regime and the paired
//! median speedup (base wall)/(spec wall + estimator) on common successes
//! is >= 2. The fit-free ceiling base_medwall/est_medwall is also printed:
//! < 2 means 2x is impossible even if the spectral fit were free.

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::{compile, Data, FitOptions};

const LONG_MS: f64 = 2000.0;
const CAPS: [f64; 2] = [5.0, 25.0];

// ---------------------------------------------------------------- generators
// Copied from ../main.rs (fitbench) / spectral.rs so problems/starts match;
// only change: explicit m override (theta/p0 RNG sequence unchanged by m).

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

#[allow(dead_code)] // name kept for parity with the fitbench generators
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

fn sin_mixture_m(p: usize, near: bool, seed: u64, m: usize) -> Case {
    let k = p / 2;
    let odd = p % 2 == 1;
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
                let width = if j % 2 == 0 && !(odd && j == p - 1) {
                    3.0
                } else if odd && j == p - 1 {
                    1.0
                } else {
                    4.0 * std::f64::consts::PI - 1.0
                };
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
        name: format!("sin_mixture p={p} m={m} {}", if near { "near" } else { "far" }),
        expr,
        x,
        y,
        p0,
        theta_true,
    }
}

fn exp_mixture_m(p: usize, near: bool, seed: u64, m: usize) -> Case {
    let k = p / 2;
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
        name: format!("exp_mixture p={p} m={m} {}", if near { "near" } else { "far" }),
        expr,
        x,
        y,
        p0,
        theta_true,
    }
}

// ------------------------------------------------------------------- helpers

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

/// Exact bottleneck (minimise the max per-component max(|da|,|db|)) assignment
/// by threshold + bipartite matching. spectral.rs used a pruned permutation
/// recursion, feasible at K<=5 but factorial at K=16/32; same optimum here.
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
    sin_amps_eps(x, y, freqs, include_const, 1e-13)
}

fn sin_amps_eps(
    x: &[f64],
    y: &[f64],
    freqs: &[f64],
    include_const: bool,
    eps_rel: f64,
) -> (Vec<f64>, f64) {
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
    let sol = solve_ls_eps(&a, y, eps_rel);
    let c = if include_const && ncol > 0 { sol[ncol - 1] } else { 0.0 };
    (sol[..freqs.len()].to_vec(), c)
}

fn sin_residual(x: &[f64], y: &[f64], comps: &[(f64, f64)], c: f64) -> Vec<f64> {
    x.iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            let mut s = c;
            for &(a, w) in comps {
                s += a * (w * xi).sin();
            }
            yi - s
        })
        .collect()
}

fn mse_of(resid: &[f64]) -> f64 {
    resid.iter().map(|r| r * r).sum::<f64>() / resid.len() as f64
}

fn sin_basis_log10cond(x: &[f64], freqs: &[f64]) -> f64 {
    if freqs.len() <= 1 {
        return 0.0;
    }
    let m = x.len();
    let mut a = DMatrix::<f64>::zeros(m, freqs.len());
    for (j, &w) in freqs.iter().enumerate() {
        for i in 0..m {
            a[(i, j)] = (w * x[i]).sin();
        }
    }
    let sv = a.svd(false, false).singular_values;
    let smax = sv.iter().cloned().fold(0.0f64, f64::max);
    let smin = sv.iter().cloned().fold(f64::INFINITY, f64::min);
    if !(smin > 0.0) || smax <= 0.0 {
        f64::INFINITY
    } else {
        (smax / smin).log10()
    }
}

fn exp_basis_log10cond(x: &[f64], rates: &[f64]) -> f64 {
    if rates.len() <= 1 {
        return 0.0;
    }
    let m = x.len();
    let mut a = DMatrix::<f64>::zeros(m, rates.len());
    for (j, &b) in rates.iter().enumerate() {
        for i in 0..m {
            a[(i, j)] = (-b * x[i]).exp();
        }
    }
    let sv = a.svd(false, false).singular_values;
    let smax = sv.iter().cloned().fold(0.0f64, f64::max);
    let smin = sv.iter().cloned().fold(f64::INFINITY, f64::min);
    if !(smin > 0.0) || smax <= 0.0 {
        f64::INFINITY
    } else {
        (smax / smin).log10()
    }
}

fn min_sep(sorted: &[f64]) -> f64 {
    if sorted.len() < 2 {
        return f64::INFINITY;
    }
    sorted.windows(2).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min)
}

// ---------------------------------------------------------------- estimators

struct Est {
    comps: Vec<(f64, f64)>,
    c: f64,
    valid_roots: usize,
    accepted_roots: usize,
    stride: usize,
    fallback: bool,
    sv_last: f64,     // s_{ord-1}/s_0 (smallest retained), 0 if n/a
    sv_disc: f64,     // s_{ord}/s_0 (first discarded), 0 if n/a
    sv_gap: f64,      // s_{ord-1}/s_{ord}
    log10_cond_u1: f64,
}

const W_LO: f64 = 0.5;
const W_HI: f64 = 4.0 * std::f64::consts::PI;

/// ESPRIT copied from spectral.rs, plus: rank guard (ord >= Hankel rows/cols
/// -> grid fallback instead of an underdetermined shift solve / panic),
/// one reused U1 SVD for all shift right-hand sides, and singular-value /
/// acceptance diagnostics recorded in Est.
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
            stride: 1,
            fallback: true,
            sv_last: 0.0,
            sv_disc: 0.0,
            sv_gap: 0.0,
            log10_cond_u1: 0.0,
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
    let (sv_last, sv_disc, sv_gap) = {
        let sv = &svd.singular_values;
        let s0 = if sv.len() > 0 { sv[0] } else { 0.0 };
        if s0 > 0.0 && sv.len() > ord {
            let last = sv[ord - 1] / s0;
            let disc = sv[ord] / s0;
            let gap = if disc > 0.0 { sv[ord - 1] / disc } else { f64::INFINITY };
            (last, disc, gap)
        } else {
            (0.0, 0.0, 0.0)
        }
    };
    let u = match &svd.u {
        Some(u) => u.clone(),
        None => return fallback(x, y),
    };
    let uk: DMatrix<f64> = u.view((0, 0), (l, ord)).clone_owned();
    let u1: DMatrix<f64> = uk.view((0, 0), (l - 1, ord)).clone_owned();
    let u2: DMatrix<f64> = uk.view((1, 0), (l - 1, ord)).clone_owned();
    // One SVD of U1 reused for every column (same truncated-LS solution as
    // spectral.rs's per-column re-factorisation).
    let u1_svd = u1.clone().svd(true, true);
    let usmax = u1_svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
    let usmin = u1_svd.singular_values.iter().cloned().fold(f64::INFINITY, f64::min);
    let log10_cond_u1 = if usmin > 0.0 && usmax > 0.0 {
        (usmax / usmin).log10()
    } else {
        f64::INFINITY
    };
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
        stride: 1,
        fallback: false,
        sv_last,
        sv_disc,
        sv_gap,
        log10_cond_u1,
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

/// Prony copied unchanged from spectral.rs.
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
        stride,
        fallback: stride == 0,
        sv_last: 0.0,
        sv_disc: 0.0,
        sv_gap: 0.0,
        log10_cond_u1: 0.0,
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

fn est_reps(k: usize) -> usize {
    if k >= 32 {
        5
    } else if k >= 16 {
        7
    } else {
        20
    }
}

// --------------------------------------------------------------------- fits

struct FitRec {
    wall_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    perm_err: f64,      // vs truth
    perm_err_ref: f64,  // vs noisy reference params (clean: = perm_err)
    loss_ref_ratio: f64, // noisy: loss/ref_loss (clean: 1)
    gate: bool,
    loss_gate: bool,
    params: Vec<f64>,
}

fn run_fit_raw(
    model: &symbfitrs::Model,
    x: &[f64],
    y: &[f64],
    theta_true: &[f64],
    p0: &[f64],
    k: usize,
    odd: bool,
    budget_ms: f64,
    reps: usize,
) -> FitRec {
    let (tru_comps, tru_c) = theta_comps(theta_true, k, odd);
    let opts = FitOptions { budget_ms, ..Default::default() };
    let mut walls = Vec::new();
    let mut last = None;
    for _ in 0..reps {
        let data = Data {
            x: vec![x.to_vec()],
            y: y.to_vec(),
            w: None,
            p0: Some(p0.to_vec()),
        };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        walls.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(r);
        if walls[0] > 80.0 {
            break; // slow fit: one rep is enough (steps deterministic)
        }
    }
    let last = last.unwrap();
    let (comps, c) = theta_comps(&last.params, k, odd);
    let extra = if odd { (c - tru_c).abs() } else { 0.0 };
    let perm_err = best_match_err(&comps, &tru_comps, extra);
    let loss_gate = last.loss <= 1e-16;
    FitRec {
        wall_ms: median(&walls),
        steps: last.steps,
        nfev: last.nfev,
        loss: last.loss,
        perm_err,
        perm_err_ref: perm_err,
        loss_ref_ratio: 1.0,
        gate: loss_gate && perm_err <= 1e-4,
        loss_gate,
        params: last.params.clone(),
    }
}

struct Row {
    label: String,
    recs: Vec<FitRec>,
    est_ms: Vec<f64>,
}

fn fit_row(
    model: &symbfitrs::Model,
    x: &[f64],
    y: &[f64],
    theta_true: &[f64],
    p0s: &[Vec<f64>],
    k: usize,
    odd: bool,
    budget_ms: f64,
    reps: usize,
    label: String,
    est_ms: Vec<f64>,
) -> Row {
    let recs = p0s
        .iter()
        .map(|p0| run_fit_raw(model, x, y, theta_true, p0, k, odd, budget_ms, reps))
        .collect();
    Row { label, recs, est_ms }
}

impl Row {
    fn print_clean(&self) {
        let walls: Vec<f64> = self.recs.iter().map(|r| r.wall_ms).collect();
        let totals: Vec<f64> = self
            .recs
            .iter()
            .zip(&self.est_ms)
            .map(|(r, e)| r.wall_ms + e)
            .collect();
        let steps: Vec<f64> = self.recs.iter().map(|r| r.steps as f64).collect();
        let losses: Vec<f64> = self.recs.iter().map(|r| r.loss).collect();
        let perrs: Vec<f64> = self.recs.iter().map(|r| r.perm_err).collect();
        let succ = self.recs.iter().filter(|r| r.success_clean()).count();
        let est_txt = if self.est_ms.iter().any(|e| *e > 0.0) {
            format!(" (tot {:.3})", median(&totals))
        } else {
            String::new()
        };
        println!(
            "{:<38} medwall {:10.3} ms{}  medsteps {:>8.0}  medloss {:11.3e}  medperr {:9.2e}  gate {}/{}",
            self.label,
            median(&walls),
            est_txt,
            median(&steps),
            median(&losses),
            median(&perrs),
            succ,
            self.recs.len()
        );
    }
    fn print_noisy(&self) {
        let walls: Vec<f64> = self.recs.iter().map(|r| r.wall_ms).collect();
        let totals: Vec<f64> = self
            .recs
            .iter()
            .zip(&self.est_ms)
            .map(|(r, e)| r.wall_ms + e)
            .collect();
        let steps: Vec<f64> = self.recs.iter().map(|r| r.steps as f64).collect();
        let losses: Vec<f64> = self.recs.iter().map(|r| r.loss).collect();
        let ratios: Vec<f64> = self.recs.iter().map(|r| r.loss_ref_ratio).collect();
        let prefs: Vec<f64> = self.recs.iter().map(|r| r.perm_err_ref).collect();
        let ptru: Vec<f64> = self.recs.iter().map(|r| r.perm_err).collect();
        let lg = self.recs.iter().filter(|r| r.loss_gate).count();
        let succ = self.recs.iter().filter(|r| r.gate).count();
        let est_txt = if self.est_ms.iter().any(|e| *e > 0.0) {
            format!(" (tot {:.3})", median(&totals))
        } else {
            String::new()
        };
        println!(
            "{:<38} medwall {:9.3} ms{} medsteps {:>7.0} medloss {:11.3e} loss/ref {:.3} medperrRef {:9.2e} medperrTru {:9.2e} lossGate {}/{} gate {}/{}",
            self.label,
            median(&walls),
            est_txt,
            median(&steps),
            median(&losses),
            median(&ratios),
            median(&prefs),
            median(&ptru),
            lg,
            self.recs.len(),
            succ,
            self.recs.len()
        );
    }
    fn succ(&self) -> usize {
        self.recs.iter().filter(|r| r.gate).count()
    }
    fn med_wall(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.wall_ms).collect::<Vec<_>>())
    }
    fn med_est(&self) -> f64 {
        median(&self.est_ms)
    }
}

// Clean gate is stored in FitRec.gate at fit time (loss<=1e-16 && perm<=1e-4);
// Row::print_clean needs it per rec:
trait CleanGate {
    fn success_clean(&self) -> bool;
}
impl CleanGate for FitRec {
    fn success_clean(&self) -> bool {
        self.gate
    }
}

/// Paired median speedup on seeds where BOTH rows gate-succeed:
/// (base wall) / (spec wall + spec estimator). Returns (speedup, common n).
fn paired_speedup(base: &Row, spec: &Row) -> (Option<f64>, usize) {
    let ratios: Vec<f64> = base
        .recs
        .iter()
        .zip(spec.recs.iter().zip(&spec.est_ms))
        .filter(|(b, (s, _))| b.gate && s.gate)
        .map(|(b, (s, e))| b.wall_ms / (s.wall_ms + e).max(1e-9))
        .collect();
    let n = ratios.len();
    if n >= 5 {
        (Some(median(&ratios)), n)
    } else {
        (None, n)
    }
}

fn apply_noisy_gate(row: &mut Row, refs: &[(f64, Vec<f64>)], k: usize, odd: bool) {
    for (rec, (rloss, rparams)) in row.recs.iter_mut().zip(refs.iter()) {
        let (rcomps, rc) = theta_comps(rparams, k, odd);
        let (mcomps, mc) = theta_comps(&rec.params, k, odd);
        let extra = if odd { (mc - rc).abs() } else { 0.0 };
        rec.perm_err_ref = best_match_err(&mcomps, &rcomps, extra);
        rec.loss_ref_ratio = if *rloss > 0.0 {
            rec.loss / *rloss
        } else if rec.loss <= 1e-18 {
            1.0
        } else {
            f64::INFINITY
        };
        rec.loss_gate = rec.loss <= 1.05 * *rloss + 1e-18;
        rec.gate = rec.loss_gate && rec.perm_err_ref <= 1e-4;
    }
}

// ------------------------------------------------------------------ summary

struct Summary {
    label: String,
    regime: String,
    base_gate: usize,
    spec_gate: usize,
    n: usize,
    base_medwall: f64, // long regime (uncensored unless at cap); noisy: long near-ref wall
    est_med: f64,
    spec_medwall: f64, // same regime as `paired`
    paired: Option<f64>,
    common: usize,
}

fn summary_line(s: &Summary) -> String {
    let ceiling = s.base_medwall / s.est_med.max(1e-9);
    let paired_txt = match s.paired {
        Some(v) => format!("{v:.2}x"),
        None => format!("n/a (common {})", s.common),
    };
    let verdict = if let Some(v) = s.paired {
        if v >= 2.0 {
            "MET-2x"
        } else if ceiling < 2.0 {
            "BELOW (fit-free ceiling<2x)"
        } else {
            "BELOW-2x"
        }
    } else if ceiling < 2.0 {
        "IMPOSSIBLE (fit-free ceiling<2x)"
    } else {
        "NO-COMMON-GATE"
    };
    format!(
        "{:<44} [{:<14}] gate base {}/{} spec {}/{}  baseLong {:.3}ms est {:.3}ms specMed {:.3}ms paired {} ceiling {:.2}x  {}",
        s.label, s.regime, s.base_gate, s.n, s.spec_gate, s.n, s.base_medwall, s.est_med,
        s.spec_medwall, paired_txt, ceiling, verdict
    )
}

// ---------------------------------------------------------------------- main

fn main() {
    let seeds: Vec<u64> = (101..=110).collect();
    println!("== spectral-highK: ESPRIT/Prony starts at panel/frontier sizes + noise ==");
    println!("clean gate: loss<=1e-16 AND bottleneck perm-err<=1e-4; 10 seeds/class (101..=110)");
    println!("budgets: long {}ms, caps 5ms/25ms; spectral totals add estimator wall; estimators deterministic (fixed grids, no RNG)\n", LONG_MS as i64);

    // ---- geometry table (sin): Hankel rank headroom ----
    println!("--- geometry: ESPRIT Hankel (sin), L=m/2, ord=2K ---");
    for &(k, m) in &[(4usize, 64usize), (4, 128), (16, 128), (32, 256)] {
        let ord = 2 * k;
        let l = m / 2;
        let cols = m - l + 1;
        let head = l.min(cols) as isize - ord as isize;
        let status = if ord >= l || ord >= cols { "FALLBACK(ord>=rows)" } else { "ok" };
        println!(
            "sin K={k:<3} m={m:<4} ord={ord:<3} L={l:<4} cols={cols:<4} headroom min(L,cols)-ord={head:<4} ord/L={:.2} {}",
            ord as f64 / l as f64,
            status
        );
    }
    for &(k, m) in &[(4usize, 64usize), (4, 128), (16, 128), (32, 256)] {
        println!(
            "exp K={k:<3} m={m:<4} Prony stride1 eqs={:<4} unknowns={} (eqs/K={:.2}); strides 1/2/4/8 by residual",
            m - k,
            k,
            (m - k) as f64 / k as f64
        );
    }
    println!();

    let mut summaries: Vec<Summary> = Vec::new();

    // ============================ SIN CLEAN (i)+(ii) ============================
    println!("--- SIN ESPRIT clean: panel p=8 (K=4, m=64/128, near+far) and frontier p=32/64 (K=16/32, near) ---");
    for &(k, m, frontier) in &[(4usize, 64usize, false), (4, 128, false), (16, 128, true), (32, 256, true)] {
        let p = 2 * k;
        let model = compile(&sin_mixture_m(p, true, seeds[0], m).expr, &["x".to_string()], None).unwrap();
        // per-seed data + estimates
        let mut cases: Vec<Case> = Vec::new();
        let mut p0_far: Vec<Vec<f64>> = Vec::new();
        let mut p0_spec: Vec<Vec<f64>> = Vec::new();
        let mut estmss: Vec<f64> = Vec::new();
        let (mut d_perm, mut d_freq, mut d_init, mut d_valid, mut d_acc, mut d_svl, mut d_svd, mut d_gap, mut d_cond, mut d_amp, mut d_sep) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut n_fallback = 0usize;
        for &seed in &seeds {
            let case = sin_mixture_m(p, true, seed, m);
            let far = sin_mixture_m(p, false, seed, m);
            let (tru, _) = theta_comps(&case.theta_true, k, false);
            let (est, est_ms) = timed_est(|| estimate_sin_esprit(&case.x, &case.y, k, false), est_reps(k));
            d_perm.push(best_match_err(&est.comps, &tru, 0.0));
            d_freq.push(best_match_err(&freq_only(&est.comps), &freq_only(&tru), 0.0));
            d_init.push(mse_of(&sin_residual(&case.x, &case.y, &est.comps, est.c)));
            d_valid.push(est.valid_roots as f64);
            d_acc.push(est.accepted_roots as f64);
            d_svl.push(est.sv_last);
            d_svd.push(est.sv_disc);
            d_gap.push(est.sv_gap);
            d_cond.push(est.log10_cond_u1);
            let mut fr: Vec<f64> = est.comps.iter().map(|c| c.1).collect();
            fr.sort_by(|a, b| a.partial_cmp(b).unwrap());
            d_sep.push(min_sep(&fr));
            d_amp.push(sin_basis_log10cond(&case.x, &fr));
            if est.fallback {
                n_fallback += 1;
            }
            p0_spec.push(comps_to_p0(&est.comps, est.c, false));
            estmss.push(est_ms);
            p0_far.push(far.p0.clone());
            cases.push(case);
        }
        let (mp, wp) = med_worst(&d_perm);
        let (mf, wf) = med_worst(&d_freq);
        println!(
            "sin K={k} m={m} ESPRIT diag: perm {:.3e} [{:.3e}] freq {:.3e} [{:.3e}] initloss {:.3e} est {:.3}ms [max {:.3}] valid {:.0}/{k} acc {:.0} fallback {}/10 svLast/s0 {:.3e} svDisc/s0 {:.3e} gap {:.3e} log10condU1 {:.2} ampLog10cond {:.2} minsep {:.3e}",
            mp, wp, mf, wf, median(&d_init), median(&estmss),
            estmss.iter().cloned().fold(0.0f64, f64::max),
            median(&d_valid), median(&d_acc), n_fallback,
            median(&d_svl), median(&d_svd), median(&d_gap), median(&d_cond), median(&d_amp), median(&d_sep)
        );
        // fit rows per budget regime: long, 5ms, 25ms (per-seed singleton fits merged into a Row)
        let zero_est: Vec<f64> = vec![0.0; seeds.len()];
        let mk_row = |label: String, p0s: &[Vec<f64>], budget: f64, est: Vec<f64>| -> Row {
            let mut recs = Vec::new();
            for (i, case) in cases.iter().enumerate() {
                let mut r = fit_row(&model, &case.x, &case.y, &case.theta_true, &[p0s[i].clone()], k, false, budget, 3, label.clone(), vec![est[i]]);
                recs.push(r.recs.remove(0));
            }
            Row { label, recs, est_ms: est }
        };
        let p0_near: Vec<Vec<f64>> = cases.iter().map(|c| c.p0.clone()).collect();
        let regimes: [(f64, &str); 3] = [(LONG_MS, "long"), (CAPS[0], "5ms"), (CAPS[1], "25ms")];
        for &(budget, rlabel) in &regimes {
            let r_near = mk_row(format!("sin K={k} m={m} near base[{rlabel}]"), &p0_near, budget, zero_est.clone());
            let r_far = if frontier {
                None
            } else {
                Some(mk_row(format!("sin K={k} m={m} far  base[{rlabel}]"), &p0_far, budget, zero_est.clone()))
            };
            let r_spec = mk_row(format!("sin K={k} m={m} specESPRIT[{rlabel}]"), &p0_spec, budget, estmss.clone());
            println!("-- sin K={k} m={m} budget {rlabel} --");
            r_near.print_clean();
            if let Some(rf) = &r_far {
                rf.print_clean();
            }
            r_spec.print_clean();
            if rlabel == "long" {
                let (sp_n, cn) = paired_speedup(&r_near, &r_spec);
                match sp_n {
                    Some(v) => println!("  long paired speedup vs near: {v:.2}x (common {cn}/10)",),
                    None => println!("  long paired speedup vs near: n/a (common {cn}/10)",),
                }
                if let Some(rf) = &r_far {
                    let (sp_f, cf) = paired_speedup(rf, &r_spec);
                    match sp_f {
                        Some(v) => println!("  long paired speedup vs far: {v:.2}x (common {cf}/10)",),
                        None => println!("  long paired speedup vs far: n/a (common {cf}/10)",),
                    }
                    summaries.push(Summary {
                        label: format!("sin K={k} m={m} vs FAR"),
                        regime: "long".into(),
                        base_gate: rf.succ(),
                        spec_gate: r_spec.succ(),
                        n: seeds.len(),
                        base_medwall: rf.med_wall(),
                        est_med: r_spec.med_est(),
                        spec_medwall: r_spec.med_wall(),
                        paired: sp_f,
                        common: cf,
                    });
                }
                summaries.push(Summary {
                    label: format!("sin K={k} m={m} vs near"),
                    regime: "long".into(),
                    base_gate: r_near.succ(),
                    spec_gate: r_spec.succ(),
                    n: seeds.len(),
                    base_medwall: r_near.med_wall(),
                    est_med: r_spec.med_est(),
                    spec_medwall: r_spec.med_wall(),
                    paired: sp_n,
                    common: cn,
                });
            } else {
                println!(
                    "  [{}] gate: near base {}/10 spec {}/10{}",
                    rlabel,
                    r_near.succ(),
                    r_spec.succ(),
                    match &r_far {
                        Some(rf) => format!(" far base {}/10", rf.succ()),
                        None => String::new(),
                    }
                );
            }
        }
    }
    println!();

    // ============================ EXP CLEAN (i)+(ii) ============================
    println!("--- EXP Prony clean: panel p=8 (K=4, m=64/128, near+far) and frontier K=16/32 (near) ---");
    for &(k, m, frontier) in &[(4usize, 64usize, false), (4, 128, false), (16, 128, true), (32, 256, true)] {
        let p = 2 * k;
        let model = compile(&exp_mixture_m(p, true, seeds[0], m).expr, &["x".to_string()], None).unwrap();
        let mut cases: Vec<Case> = Vec::new();
        let mut p0_far: Vec<Vec<f64>> = Vec::new();
        let mut p0_spec: Vec<Vec<f64>> = Vec::new();
        let mut estmss: Vec<f64> = Vec::new();
        let (mut d_perm, mut d_freq, mut d_init, mut d_valid, mut d_amp) = (vec![], vec![], vec![], vec![], vec![]);
        let mut strides: Vec<usize> = Vec::new();
        for &seed in &seeds {
            let case = exp_mixture_m(p, true, seed, m);
            let far = exp_mixture_m(p, false, seed, m);
            let (tru, _) = theta_comps(&case.theta_true, k, false);
            let (est, est_ms) = timed_est(|| estimate_exp_prony(&case.x, &case.y, k), est_reps(k));
            d_perm.push(best_match_err(&est.comps, &tru, 0.0));
            d_freq.push(best_match_err(&freq_only(&est.comps), &freq_only(&tru), 0.0));
            let resid: Vec<f64> = case
                .x
                .iter()
                .zip(&case.y)
                .map(|(&xi, &yi)| yi - est.comps.iter().map(|&(a, b)| a * (-b * xi).exp()).sum::<f64>())
                .collect();
            d_init.push(mse_of(&resid));
            d_valid.push(est.valid_roots as f64);
            let mut rates: Vec<f64> = est.comps.iter().map(|c| c.1).collect();
            rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
            d_amp.push(exp_basis_log10cond(&case.x, &rates));
            strides.push(est.stride);
            p0_spec.push(comps_to_p0(&est.comps, 0.0, false));
            estmss.push(est_ms);
            p0_far.push(far.p0.clone());
            cases.push(case);
        }
        let mut stride_hist = std::collections::HashMap::new();
        for &s in &strides {
            *stride_hist.entry(s).or_insert(0usize) += 1;
        }
        let hist: Vec<String> = stride_hist.iter().map(|(s, n)| format!("s{s}:{n}")).collect();
        let (mp, wp) = med_worst(&d_perm);
        let (mf, wf) = med_worst(&d_freq);
        println!(
            "exp K={k} m={m} PRONY diag: perm {:.3e} [{:.3e}] rate {:.3e} [{:.3e}] initloss {:.3e} est {:.3}ms [max {:.3}] valid {:.0}/{k} ampLog10cond {:.2} strides {}",
            mp, wp, mf, wf, median(&d_init), median(&estmss),
            estmss.iter().cloned().fold(0.0f64, f64::max),
            median(&d_valid), median(&d_amp), hist.join(",")
        );
        let zero_est: Vec<f64> = vec![0.0; seeds.len()];
        let mk_row = |label: String, p0s: &[Vec<f64>], budget: f64, est: Vec<f64>| -> Row {
            let mut recs = Vec::new();
            for (i, case) in cases.iter().enumerate() {
                let mut r = fit_row(&model, &case.x, &case.y, &case.theta_true, &[p0s[i].clone()], k, false, budget, 3, label.clone(), vec![est[i]]);
                recs.push(r.recs.remove(0));
            }
            Row { label, recs, est_ms: est }
        };
        let p0_near: Vec<Vec<f64>> = cases.iter().map(|c| c.p0.clone()).collect();
        let regimes: [(f64, &str); 3] = [(LONG_MS, "long"), (CAPS[0], "5ms"), (CAPS[1], "25ms")];
        for &(budget, rlabel) in &regimes {
            let r_near = mk_row(format!("exp K={k} m={m} near base[{rlabel}]"), &p0_near, budget, zero_est.clone());
            let r_far = if frontier {
                None
            } else {
                Some(mk_row(format!("exp K={k} m={m} far  base[{rlabel}]"), &p0_far, budget, zero_est.clone()))
            };
            let r_spec = mk_row(format!("exp K={k} m={m} specPRONY[{rlabel}]"), &p0_spec, budget, estmss.clone());
            println!("-- exp K={k} m={m} budget {rlabel} --");
            r_near.print_clean();
            if let Some(rf) = &r_far {
                rf.print_clean();
            }
            r_spec.print_clean();
            if rlabel == "long" {
                let (sp_n, cn) = paired_speedup(&r_near, &r_spec);
                match sp_n {
                    Some(v) => println!("  long paired speedup vs near: {v:.2}x (common {cn}/10)"),
                    None => println!("  long paired speedup vs near: n/a (common {cn}/10)"),
                }
                if let Some(rf) = &r_far {
                    let (sp_f, cf) = paired_speedup(rf, &r_spec);
                    match sp_f {
                        Some(v) => println!("  long paired speedup vs far: {v:.2}x (common {cf}/10)"),
                        None => println!("  long paired speedup vs far: n/a (common {cf}/10)"),
                    }
                    summaries.push(Summary {
                        label: format!("exp K={k} m={m} vs FAR"),
                        regime: "long".into(),
                        base_gate: rf.succ(),
                        spec_gate: r_spec.succ(),
                        n: seeds.len(),
                        base_medwall: rf.med_wall(),
                        est_med: r_spec.med_est(),
                        spec_medwall: r_spec.med_wall(),
                        paired: sp_f,
                        common: cf,
                    });
                }
                summaries.push(Summary {
                    label: format!("exp K={k} m={m} vs near"),
                    regime: "long".into(),
                    base_gate: r_near.succ(),
                    spec_gate: r_spec.succ(),
                    n: seeds.len(),
                    base_medwall: r_near.med_wall(),
                    est_med: r_spec.med_est(),
                    spec_medwall: r_spec.med_wall(),
                    paired: sp_n,
                    common: cn,
                });
            } else {
                println!(
                    "  [{}] gate: near base {}/10 spec {}/10{}",
                    rlabel,
                    r_near.succ(),
                    r_spec.succ(),
                    match &r_far {
                        Some(rf) => format!(" far base {}/10", rf.succ()),
                        None => String::new(),
                    }
                );
            }
        }
    }
    println!();

    // ============================ NOISY SIN (iii) ============================
    println!("--- NOISY sin K=4 p=8 m=128: sigma in 1e-6..1e-2 (paired noise direction) ---");
    println!("noisy gate: loss<=1.05*ref_loss AND perm-err vs ref params<=1e-4; ref = best of long near-start and oracle truth-start fits on noisy y (spectral start excluded)");
    for &sigma in &[1e-6f64, 1e-4, 1e-3, 1e-2] {
        let k = 4usize;
        let p = 8usize;
        let m = 128usize;
        let model = compile(&sin_mixture_m(p, true, seeds[0], m).expr, &["x".to_string()], None).unwrap();
        let mut refs: Vec<(f64, Vec<f64>)> = Vec::new();
        let mut ref_perm_tru: Vec<f64> = Vec::new();
        let mut near_long_walls: Vec<f64> = Vec::new();
        let (mut d_perm, mut d_freq, mut d_init, mut d_valid, mut d_acc, mut d_svl, mut d_svd, mut d_gap, mut d_cond, mut d_amp) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut estmss: Vec<f64> = Vec::new();
        // storage for cap fits: per-seed recs collected then rows assembled
        let mut base5: Vec<FitRec> = Vec::new();
        let mut base25: Vec<FitRec> = Vec::new();
        let mut esp5: Vec<FitRec> = Vec::new();
        let mut esp25: Vec<FitRec> = Vec::new();
        let mut esp_long: Vec<FitRec> = Vec::new();
        let mut n_fallback = 0usize;
        for &seed in &seeds {
            let case = sin_mixture_m(p, true, seed, m);
            let (tru, _) = theta_comps(&case.theta_true, k, false);
            let mut rng = Rng(9_000_000 + seed);
            let yn: Vec<f64> = case.y.iter().map(|v| v + sigma * rng.normal()).collect();
            let (est, est_ms) = timed_est(|| estimate_sin_esprit(&case.x, &yn, k, false), est_reps(k));
            d_perm.push(best_match_err(&est.comps, &tru, 0.0));
            d_freq.push(best_match_err(&freq_only(&est.comps), &freq_only(&tru), 0.0));
            d_init.push(mse_of(&sin_residual(&case.x, &yn, &est.comps, est.c)));
            d_valid.push(est.valid_roots as f64);
            d_acc.push(est.accepted_roots as f64);
            d_svl.push(est.sv_last);
            d_svd.push(est.sv_disc);
            d_gap.push(est.sv_gap);
            d_cond.push(est.log10_cond_u1);
            let mut fr: Vec<f64> = est.comps.iter().map(|c| c.1).collect();
            fr.sort_by(|a, b| a.partial_cmp(b).unwrap());
            d_amp.push(sin_basis_log10cond(&case.x, &fr));
            if est.fallback {
                n_fallback += 1;
            }
            estmss.push(est_ms);
            let p0_spec = comps_to_p0(&est.comps, est.c, false);
            // reference: long fits from near start and oracle truth start (1 rep each)
            let ref_near = run_fit_raw(&model, &case.x, &yn, &case.theta_true, &case.p0, k, false, LONG_MS, 1);
            let ref_tru = run_fit_raw(&model, &case.x, &yn, &case.theta_true, &case.theta_true, k, false, LONG_MS, 1);
            near_long_walls.push(ref_near.wall_ms);
            let (rloss, rparams, rperm) = if ref_near.loss <= ref_tru.loss {
                (ref_near.loss, ref_near.params.clone(), ref_near.perm_err)
            } else {
                (ref_tru.loss, ref_tru.params.clone(), ref_tru.perm_err)
            };
            ref_perm_tru.push(rperm);
            refs.push((rloss, rparams));
            // spectral long (eventual) + caps for both starts
            esp_long.push(run_fit_raw(&model, &case.x, &yn, &case.theta_true, &p0_spec, k, false, LONG_MS, 3));
            base5.push(run_fit_raw(&model, &case.x, &yn, &case.theta_true, &case.p0, k, false, CAPS[0], 3));
            base25.push(run_fit_raw(&model, &case.x, &yn, &case.theta_true, &case.p0, k, false, CAPS[1], 3));
            esp5.push(run_fit_raw(&model, &case.x, &yn, &case.theta_true, &p0_spec, k, false, CAPS[0], 3));
            esp25.push(run_fit_raw(&model, &case.x, &yn, &case.theta_true, &p0_spec, k, false, CAPS[1], 3));
        }
        let zero_est: Vec<f64> = vec![0.0; seeds.len()];
        let mut row_b5 = Row { label: format!("sinK4 m128 sig={sigma:e} near base[5ms]"), recs: base5, est_ms: zero_est.clone() };
        let mut row_b25 = Row { label: format!("sinK4 m128 sig={sigma:e} near base[25ms]"), recs: base25, est_ms: zero_est.clone() };
        let mut row_e5 = Row { label: format!("sinK4 m128 sig={sigma:e} specESP[5ms]"), recs: esp5, est_ms: estmss.clone() };
        let mut row_e25 = Row { label: format!("sinK4 m128 sig={sigma:e} specESP[25ms]"), recs: esp25, est_ms: estmss.clone() };
        let mut row_el = Row { label: format!("sinK4 m128 sig={sigma:e} specESP[long]"), recs: esp_long, est_ms: estmss.clone() };
        for r in [&mut row_b5, &mut row_b25, &mut row_e5, &mut row_e25, &mut row_el] {
            apply_noisy_gate(r, &refs, k, false);
        }
        let (mp, wp) = med_worst(&d_perm);
        let (mf, wf) = med_worst(&d_freq);
        let ref_losses: Vec<f64> = refs.iter().map(|r| r.0).collect();
        println!(
            "sin K=4 m=128 sigma={sigma:e} ESPRIT diag: perm {:.3e} [{:.3e}] freq {:.3e} [{:.3e}] initloss(noisy) {:.3e} est {:.3}ms valid {:.0}/4 acc {:.0} fallback {}/10 svLast/s0 {:.3e} svDisc/s0 {:.3e} gap {:.3e} log10condU1 {:.2} ampLog10cond {:.2}",
            mp, wp, mf, wf, median(&d_init), median(&estmss), median(&d_valid), median(&d_acc), n_fallback,
            median(&d_svl), median(&d_svd), median(&d_gap), median(&d_cond), median(&d_amp)
        );
        println!(
            "  reference: ref_loss med {:.3e} (sigma^2={:.1e})  ref perm-err vs truth med {:.3e} [{:.3e}]  near-long wall med {:.3}ms",
            median(&ref_losses), sigma * sigma,
            median(&ref_perm_tru), ref_perm_tru.iter().cloned().fold(0.0f64, f64::max), median(&near_long_walls)
        );
        row_b5.print_noisy();
        row_e5.print_noisy();
        row_b25.print_noisy();
        row_e25.print_noisy();
        row_el.print_noisy();
        let (sp25, c25) = paired_speedup(&row_b25, &row_e25);
        let (sp5, c5) = paired_speedup(&row_b5, &row_e5);
        println!(
            "  paired speedup @25ms: {} (common {c25}/10); @5ms: {} (common {c5}/10); fit-free ceiling (longNearWall/est) {:.2}x",
            match sp25 { Some(v) => format!("{v:.2}x"), None => "n/a".to_string() },
            match sp5 { Some(v) => format!("{v:.2}x"), None => "n/a".to_string() },
            median(&near_long_walls) / median(&estmss).max(1e-9)
        );
        summaries.push(Summary {
            label: format!("sin K=4 m=128 noisy sig={sigma:e} vs near"),
            regime: "25ms cap".into(),
            base_gate: row_b25.succ(),
            spec_gate: row_e25.succ(),
            n: seeds.len(),
            base_medwall: median(&near_long_walls),
            est_med: median(&estmss),
            spec_medwall: row_e25.med_wall(),
            paired: sp25,
            common: c25,
        });
        // exp Prony estimator-only under same noise (paired direction)
        let (mut e_perm, mut e_valid) = (vec![], vec![]);
        let mut e_strides: Vec<usize> = Vec::new();
        let mut e_ms: Vec<f64> = Vec::new();
        for &seed in &seeds {
            let case = exp_mixture_m(p, true, seed, m);
            let (tru, _) = theta_comps(&case.theta_true, k, false);
            let mut rng = Rng(9_000_000 + seed);
            let yn: Vec<f64> = case.y.iter().map(|v| v + sigma * rng.normal()).collect();
            let (est, est_ms) = timed_est(|| estimate_exp_prony(&case.x, &yn, k), 10);
            e_perm.push(best_match_err(&est.comps, &tru, 0.0));
            e_valid.push(est.valid_roots as f64);
            e_strides.push(est.stride);
            e_ms.push(est_ms);
        }
        let mut sh = std::collections::HashMap::new();
        for &s in &e_strides {
            *sh.entry(s).or_insert(0usize) += 1;
        }
        let hist: Vec<String> = sh.iter().map(|(s, n)| format!("s{s}:{n}")).collect();
        let (ep, ew) = med_worst(&e_perm);
        println!(
            "  exp K=4 m=128 sigma={sigma:e} PRONY(est-only): perm {:.3e} [{:.3e}] valid {:.0}/4 est {:.3}ms strides {}",
            ep, ew, median(&e_valid), median(&e_ms), hist.join(",")
        );
    }
    println!();

    // ============================ RANK / WRONG-K PROBES ============================
    println!("--- probe: assumed-K vs Hankel rows (sin, estimator only) ---");
    println!("true K=4 data; matched-subset bottleneck err (smaller side matched injectively)");
    for &m in &[64usize, 128] {
        let l = m / 2;
        for &k_assumed in &[2usize, 4, 8, 12, 20, 32, 40] {
            if m == 128 && k_assumed < 20 {
                continue;
            }
            let ord = 2 * k_assumed;
            let (mut errs, mut valids, mut accs, mut mss) = (vec![], vec![], vec![], vec![]);
            let mut n_fb = 0usize;
            for &seed in &seeds {
                let case = sin_mixture_m(8, true, seed, m);
                let (tru, _) = theta_comps(&case.theta_true, 4, false);
                let (est, est_ms) = timed_est(|| estimate_sin_esprit(&case.x, &case.y, k_assumed, false), 5);
                errs.push(best_match_err(&est.comps, &tru, 0.0));
                valids.push(est.valid_roots as f64);
                accs.push(est.accepted_roots as f64);
                mss.push(est_ms);
                if est.fallback {
                    n_fb += 1;
                }
            }
            let (me, we) = med_worst(&errs);
            println!(
                "sin m={m} trueK=4 assumedK={k_assumed:<3} ord={ord:<3} vs L={l:<3} ({}): err {:.3e} [{:.3e}] valid med {:.0} acc med {:.0} fallback {}/10 est {:.3}ms",
                if ord >= l { "ord>=L -> grid fallback" } else { "ord<L" },
                me, we, median(&valids), median(&accs), n_fb, median(&mss)
            );
        }
    }
    println!();

    // ============================ 2x SUMMARY ============================
    println!("--- 2x criterion summary (paired = median speedup on common gate successes; ceiling = baseLongWall/estWall, fit-free) ---");
    for s in &summaries {
        println!("{}", summary_line(s));
    }
    println!();
    println!("notes: long-budget walls are censored at {}ms if a fit hits the cap (gate failure); cap-regime walls are censored at 5/25ms so only gate counts + paired ratios on common successes are meaningful there.", LONG_MS as i64);
    println!("determinism: estimators fixed-grid/deterministic linear algebra, no RNG; bench seeds fixed (101..=110, noise 9000000+seed).");
}
