//! Spectral-start robustness extension (Round 3 follow-up to `spectral.rs` /
//! `spectralinit.rs`): does the ESPRIT/Prony start survive (a) WEIGHTED data,
//! (b) PHASE-OFFSET sinusoid models, and (c) NOISY data?
//!
//! Confirmed background (Round 3 report): on clean, unweighted, phase-free
//! sin/exp mixtures (p=6/10, K=3/5) the spectral start gives ~12.75x on p=8
//! panel mixtures (geomean 6.7x, median 10.5x, S parity, 18/19 frontier
//! rescues). This bin changes exactly one ingredient per section and re-runs
//! the same A/B (default p0 vs spectral-overridden p0).
//!
//! HOW THE SPECTRAL ARM IS REALISED (public API only, no src edits):
//! The required run command carries no `--features spectralinit`, so this bin
//! cannot use the driver field `FitOptions.spectral_init` (absent without the
//! `spectral-init` feature) nor `symbfitrs::spectral`. Instead it copies the
//! estimator code from `src/spectral.rs` (`esprit_frequencies`, `prony_rates`
//! and helpers, logic unchanged) and EMULATES the driver in `src/driver.rs`:
//! try ESPRIT, fall back to Prony, both on the raw `(x, y)` only; if an
//! estimate is returned, override ONLY the declared frequency/rate entries
//! of p0 (sorted ascending estimate zipped onto ascending indices), keeping
//! every other p0 entry. The driver gate `p in [6, 16]`
//! (`SPECTRAL_MIN_P..=SPECTRAL_MAX_P`) is emulated too — all classes here have
//! model p in {6, 10, 16}, so the gate passes throughout except that phase
//! K=5 sits exactly on the upper edge (p=16).
//! Emulation differences vs the in-driver call, both in the spectral arm's
//! disfavour or neutral: (1) estimator wall time (median of 20 timed runs per
//! seed) is ADDED to the spectral total, and for the capped budgets it is
//! DEDUCTED from the solver budget passed to `fit` — exactly what the driver
//! does (its deadline starts before the estimator runs); (2) bounds clamping
//! is skipped (no bounds are used here).
//!
//! WEIGHTS ARE IGNORED BY THE ESTIMATOR (section a, documented behaviour of
//! the driver): `esprit_frequencies`/`prony_rates` receive only `x` and `y`;
//! `Data.w` never reaches them. The estimate is therefore the UNWEIGHTED
//! spectral estimate, while the fit minimises the weighted loss
//! `mean((w_i * r_i)^2)` (weights multiply residuals and targets in
//! `Problem`). On noise-free data the truth is still the unique zero-loss
//! optimum whatever the weights, so this only perturbs the LM trajectory and
//! the effective loss scale — it does not bias the optimum.
//!
//! CLASSES (10 seeds/class, seeds 101..=110 as in `spectral.rs`; generators
//! copied from `../main.rs`, identical for even p; K in {3,5}):
//! (a) WEIGHTED sin/exp mixtures: noise-free y from the standard generators,
//!     weights `w_i ~ U[0.1, 10]` (own seeded stream `Rng(7_000_000+seed)`,
//!     same weights for both arms), passed as `Data.w`. p=6/10, near/far.
//! (b) PHASE-OFFSET sin mixtures: `y = sum_i a_i*sin(b_i*x + c_i) + d` with
//!     a_i = +/-U[0.5,1.5], b_i stratified in [1, 4*pi] (same formula as the
//!     base generator), c_i ~ U[-pi, pi], d ~ U[-0.5, 0.5]; model order
//!     a0,b0,c0,a1,b1,c1,...,d (p=10 for K=3, p=16 for K=5). Near p0 perturbs
//!     truth by 0.05*width*N(0,1) per parameter class (widths a=3, b=4*pi-1,
//!     c=2*pi, d=1); far p0 redraws each range. The spectral arm estimates
//!     b_i by ESPRIT on y (phases do not move frequencies — each term still
//!     spans the same 2-D {sin(bx), cos(bx)} subspace) and overrides only the
//!     b_i indices [1,4,7,...], keeping p0 for a_i, c_i, d. Note the constant
//!     d adds a rank-1 component (eigenvalue 1) on top of the 2K oscillatory
//!     rank, a hypothesised extra stress on the rank-2K truncation.
//! (c) NOISY sin/exp mixtures: `y_noisy = y_clean + sigma * RMS(y_clean) * N(0,1)`
//!     (relative RMS noise; seeded stream `Rng(9_000_000+seed)`, same unit
//!     noise direction for both sigmas and for near/far, scaled by sigma),
//!     sigma in {1e-6, 1e-4}. p=6/10, near/far. The estimator sees the noisy y.
//!
//! BUDGETS: LONG = 2000 ms solver cap (fits crawling past it are censored and
//! count as gate failures; 3 reps/seed, breaking after rep 1 if wall > 80 ms
//! since step counts are deterministic), plus gate-like caps 5 ms and 25 ms
//! (3 reps/seed). Spectral totals = fit wall + measured estimator time.
//!
//! METRICS per row: median wall (median over seeds of per-seed median wall),
//! steps, nfev, final loss, best-permutation (bottleneck assignment) parameter
//! error vs truth, gate counts. For phase models the per-component error uses
//! a canonical representative (b>=0 via (a,b,c)->(-a,-b,-c); a>=0 via
//! (-a,b,c+pi); c wrapped to [-pi,pi)) so equivalent representations
//! (sign/phase/2*pi) are not penalised; the constant d contributes
//! |d_hat - d| as an extra floor, as in `spectral.rs` for odd p.
//! GATE: clean/weighted/phase success = loss <= 1e-16 AND perm_err <= 1e-4.
//! Noisy success replaces 1e-16 by a best-known reference: per
//! (kind, K, seed, sigma), ref = argmin loss over LONG fits from the near
//! baseline start and from an oracle theta_true start on the noisy y (the
//! spectral start is NOT used to define the reference, following
//! `spectral_highk.rs`); success = loss <= 1.05*ref_loss. A secondary
//! "both" count additionally requires perm_err vs the reference params
//! <= 1e-4 (printed for noisy rows).
//!
//! 2x CRITERION (defined per case type, pooled over its classes):
//! (a) WEIGHTED pooled = sin+exp x K{3,5} x near/far (80 seed-cases);
//! (b) PHASE pooled = K{3,5} x near/far (40 seed-cases);
//! (c) NOISY pooled per sigma = sin+exp x K{3,5} x near/far (40 seed-cases
//!     each for sigma=1e-6 and 1e-4).
//! A pooled class "meets 2x" iff at least half its seed-cases are gate-
//! successful under BOTH arms in the LONG regime AND the paired median
//! speedup (base wall)/(spec wall + estimator) over those common successes
//! is >= 2.0. The fit-free ceiling (paired median of base LONG wall /
//! estimator time over seeds where the estimator returned an estimate) is
//! printed alongside: ceiling < 2 means 2x is impossible even with a free
//! spectral fit. Budget-gate counts at 5/25 ms are reported per class as the
//! rescue view. A negative verdict with a tight ceiling is a successful
//! outcome of this exploration.
//!
//! Determinism: all generators/noise/weights use fixed xorshift seeds listed
//! above; estimators use fixed grids and deterministic SVD/eig (no RNG, no
//! clock dependence inside an estimate; timing only measured around it).
//!
//! ## v2 (follow-up): constant-aware estimation + acceptance guard
//!
//! v1 found two failure modes: (1) phase-offset models fail because the
//! constant `d` adds a rank-1 component (pole at z=1) to the rank-2K ESPRIT
//! truncation (freq err med 0.74 @K3, 2.49 @K5); (2) noisy data destroys the
//! estimates (already at sigma=1e-6 for K=5) and the unguarded override
//! sometimes loses gates vs baseline. Three constant-aware ESPRIT variants
//! are implemented and compared estimator-only on phase + clean-sin cases
//! (freq-err table printed before the phase fits):
//! - A "demean-from-v1": start from v1 ESPRIT freqs, jointly LS-solve
//!   amplitudes (sin+cos basis at those freqs) + constant, subtract the
//!   constant, re-run rank-2K ESPRIT on the demeaned signal (2 iterations).
//! - B "rank 2K+1": Hankel SVD truncated to 2K+1 (the extra dimension is the
//!   constant pole at angle 0, which the existing angle filter rejects).
//! - D "diff": ESPRIT on the first difference of y. Differencing deletes the
//!   constant pole (z=1) exactly and leaves every oscillatory pole unchanged,
//!   restoring a clean rank-2K Hankel problem; DR = D followed by A's demean
//!   iterations. (B alone is ill-conditioned at K=5: the z=1 pole sits within
//!   ~0.05-0.2 rad of the oscillatory poles at h~1/64; measured in the table.)
//! - SEL (the estimator used for all v2 fit arms): candidates {v1, D, DR} are
//!   scored by the joint sin+cos+constant LS residual MSE on the original y
//!   and the best wins. Selection keeps constant-free signals at v1 quality
//!   (v1's residual ~0 wins there), picks D/DR on phase+constant signals, and
//!   returns None on exp data (all ESPRIT candidates reject there), leaving
//!   the Prony fallback unchanged. A/B/C/D/DR/SEL freq errors are all printed
//!   in the estimator-only table.
//! The v2 fit arms are `spec_ng` (v2 override, no guard) and `spec_g` (v2
//! override behind a lininit-style acceptance guard, cf. `src/driver.rs`
//! linear-init guard): the candidate p0's initial loss is computed with one
//! residual evaluation through the public `Problem` API (weighted loss,
//! identical to the fit driver's), and the override is accepted only if it
//! is finite and STRICTLY lower than the original p0's initial loss.
//! Guard eval time (median of 20 residual pairs) is charged to `spec_g`
//! totals and deducted from capped budgets, like estimator time. The 2x
//! verdict rule is unchanged, applied primarily to the guard arm (the
//! no-guard arm is reported alongside for comparison).

use std::collections::HashMap;
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions};

const LONG_MS: f64 = 2000.0;
const CAPS: [f64; 2] = [5.0, 25.0];
/// Budget-slot indices inside each `SeedData`.
const B_LONG: usize = 0;
const B_5: usize = 1;
const B_25: usize = 2;

// ---------------------------------------------------------------- generators
// Copied from ../main.rs (fitbench) / spectral.rs so problems/starts match
// the clean-mixture bins exactly (even p only is exercised here).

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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fam {
    Sin,
    Exp,
    Phase,
}

struct Case {
    fam: Fam,
    expr: String,
    x: Vec<f64>,
    y: Vec<f64>, // observed y (noisy variant already applied for section c)
    w: Option<Vec<f64>>,
    p0: Vec<f64>,
    theta_true: Vec<f64>,
    k: usize,                 // number of mixture terms
    freq_idx: Vec<usize>,     // parameter indices of b_i (ascending)
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// sin mixture like bench/suites/synthetic.py: x in [0,1], m = max(64, 4p),
/// a = +/-U[0.5,1.5], b stratified in [1, 4pi]. Order: a0,b0,a1,b1,...
fn sin_mixture(p: usize, near: bool, seed: u64) -> Case {
    let k = p / 2;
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
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| (0..k).map(|i| theta_true[2 * i] * (theta_true[2 * i + 1] * xi).sin()).sum())
        .collect();
    let p0: Vec<f64> = if near {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                t + 0.05
                    * (if j % 2 == 0 {
                        3.0
                    } else {
                        4.0 * std::f64::consts::PI - 1.0
                    })
                    * rng.normal()
            })
            .collect()
    } else {
        theta_true.iter().enumerate().map(|(j, _)| {
            if j % 2 == 0 {
                rng.range(-1.5, 1.5)
            } else {
                rng.range(1.0, 4.0 * std::f64::consts::PI)
            }
        }).collect()
    };
    let freq_idx: Vec<usize> = (0..k).map(|i| 2 * i + 1).collect();
    Case { fam: Fam::Sin, expr, x, y, w: None, p0, theta_true, k, freq_idx }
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
        .map(|&xi| (0..k).map(|i| theta_true[2 * i] * (-theta_true[2 * i + 1] * xi).exp()).sum())
        .collect();
    let p0: Vec<f64> = if near {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, &t)| t + 0.05 * (if j % 2 == 0 { 1.0 } else { 5.7 }) * rng.normal())
            .collect()
    } else {
        theta_true.iter().enumerate().map(|(j, _)| {
            if j % 2 == 0 {
                rng.range(0.5, 1.5)
            } else {
                rng.range(0.3, 6.0)
            }
        }).collect()
    };
    let freq_idx: Vec<usize> = (0..k).map(|i| 2 * i + 1).collect();
    Case { fam: Fam::Exp, expr, x, y, w: None, p0, theta_true, k, freq_idx }
}

/// Phase-offset sin mixture (new, section b): y = sum a_i*sin(b_i*x + c_i) + d.
/// Order: a0,b0,c0,a1,b1,c1,...,d. m = max(64, 4p_model).
fn phase_sin_mixture(k: usize, near: bool, seed: u64) -> Case {
    let p = 3 * k + 1;
    let m = 64.max(4 * p);
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let mut theta_true = Vec::new();
    let mut expr = String::new();
    for i in 0..k {
        let a = if rng.next() < 0.5 { -1.0 } else { 1.0 } * rng.range(0.5, 1.5);
        let b = 1.0 + (4.0 * std::f64::consts::PI - 1.0) * (i as f64 + rng.next()) / k as f64;
        let c = rng.range(-std::f64::consts::PI, std::f64::consts::PI);
        theta_true.push(a);
        theta_true.push(b);
        theta_true.push(c);
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*sin(b{i}*x+c{i})"));
    }
    theta_true.push(rng.range(-0.5, 0.5));
    expr.push_str("+d");
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let mut s = theta_true[3 * k];
            for i in 0..k {
                s += theta_true[3 * i] * (theta_true[3 * i + 1] * xi + theta_true[3 * i + 2]).sin();
            }
            s
        })
        .collect();
    let p0: Vec<f64> = if near {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                let width = if j == 3 * k {
                    1.0
                } else if j % 3 == 0 {
                    3.0
                } else if j % 3 == 1 {
                    4.0 * std::f64::consts::PI - 1.0
                } else {
                    2.0 * std::f64::consts::PI
                };
                t + 0.05 * width * rng.normal()
            })
            .collect()
    } else {
        theta_true.iter().enumerate().map(|(j, _)| {
            if j == 3 * k {
                rng.range(-0.5, 0.5)
            } else if j % 3 == 0 {
                rng.range(-1.5, 1.5)
            } else if j % 3 == 1 {
                rng.range(1.0, 4.0 * std::f64::consts::PI)
            } else {
                rng.range(-std::f64::consts::PI, std::f64::consts::PI)
            }
        }).collect()
    };
    let freq_idx: Vec<usize> = (0..k).map(|i| 3 * i + 1).collect();
    Case { fam: Fam::Phase, expr, x, y, w: None, p0, theta_true, k, freq_idx }
}

/// Section (a) weights: U[0.1, 10], seeded stream independent of the case RNG.
fn weights_for(seed: u64, m: usize) -> Vec<f64> {
    let mut rng = Rng(7_000_000 + seed);
    (0..m).map(|_| rng.range(0.1, 10.0)).collect()
}

/// Section (c) noise: y + sigma * RMS(y) * N(0,1), seeded stream independent
/// of the case RNG (same unit direction for every sigma / near-far of a seed).
fn add_noise(y: &[f64], sigma: f64, seed: u64) -> Vec<f64> {
    let rms = (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64).sqrt();
    let mut rng = Rng(9_000_000 + seed);
    y.iter().map(|v| v + sigma * rms * rng.normal()).collect()
}

// ---------------------------------------------------------------- estimators
// Copied from src/spectral.rs (feature `spectral-init`), logic unchanged:
// ESPRIT for sinusoids, Prony for decaying exponentials. Like the driver,
// these receive only (x, y) — weights (section a) never reach them.

const W_LO: f64 = 0.5;
const W_HI: f64 = 4.0 * std::f64::consts::PI;

/// Least squares via SVD, singular values below 1e-13*smax truncated.
fn solve_ls(a: &DMatrix<f64>, b: &[f64]) -> Vec<f64> {
    let n = a.ncols();
    let svd = a.clone().svd(true, true);
    let smax = svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
    let bv = DVector::from_vec(b.to_vec());
    match svd.solve(&bv, smax * 1e-13) {
        Ok(x) => x.iter().copied().collect(),
        Err(_) => vec![0.0; n],
    }
}

fn uniform_step(x: &[f64], y: &[f64], k: usize) -> Option<f64> {
    if k == 0 || x.len() != y.len() || x.len() < 2 {
        return None;
    }
    if !x.iter().chain(y).all(|v| v.is_finite()) {
        return None;
    }
    let h = x[1] - x[0];
    if h <= 0.0 {
        return None;
    }
    for w in x.windows(2) {
        let d = w[1] - w[0];
        let tol = 1e-9 * h + 1e-12 * (1.0 + w[0].abs() + w[1].abs());
        if d <= 0.0 || (d - h).abs() > tol {
            return None;
        }
    }
    Some(h)
}

fn fill_freqs(have: &[f64], k: usize) -> Vec<f64> {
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
}

fn fill_rates(have: &[f64], k: usize) -> Vec<f64> {
    let mut rates = have.to_vec();
    if rates.len() < k {
        let cand: Vec<f64> = (0..24)
            .map(|i| (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * i as f64 / 23.0).exp())
            .collect();
        while rates.len() < k {
            let mut best_c = cand[0];
            let mut best_d = f64::NEG_INFINITY;
            for &cv in &cand {
                let d = rates.iter().map(|&r| (cv.ln() - r.ln()).abs()).fold(f64::INFINITY, f64::min);
                if d > best_d {
                    best_d = d;
                    best_c = cv;
                }
            }
            rates.push(best_c);
        }
    }
    rates
}

fn esprit_general(x: &[f64], y: &[f64], k: usize, ord: usize) -> Option<Vec<f64>> {
    let h = uniform_step(x, y, k)?;
    let m = y.len();
    if m < ord + 2 {
        return None;
    }
    let l = m / 2;
    let cols = m - l + 1;
    if l <= ord || cols <= ord {
        return None;
    }
    let mut hank = DMatrix::<f64>::zeros(l, cols);
    for i in 0..l {
        for j in 0..cols {
            hank[(i, j)] = y[i + j];
        }
    }
    let svd = hank.svd(true, false);
    let u = svd.u.as_ref()?;
    let uk: DMatrix<f64> = u.view((0, 0), (l, ord)).clone_owned();
    let u1: DMatrix<f64> = uk.view((0, 0), (l - 1, ord)).clone_owned();
    let u2: DMatrix<f64> = uk.view((1, 0), (l - 1, ord)).clone_owned();
    let mut phi = DMatrix::<f64>::zeros(ord, ord);
    for j in 0..ord {
        let col: Vec<f64> = u2.column(j).iter().copied().collect();
        let sol = solve_ls(&u1, &col);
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
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && (0.2..4.0 * std::f64::consts::PI + 0.5).contains(&f) {
            freqs.push(f);
            if (z.norm() - 1.0).abs() < 0.1 {
                valid += 1;
            }
        }
    }
    if 2 * valid <= k {
        return None;
    }
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if freqs.len() > k {
        freqs.truncate(k);
    }
    let mut freqs = fill_freqs(&freqs, k);
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(freqs)
}

/// v1 ESPRIT: rank-2K truncation (unchanged from `src/spectral.rs`).
fn esprit_frequencies(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    esprit_general(x, y, k, 2 * k)
}

fn exp_mse(x: &[f64], y: &[f64], rates: &[f64]) -> f64 {
    let m = x.len();
    let mut a = DMatrix::<f64>::zeros(m, rates.len().max(1));
    for (j, &b) in rates.iter().enumerate() {
        for i in 0..m {
            a[(i, j)] = (-b * x[i]).exp();
        }
    }
    let amps = solve_ls(&a, y);
    let sse: f64 = x
        .iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            let r = yi - rates.iter().zip(&amps).map(|(&b, &amp)| amp * (-b * xi).exp()).sum::<f64>();
            r * r
        })
        .sum();
    sse / m as f64
}

fn prony_rates(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    uniform_step(x, y, k)?;
    let mut best: Option<(f64, Vec<f64>, usize, usize)> = None;

    for &stride in &[1usize, 2, 4, 8] {
        let seq: Vec<f64> = y.iter().step_by(stride).copied().collect();
        let n = seq.len();
        if n < 2 * k || stride >= x.len() {
            continue;
        }
        let h = x[stride] - x[0];
        if h <= 0.0 {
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
        let mut rates = fill_rates(&rates, k);
        rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mse = exp_mse(x, y, &rates);
        let replace = match &best {
            None => true,
            Some((bm, _, _, bs)) => mse < *bm * 0.999 || (mse < *bm * 1.001 && stride > *bs),
        };
        if replace {
            best = Some((mse, rates, valid, stride));
        }
    }

    match best {
        Some((_, rates, valid, _)) if valid > 0 => Some(rates),
        _ => None,
    }
}

/// Joint linear LS of y on [sin(f_j x), cos(f_j x)]_j + constant; returns
/// (constant coefficient, residual MSE). The sin+cos basis spans
/// a*sin(bx+c) at any phase, so this estimates d without knowing the phases,
/// and the MSE scores a candidate frequency set on the original signal.
fn ls_sin_cos_const(x: &[f64], y: &[f64], freqs: &[f64]) -> (f64, f64) {
    let m = x.len();
    let ncol = 2 * freqs.len() + 1;
    let mut a = DMatrix::<f64>::zeros(m, ncol.max(1));
    for (j, &w) in freqs.iter().enumerate() {
        for i in 0..m {
            a[(i, 2 * j)] = (w * x[i]).sin();
            a[(i, 2 * j + 1)] = (w * x[i]).cos();
        }
    }
    for i in 0..m {
        a[(i, ncol - 1)] = 1.0;
    }
    let sol = solve_ls(&a, y);
    let sse: f64 = (0..m)
        .map(|i| {
            let fit: f64 = (0..ncol).map(|j| a[(i, j)] * sol[j]).sum();
            let r = y[i] - fit;
            r * r
        })
        .sum();
    (sol[ncol - 1], sse / m as f64)
}

fn ls_const(x: &[f64], y: &[f64], freqs: &[f64]) -> f64 {
    ls_sin_cos_const(x, y, freqs).0
}

/// Demean iterations: LS-estimate the constant at the current freqs, subtract
/// it, re-run rank-2K ESPRIT on the demeaned signal (twice). Keeps the last
/// good freqs if a re-run returns None.
fn demean_iterate(x: &[f64], y: &[f64], k: usize, mut f: Vec<f64>) -> Vec<f64> {
    for _ in 0..2 {
        let d = ls_const(x, y, &f);
        let yd: Vec<f64> = y.iter().map(|v| v - d).collect();
        match esprit_frequencies(x, &yd, k) {
            Some(f2) => f = f2,
            None => break,
        }
    }
    f
}

/// Variant A: demean iterations initialised from v1 (rank-2K) ESPRIT freqs.
fn esprit_variant_a(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    esprit_frequencies(x, y, k).map(|f| demean_iterate(x, y, k, f))
}

/// Variant B: rank-(2K+1) Hankel truncation; the constant pole (z≈1, angle≈0)
/// is rejected by the shared angle filter in `esprit_general`.
fn esprit_variant_b(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    esprit_general(x, y, k, 2 * k + 1)
}

/// Variant C (hybrid, table only): initialise from B (fallback v1), then
/// demean iterations.
fn esprit_variant_c(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let init = esprit_variant_b(x, y, k).or_else(|| esprit_frequencies(x, y, k))?;
    Some(demean_iterate(x, y, k, init))
}

/// Variant D: ESPRIT on the first difference of y. Differencing deletes the
/// constant pole (z=1) exactly while leaving every oscillatory pole
/// e^{+-i b h} unchanged (amplitudes scaled by |e^{ibh}-1|), restoring a
/// clean rank-2K Hankel problem for phase+constant signals.
fn esprit_variant_d(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    if y.len() < 3 || x.len() != y.len() {
        return None;
    }
    let yd: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
    esprit_frequencies(&x[..x.len() - 1], &yd, k)
}

/// Variant DR: demean iterations initialised from D.
fn esprit_variant_dr(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    esprit_variant_d(x, y, k).map(|f| demean_iterate(x, y, k, f))
}

/// v2 estimator (selection): candidate frequency sets {v1, D, DR} scored by
/// the joint sin+cos+constant LS residual MSE on the original y; the best
/// wins. Selection is what makes the constant-aware paths safe on
/// constant-free signals (where v1's residual is ~0 and wins) and on exp
/// data (all ESPRIT candidates return None there, so the Prony fallback in
/// the caller applies unchanged). Returns None iff every candidate is None.
fn esprit_const_aware(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut best: Option<(f64, Vec<f64>)> = None;
    let consider = |cand: Option<Vec<f64>>, best: &mut Option<(f64, Vec<f64>)>| {
        if let Some(f) = cand {
            let (_, mse) = ls_sin_cos_const(x, y, &f);
            if best.as_ref().map_or(true, |(bm, _)| mse < *bm) {
                *best = Some((mse, f));
            }
        }
    };
    // Early exit: if v1 already explains y to numerical precision (clean
    // constant-free signals), skip the D/DR candidates entirely — their
    // residual cannot beat ~1e-20 relative, and the estimator cost stays at
    // v1 + one LS. Phase/noisy signals sit orders of magnitude above this.
    let v1 = esprit_frequencies(x, y, k);
    if let Some(f) = &v1 {
        let (_, mse) = ls_sin_cos_const(x, y, f);
        let scale = y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64;
        if mse <= 1e-14 * scale {
            return Some(f.clone());
        }
    }
    consider(v1, &mut best);
    let d = esprit_variant_d(x, y, k);
    if let Some(df) = &d {
        let dr = demean_iterate(x, y, k, df.clone());
        consider(Some(dr), &mut best);
    }
    consider(d, &mut best);
    best.map(|(_, f)| f)
}

/// Driver emulation (src/driver.rs spectral block): gate p in [6,16], ESPRIT
/// then Prony fallback on raw (x, y) — weights ignored — and override of the
/// declared indices. Returns (p0_spec, estimate_returned, median_est_ms).
fn spectral_override(case: &Case) -> (Vec<f64>, bool, f64) {
    let p_model = case.theta_true.len();
    let estimate = |x: &[f64], y: &[f64]| -> Option<Vec<f64>> {
        if !(6..=16).contains(&p_model) {
            return None;
        }
        esprit_const_aware(x, y, case.k).or_else(|| prony_rates(x, y, case.k))
    };
    let mut times = Vec::with_capacity(20);
    let mut result: Option<Vec<f64>> = None;
    for rep in 0..20 {
        let t0 = Instant::now();
        let est = estimate(&case.x, &case.y);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        if rep == 0 {
            result = est;
        }
    }
    let est_ms = median(&times);
    let mut p0_spec = case.p0.clone();
    let ok = match &result {
        Some(est) if est.len() == case.k => {
            for (&idx, &v) in case.freq_idx.iter().zip(est.iter()) {
                p0_spec[idx] = v;
            }
            true
        }
        _ => false,
    };
    (p0_spec, ok, est_ms)
}

/// Lininit-style acceptance guard (cf. the loss guard in `src/driver.rs`):
/// accept the spectral override only if the candidate's initial loss (one
/// residual evaluation through the public `Problem` API, weighted loss
/// identical to the fit driver's) is finite and strictly lower than the
/// original p0's initial loss. Returns (accepted_p0, accepted, guard_ms)
/// with guard_ms the median of 20 timed residual-pair evaluations; the
/// `Problem` bind itself is not charged (the driver builds it once per fit
/// regardless). Callers skip this when no estimate was returned.
fn apply_guard(
    model: &symbfitrs::Model,
    case: &Case,
    p0_cand: &[f64],
) -> (Vec<f64>, bool, f64) {
    let mut prob =
        Problem::new(model, vec![case.x.clone()], case.y.clone(), case.w.clone()).unwrap();
    let mut buf = vec![0.0; case.y.len()];
    let loss_of = |prob: &mut Problem, th: &[f64], buf: &mut Vec<f64>| -> f64 {
        let sse = prob.residual(th, buf);
        prob.loss(sse)
    };
    let loss_c = loss_of(&mut prob, p0_cand, &mut buf);
    let loss_o = loss_of(&mut prob, &case.p0, &mut buf);
    let accepted = p0_cand.iter().all(|v| v.is_finite())
        && loss_c.is_finite()
        && loss_c < loss_o;
    let mut times = Vec::with_capacity(20);
    for _ in 0..20 {
        let t0 = Instant::now();
        let _ = loss_of(&mut prob, p0_cand, &mut buf);
        let _ = loss_of(&mut prob, &case.p0, &mut buf);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    if accepted {
        (p0_cand.to_vec(), true, median(&times))
    } else {
        (case.p0.clone(), false, median(&times))
    }
}

/// Guarded candidate for one seed: no estimate -> no guard evals, no charge.
fn guarded_p0(
    model: &symbfitrs::Model,
    case: &Case,
    p0_ng: &[f64],
    est_ok: bool,
) -> (Vec<f64>, Option<bool>, f64) {
    if !est_ok {
        return (case.p0.clone(), None, 0.0);
    }
    let (p0_g, acc, ms) = apply_guard(model, case, p0_ng);
    (p0_g, Some(acc), ms)
}

// ------------------------------------------------------------------- metrics

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Canonical phase component (a, b, c): b >= 0, a >= 0, c in [-pi, pi).
fn canon_phase(a0: f64, b0: f64, c0: f64) -> [f64; 3] {
    let (mut a, mut b, mut c) = (a0, b0, c0);
    if b < 0.0 {
        a = -a;
        b = -b;
        c = -c;
    }
    if a < 0.0 {
        a = -a;
        c += std::f64::consts::PI;
    }
    c = (c + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI) - std::f64::consts::PI;
    [a, b, c]
}

fn components(theta: &[f64], fam: Fam, k: usize) -> (Vec<Vec<f64>>, f64) {
    match fam {
        Fam::Sin | Fam::Exp => ((0..k).map(|i| vec![theta[2 * i], theta[2 * i + 1]]).collect(), 0.0),
        Fam::Phase => {
            let comps = (0..k)
                .map(|i| canon_phase(theta[3 * i], theta[3 * i + 1], theta[3 * i + 2]).to_vec())
                .collect();
            (comps, theta[3 * k])
        }
    }
}

/// Best-permutation (bottleneck assignment) error over components; `extra`
/// floors the result (constant-term error for phase models).
fn best_match_err(est: &[Vec<f64>], tru: &[Vec<f64>], extra: f64) -> f64 {
    fn rec(i: usize, est: &[Vec<f64>], tru: &[Vec<f64>], used: &mut [bool], cur: f64, best: &mut f64) {
        if cur >= *best {
            return;
        }
        if i == tru.len() {
            *best = cur;
            return;
        }
        for j in 0..est.len() {
            if !used[j] {
                used[j] = true;
                let e = est[j]
                    .iter()
                    .zip(&tru[i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                rec(i + 1, est, tru, used, cur.max(e), best);
                used[j] = false;
            }
        }
    }
    if tru.is_empty() {
        return extra;
    }
    let mut best = f64::INFINITY;
    rec(0, est, tru, &mut vec![false; est.len()], 0.0, &mut best);
    best.max(extra)
}

fn param_err(est_params: &[f64], ref_params: &[f64], fam: Fam, k: usize) -> f64 {
    let (ec, ed) = components(est_params, fam, k);
    let (tc, td) = components(ref_params, fam, k);
    let extra = (ed - td).abs();
    best_match_err(&ec, &tc, extra)
}

fn truth_freqs_sorted(case: &Case) -> Vec<f64> {
    let mut f: Vec<f64> = case.freq_idx.iter().map(|&i| case.theta_true[i]).collect();
    f.sort_by(|a, b| a.partial_cmp(b).unwrap());
    f
}

// --------------------------------------------------------------------- fits

#[derive(Clone)]
struct FitRec {
    wall_ms: f64, // median fit wall (excludes estimator)
    total_ms: f64, // wall + est_ms (est_ms = 0 for the default arm)
    steps: usize,
    nfev: usize,
    loss: f64,
    perm_truth: f64,
    perm_ref: f64, // noisy only; = perm_truth otherwise
    success: bool,
    success_both: bool, // noisy: loss gate AND perm_ref <= 1e-4; else = success
}

#[allow(clippy::too_many_arguments)]
fn run_fit(
    model: &symbfitrs::Model,
    case: &Case,
    p0: &[f64],
    solver_budget_ms: f64,
    reps: usize,
    ref_params: Option<&[f64]>,
    ref_loss: Option<f64>,
    est_ms: f64,
) -> FitRec {
    let opts = FitOptions {
        budget_ms: solver_budget_ms.max(0.05),
        ..Default::default()
    };
    let mut walls = Vec::new();
    let mut last = None;
    for _ in 0..reps {
        let data = Data {
            x: vec![case.x.clone()],
            y: case.y.clone(),
            w: case.w.clone(),
            p0: Some(p0.to_vec()),
        };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        walls.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(r);
        if walls[0] > 80.0 {
            break; // slow fit: step counts are deterministic, one rep suffices
        }
    }
    let last = last.unwrap();
    let wall = median(&walls);
    let perm_truth = param_err(&last.params, &case.theta_true, case.fam, case.k);
    let perm_ref = match ref_params {
        Some(rp) => param_err(&last.params, rp, case.fam, case.k),
        None => perm_truth,
    };
    let (success, success_both) = match ref_loss {
        Some(rl) => {
            let s = last.loss <= 1.05 * rl;
            (s, s && perm_ref <= 1e-4)
        }
        None => {
            let s = last.loss <= 1e-16 && perm_truth <= 1e-4;
            (s, s)
        }
    };
    FitRec {
        wall_ms: wall,
        total_ms: wall + est_ms,
        steps: last.steps,
        nfev: last.nfev,
        loss: last.loss,
        perm_truth,
        perm_ref,
        success,
        success_both,
    }
}

/// Single-rep LONG fit returning (loss, params); used only to build the noisy
/// best-known reference (section c).
fn long_fit_params(
    model: &symbfitrs::Model,
    x: &[f64],
    y: &[f64],
    p0: &[f64],
) -> (f64, Vec<f64>) {
    let opts = FitOptions { budget_ms: LONG_MS, ..Default::default() };
    let data = Data { x: vec![x.to_vec()], y: y.to_vec(), w: None, p0: Some(p0.to_vec()) };
    let r = model.fit(data, &opts).unwrap();
    (r.loss, r.params)
}

// ----------------------------------------------------------------- reporting

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Base,
    Ng, // v2 estimator, no guard
    G,  // v2 estimator + acceptance guard (primary v2 arm)
}

struct SeedData {
    est_ms: f64,
    guard_ms: f64,
    guard_accepted: Option<bool>, // None when no estimate was returned
    est_ok: bool,
    est_freq_err: f64, // vs sorted truth freqs; NaN when no estimate (unused then)
    base: Vec<FitRec>, // [LONG, 5ms, 25ms], per arm:
    spec_ng: Vec<FitRec>,
    spec_g: Vec<FitRec>,
}

impl SeedData {
    fn rec(&self, arm: Arm, slot: usize) -> &FitRec {
        match arm {
            Arm::Base => &self.base[slot],
            Arm::Ng => &self.spec_ng[slot],
            Arm::G => &self.spec_g[slot],
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
enum Section {
    Weighted,
    Phase,
    Noisy(f64),
}

struct ClassResult {
    title: String,
    section: Section,
    noisy: bool,
    seeds: Vec<SeedData>,
}

fn med_of(recs: &[&FitRec], f: impl Fn(&FitRec) -> f64) -> f64 {
    median(&recs.iter().map(|r| f(r)).collect::<Vec<_>>())
}

fn print_row(label: &str, recs: &[&FitRec], ests: &[f64], is_spec: bool, noisy: bool) {
    let wall = med_of(recs, |r| r.wall_ms);
    let tot = med_of(recs, |r| r.total_ms);
    let steps = med_of(recs, |r| r.steps as f64);
    let nfev = med_of(recs, |r| r.nfev as f64);
    let loss = med_of(recs, |r| r.loss);
    let perr = med_of(recs, |r| r.perm_truth);
    let perr_ref = med_of(recs, |r| r.perm_ref);
    let succ = recs.iter().filter(|r| r.success).count();
    let both = recs.iter().filter(|r| r.success_both).count();
    let tot_txt = if is_spec {
        format!(" tot {:9.3}", tot)
    } else {
        "            ".to_string()
    };
    let _ = ests;
    if noisy {
        println!(
            "{:<46} medwall {:9.3}{} ms  medsteps {:>8.0}  mednfev {:>7.0}  medloss {:11.3e}  medperrT {:9.2e} medperrR {:9.2e}  gateL {}/{} both {}/{}",
            label, wall, tot_txt, steps, nfev, loss, perr, perr_ref, succ, recs.len(), both, recs.len()
        );
    } else {
        println!(
            "{:<46} medwall {:9.3}{} ms  medsteps {:>8.0}  mednfev {:>7.0}  medloss {:11.3e}  medperr {:9.2e}  gate {}/{}",
            label, wall, tot_txt, steps, nfev, loss, perr, succ, recs.len()
        );
    }
}

fn refs<'a>(seeds: &'a [SeedData], slot: usize, arm: Arm) -> Vec<&'a FitRec> {
    seeds.iter().map(|s| s.rec(arm, slot)).collect()
}

fn succ_count(seeds: &[SeedData], slot: usize, arm: Arm) -> usize {
    seeds.iter().filter(|s| s.rec(arm, slot).success).count()
}

/// Paired median speedup over seeds successful under both arms at `slot`.
fn paired_speedup(seeds: &[SeedData], slot: usize, arm: Arm) -> Option<(f64, usize)> {
    let ratios: Vec<f64> = seeds
        .iter()
        .filter(|s| s.base[slot].success && s.rec(arm, slot).success)
        .map(|s| s.base[slot].total_ms / s.rec(arm, slot).total_ms.max(1e-9))
        .collect();
    if ratios.is_empty() {
        None
    } else {
        Some((median(&ratios), ratios.len()))
    }
}

/// Paired median fit-free ceiling: base LONG wall / estimator time.
fn paired_ceiling(seeds: &[SeedData]) -> Option<f64> {
    let ratios: Vec<f64> = seeds
        .iter()
        .filter(|s| s.est_ok && s.est_ms > 0.0)
        .map(|s| s.base[B_LONG].wall_ms / s.est_ms)
        .collect();
    if ratios.is_empty() {
        None
    } else {
        Some(median(&ratios))
    }
}

fn print_class(cr: &ClassResult) {
    let seeds = &cr.seeds;
    let n = seeds.len();
    let est_ok = seeds.iter().filter(|s| s.est_ok).count();
    let est_ms_med = if seeds.is_empty() {
        0.0
    } else {
        median(&seeds.iter().map(|s| s.est_ms).collect::<Vec<_>>())
    };
    let ferrs: Vec<f64> = seeds.iter().filter(|s| s.est_ok).map(|s| s.est_freq_err).collect();
    let (fmed, fworst) = if ferrs.is_empty() {
        (f64::NAN, f64::NAN)
    } else {
        (median(&ferrs), ferrs.iter().cloned().fold(0.0f64, f64::max))
    };
    let g_acc = seeds.iter().filter(|s| s.guard_accepted == Some(true)).count();
    let g_tot = seeds.iter().filter(|s| s.guard_accepted.is_some()).count();
    let g_ms_med = if seeds.is_empty() {
        0.0
    } else {
        median(&seeds.iter().map(|s| s.guard_ms).collect::<Vec<_>>())
    };
    println!(
        "{}: est ok {}/{}  est med {:.3} ms  freq_err med {:.2e} [worst {:.2e}]  guard accepted {}/{} (guard med {:.4} ms)",
        cr.title, est_ok, n, est_ms_med, fmed, fworst, g_acc, g_tot, g_ms_med
    );
    let ests: Vec<f64> = seeds.iter().map(|s| s.est_ms).collect();
    print_row(&format!("{} base[LONG]", cr.title), &refs(seeds, B_LONG, Arm::Base), &ests, false, cr.noisy);
    print_row(&format!("{} v2ng[LONG]", cr.title), &refs(seeds, B_LONG, Arm::Ng), &ests, true, cr.noisy);
    print_row(&format!("{} v2g[LONG]", cr.title), &refs(seeds, B_LONG, Arm::G), &ests, true, cr.noisy);
    for (slot, cap) in [(B_5, 5.0), (B_25, 25.0)] {
        println!(
            "  [{:.0}ms] gates base {}/{} v2ng {}/{} v2g {}/{} | medloss base {:.2e} v2ng {:.2e} v2g {:.2e}",
            cap,
            succ_count(seeds, slot, Arm::Base),
            n,
            succ_count(seeds, slot, Arm::Ng),
            n,
            succ_count(seeds, slot, Arm::G),
            n,
            med_of(&refs(seeds, slot, Arm::Base), |r| r.loss),
            med_of(&refs(seeds, slot, Arm::Ng), |r| r.loss),
            med_of(&refs(seeds, slot, Arm::G), |r| r.loss),
        );
    }
    for (arm, nm) in [(Arm::Ng, "v2ng"), (Arm::G, "v2g")] {
        match paired_speedup(seeds, B_LONG, arm) {
            Some((sp, common)) => {
                println!("  LONG speedup {nm}: paired median {:.2}x over {} common successes", sp, common)
            }
            None => println!("  LONG speedup {nm}: n/a (no common successes)"),
        }
    }
    match paired_ceiling(seeds) {
        Some(c) => println!("  fit-free ceiling (paired med base wall / est): {:.2}x", c),
        None => println!("  fit-free ceiling: n/a (no estimates)"),
    }
    println!();
}

fn pooled_line(label: &str, seeds: &[&SeedData], arm: Arm, tag: &str) {
    let total = seeds.len();
    let base_succ = seeds.iter().filter(|s| s.base[B_LONG].success).count();
    let spec_succ = seeds.iter().filter(|s| s.rec(arm, B_LONG).success).count();
    let ratios: Vec<f64> = seeds
        .iter()
        .filter(|s| s.base[B_LONG].success && s.rec(arm, B_LONG).success)
        .map(|s| s.base[B_LONG].total_ms / s.rec(arm, B_LONG).total_ms.max(1e-9))
        .collect();
    let common = ratios.len();
    let sp_med = if ratios.is_empty() { f64::NAN } else { median(&ratios) };
    let ceil_med = {
        let ceil_ratios: Vec<f64> = seeds
            .iter()
            .filter(|s| s.est_ok && s.est_ms > 0.0)
            .map(|s| s.base[B_LONG].wall_ms / s.est_ms)
            .collect();
        if ceil_ratios.is_empty() {
            f64::NAN
        } else {
            median(&ceil_ratios)
        }
    };
    let g5b = seeds.iter().filter(|s| s.base[B_5].success).count();
    let g5s = seeds.iter().filter(|s| s.rec(arm, B_5).success).count();
    let g25b = seeds.iter().filter(|s| s.base[B_25].success).count();
    let g25s = seeds.iter().filter(|s| s.rec(arm, B_25).success).count();
    let meets = common * 2 >= total && sp_med >= 2.0;
    println!(
        "[{}] pooled {} {}: LONG gate base {}/{} arm {}/{} | common succ {} | paired median speedup {:.2}x | ceiling {:.2}x | gates@5ms base {}/{} arm {}/{} | gates@25ms base {}/{} arm {}/{}",
        if meets { "2x MET" } else { "2x NOT MET" },
        label,
        tag,
        base_succ,
        total,
        spec_succ,
        total,
        common,
        sp_med,
        ceil_med,
        g5b,
        total,
        g5s,
        total,
        g25b,
        total,
        g25s,
        total
    );
}

/// Pooled verdicts: the guard arm carries the official tag; the no-guard arm
/// is printed alongside (same rule) so the guard's effect is visible pooled.
fn verdict(label: &str, classes: &[&ClassResult]) {
    let seeds: Vec<&SeedData> = classes.iter().flat_map(|c| c.seeds.iter()).collect();
    pooled_line(label, &seeds, Arm::G, "v2+guard");
    pooled_line(label, &seeds, Arm::Ng, "v2-noguard");
}

// ----------------------------------------------------------------- class runs

fn run_case_budgets(
    model: &symbfitrs::Model,
    case: &Case,
    p0_ng: &[f64],
    p0_g: &[f64],
    est_ms: f64,
    guard_ms: f64,
    ref_params: Option<&[f64]>,
    ref_loss: Option<f64>,
) -> (Vec<FitRec>, Vec<FitRec>, Vec<FitRec>) {
    let mut base = Vec::with_capacity(3);
    let mut ng = Vec::with_capacity(3);
    let mut g = Vec::with_capacity(3);
    // LONG (estimator/guard added to totals; cap is 2000 ms so no deduction
    // subtlety at these scales, deduction applied uniformly below anyway).
    base.push(run_fit(model, case, &case.p0, LONG_MS, 3, ref_params, ref_loss, 0.0));
    ng.push(run_fit(model, case, p0_ng, LONG_MS, 3, ref_params, ref_loss, est_ms));
    g.push(run_fit(
        model,
        case,
        p0_g,
        LONG_MS,
        3,
        ref_params,
        ref_loss,
        est_ms + guard_ms,
    ));
    for &cap in &CAPS {
        base.push(run_fit(model, case, &case.p0, cap, 3, ref_params, ref_loss, 0.0));
        // Driver emulation: estimator (+guard) time comes out of the cap.
        ng.push(run_fit(model, case, p0_ng, cap - est_ms, 3, ref_params, ref_loss, est_ms));
        g.push(run_fit(
            model,
            case,
            p0_g,
            cap - est_ms - guard_ms,
            3,
            ref_params,
            ref_loss,
            est_ms + guard_ms,
        ));
    }
    (base, ng, g)
}

/// Estimator-only variant comparison (printed before the phase fits):
/// freq error vs truth for v1 / A / B / C on phase-offset K=3/5 and clean-sin
/// sanity cases (near generators; truth/y identical for near/far).
fn print_freq_variants(seeds: &[u64]) {
    type EstFn = fn(&[f64], &[f64], usize) -> Option<Vec<f64>>;
    let variants: Vec<(&str, EstFn)> = vec![
        ("v1   rank2K", esprit_frequencies),
        ("A    demean(v1)", esprit_variant_a),
        ("B    rank2K+1", esprit_variant_b),
        ("C    hybrid(B)", esprit_variant_c),
        ("D    diff", esprit_variant_d),
        ("DR   diff+demean", esprit_variant_dr),
        ("SEL  v2 selected", esprit_const_aware),
    ];
    let groups: Vec<(String, Vec<Case>)> = vec![
        (
            "PHASE K=3".to_string(),
            seeds.iter().map(|&s| phase_sin_mixture(3, true, s)).collect(),
        ),
        (
            "PHASE K=5".to_string(),
            seeds.iter().map(|&s| phase_sin_mixture(5, true, s)).collect(),
        ),
        (
            "clean sin K=3 (sanity)".to_string(),
            seeds.iter().map(|&s| sin_mixture(6, true, s)).collect(),
        ),
        (
            "clean sin K=5 (sanity)".to_string(),
            seeds.iter().map(|&s| sin_mixture(10, true, s)).collect(),
        ),
    ];
    println!("--- estimator variants: freq err med [worst], ok n/10 (estimator only) ---");
    for (gname, cases) in &groups {
        for (vname, f) in &variants {
            let mut errs: Vec<f64> = Vec::new();
            let mut ok = 0usize;
            for case in cases {
                if let Some(est) = f(&case.x, &case.y, case.k) {
                    ok += 1;
                    let tru = truth_freqs_sorted(case);
                    let mut e = est.clone();
                    e.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    if e.len() == tru.len() {
                        errs.push(
                            e.iter()
                                .zip(&tru)
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f64, f64::max),
                        );
                    }
                }
            }
            if errs.is_empty() {
                println!("{gname} {vname}: ok {ok}/10  (no full estimates)");
            } else {
                println!(
                    "{gname} {vname}: ok {ok}/10  freq_err med {:.2e} [worst {:.2e}]",
                    median(&errs),
                    errs.iter().cloned().fold(0.0f64, f64::max)
                );
            }
        }
    }
    println!();
}

fn seed_freq_err(case: &Case, est_ok: bool, p0_spec: &[f64]) -> f64 {
    if !est_ok {
        return f64::NAN;
    }
    let est_f: Vec<f64> = case.freq_idx.iter().map(|&i| p0_spec[i]).collect();
    let tru = truth_freqs_sorted(case);
    est_f
        .iter()
        .zip(&tru)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max)
}

fn main() {
    let seeds: Vec<u64> = (101..=110).collect();
    println!("== spectral_extra: weighted / phase-offset / noisy robustness ==");
    println!("10 seeds/class (101..=110); budgets LONG {}ms + caps 5/25ms; spectral arm = copied ESPRIT/Prony, driver-emulated (see header)\n", LONG_MS);

    let mut weighted: Vec<ClassResult> = Vec::new();
    let mut phase: Vec<ClassResult> = Vec::new();
    let mut noisy: Vec<ClassResult> = Vec::new();

    // ---------------- (a) WEIGHTED sin/exp ----------------
    println!("--- (a) WEIGHTED: noise-free y, w~U[0.1,10] in fit; estimator ignores w ---");
    for fam in [Fam::Sin, Fam::Exp] {
        for &k in &[3usize, 5usize] {
            let p = 2 * k;
            let kind = if fam == Fam::Sin { "sin" } else { "exp" };
            let proto = if fam == Fam::Sin {
                sin_mixture(p, true, seeds[0])
            } else {
                exp_mixture(p, true, seeds[0])
            };
            let model = compile(&proto.expr, &["x".to_string()], None).unwrap();
            for near in [true, false] {
                let title = format!(
                    "W {kind} K={k} p={p} {}",
                    if near { "near" } else { "far" }
                );
                println!("running {title} ...");
                let mut sdata: Vec<SeedData> = Vec::new();
                for &seed in &seeds {
                    let mut case = if fam == Fam::Sin {
                        sin_mixture(p, near, seed)
                    } else {
                        exp_mixture(p, near, seed)
                    };
                    case.w = Some(weights_for(seed, case.x.len()));
                    let (p0_ng, est_ok, est_ms) = spectral_override(&case);
                    let ferr = seed_freq_err(&case, est_ok, &p0_ng);
                    let (p0_g, gacc, guard_ms) = guarded_p0(&model, &case, &p0_ng, est_ok);
                    let (base, ng, g) = run_case_budgets(
                        &model, &case, &p0_ng, &p0_g, est_ms, guard_ms, None, None,
                    );
                    sdata.push(SeedData {
                        est_ms,
                        guard_ms,
                        guard_accepted: gacc,
                        est_ok,
                        est_freq_err: ferr,
                        base,
                        spec_ng: ng,
                        spec_g: g,
                    });
                }
                let cr = ClassResult { title, section: Section::Weighted, noisy: false, seeds: sdata };
                print_class(&cr);
                weighted.push(cr);
            }
        }
    }

    // ---------------- (b) PHASE-OFFSET sin ----------------
    print_freq_variants(&seeds);
    println!("--- (b) PHASE-OFFSET sin: a_i*sin(b_i*x+c_i)+d; spectral overrides only b_i ---");
    for &k in &[3usize, 5usize] {
        let proto = phase_sin_mixture(k, true, seeds[0]);
        let model = compile(&proto.expr, &["x".to_string()], None).unwrap();
        for near in [true, false] {
            let title = format!(
                "PHASE sin K={k} p={} {}",
                3 * k + 1,
                if near { "near" } else { "far" }
            );
            println!("running {title} ...");
            let mut sdata: Vec<SeedData> = Vec::new();
            for &seed in &seeds {
                let case = phase_sin_mixture(k, near, seed);
                let (p0_ng, est_ok, est_ms) = spectral_override(&case);
                let ferr = seed_freq_err(&case, est_ok, &p0_ng);
                let (p0_g, gacc, guard_ms) = guarded_p0(&model, &case, &p0_ng, est_ok);
                let (base, ng, g) = run_case_budgets(
                    &model, &case, &p0_ng, &p0_g, est_ms, guard_ms, None, None,
                );
                sdata.push(SeedData {
                    est_ms,
                    guard_ms,
                    guard_accepted: gacc,
                    est_ok,
                    est_freq_err: ferr,
                    base,
                    spec_ng: ng,
                    spec_g: g,
                });
            }
            let cr = ClassResult { title, section: Section::Phase, noisy: false, seeds: sdata };
            print_class(&cr);
            phase.push(cr);
        }
    }

    // ---------------- (c) NOISY sin/exp ----------------
    println!("--- (c) NOISY: y += sigma*RMS(y)*N(0,1); noisy gate = loss <= 1.05*best-known ref ---");
    // Reference cache: (fam_code, K, seed, sigma_bits) -> (ref_loss, ref_params)
    let mut ref_cache: HashMap<(u8, usize, u64, u64), (f64, Vec<f64>)> = HashMap::new();
    for fam in [Fam::Sin, Fam::Exp] {
        let fam_code: u8 = if fam == Fam::Sin { 0 } else { 1 };
        for &k in &[3usize, 5usize] {
            let p = 2 * k;
            let kind = if fam == Fam::Sin { "sin" } else { "exp" };
            let proto = if fam == Fam::Sin {
                sin_mixture(p, true, seeds[0])
            } else {
                exp_mixture(p, true, seeds[0])
            };
            let model = compile(&proto.expr, &["x".to_string()], None).unwrap();
            for &sigma in &[1e-6f64, 1e-4] {
                for near in [true, false] {
                    let title = format!(
                        "NOISY {kind} K={k} p={p} sigma={sigma:.0e} {}",
                        if near { "near" } else { "far" }
                    );
                    println!("running {title} ...");
                    let mut sdata: Vec<SeedData> = Vec::new();
                    for &seed in &seeds {
                        let mut case = if fam == Fam::Sin {
                            sin_mixture(p, near, seed)
                        } else {
                            exp_mixture(p, near, seed)
                        };
                        case.y = add_noise(&case.y.clone(), sigma, seed);
                        // Best-known reference (spectral start excluded):
                        // LONG fits from near baseline start and oracle truth.
                        let key = (fam_code, k, seed, sigma.to_bits());
                        if !ref_cache.contains_key(&key) {
                            let clean_near = if fam == Fam::Sin {
                                sin_mixture(p, true, seed)
                            } else {
                                exp_mixture(p, true, seed)
                            };
                            let y_noisy = add_noise(&clean_near.y, sigma, seed);
                            let cand1 = long_fit_params(&model, &clean_near.x, &y_noisy, &clean_near.p0);
                            let cand2 = long_fit_params(
                                &model,
                                &clean_near.x,
                                &y_noisy,
                                &clean_near.theta_true,
                            );
                            let best = if cand2.0 < cand1.0 { cand2 } else { cand1 };
                            ref_cache.insert(key, best);
                        }
                        let (ref_loss, ref_params) = ref_cache.get(&key).unwrap().clone();
                        let (p0_ng, est_ok, est_ms) = spectral_override(&case);
                        let ferr = seed_freq_err(&case, est_ok, &p0_ng);
                        let (p0_g, gacc, guard_ms) = guarded_p0(&model, &case, &p0_ng, est_ok);
                        let (base, ng, g) = run_case_budgets(
                            &model,
                            &case,
                            &p0_ng,
                            &p0_g,
                            est_ms,
                            guard_ms,
                            Some(&ref_params),
                            Some(ref_loss),
                        );
                        sdata.push(SeedData {
                            est_ms,
                            guard_ms,
                            guard_accepted: gacc,
                            est_ok,
                            est_freq_err: ferr,
                            base,
                            spec_ng: ng,
                            spec_g: g,
                        });
                    }
                    let cr = ClassResult {
                        title,
                        section: Section::Noisy(sigma),
                        noisy: true,
                        seeds: sdata,
                    };
                    print_class(&cr);
                    noisy.push(cr);
                }
            }
        }
    }

    // ---------------- 2x verdicts (pooled per case type) ----------------
    println!("--- 2x verdicts (pooled; rule in header: >=50% common LONG successes AND paired median >= 2x) ---");
    verdict("(a) WEIGHTED", &weighted.iter().collect::<Vec<_>>());
    verdict("(b) PHASE-OFFSET", &phase.iter().collect::<Vec<_>>());
    for &sigma in &[1e-6f64, 1e-4] {
        let cls: Vec<&ClassResult> = noisy
            .iter()
            .filter(|c| c.section == Section::Noisy(sigma))
            .collect();
        verdict(&format!("(c) NOISY sigma={sigma:.0e}"), &cls);
    }
    println!("done.");
}
