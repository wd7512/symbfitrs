//! Constant-aware ESPRIT v2 measurement (`src/spectral.rs`, feature
//! `spectral-init`): does the upgraded sinusoid estimator fix the
//! odd-p-with-constant collapse (window sweep: v1 freq error ~0.25-0.47
//! and wall-negative fits at p=5/7) without hurting clean even-p signals?
//!
//! HOW THE SPECTRAL ARMS ARE REALISED (driver emulation, public API only):
//! This bin is built without `--features spectralinit` (the fitbench
//! harness builds the plain crate), so it cannot call
//! `symbfitrs::spectral::esprit_frequencies`. Instead the estimator code
//! between the `BEGIN/END estimators copied from src/spectral.rs` markers
//! is COPIED VERBATIM from `src/spectral.rs` (leading `pub ` stripped from
//! the two public entry points; logic unchanged): `esprit_v1` (the
//! original rank-2k ESPRIT core), `ls_sin_cos_const`, `demean_iterate`,
//! `esprit_frequencies` (the v2 constant-aware selector: candidates
//! {v1, demeaned-diff, diff} scored by the joint `[sin, cos, 1]` LS
//! residual, with the `1e-14 * mean(y^2)` early exit), plus `prony_rates`
//! and helpers. Verify with:
//!   python3 -c 'extract src and bin estimator regions, strip pub, diff'
//! (see the run log / task report; the regions diff empty). The driver
//! block in `src/driver.rs` is emulated as in `windowsweep.rs`: gate
//! `p in [2,10]` (current `SPECTRAL_MAX_P=10` in `src/constants.rs`),
//! ESPRIT then Prony fallback on the raw `(x, y)`, override ONLY the
//! declared `b_i` entries of p0 (keeping amplitudes and the odd-p
//! constant). Estimator time is charged like the driver: median of 20
//! timed runs per seed (first run's estimate used), ADDED to the
//! spectral arm's reported wall and DEDUCTED from the solver budget
//! passed to `fit`. Bounds clamping skipped (no bounds used).
//!
//! GENERATORS: `sin_mixture` copied from `windowsweep.rs`/`../main.rs`:
//! x in [0,1], m = max(64, 4p), a = +/-U[0.5,1.5], b stratified in
//! [1, 4*pi]; odd p adds a trailing constant `c ~ U[-0.5,0.5]`. Near p0
//! perturbs truth by 0.05*width*N(0,1); far p0 redraws each range.
//!
//! PROTOCOL: p in {5,7,10} sin mixtures, near/far, seeds 101..=110
//! (10/class); budgets 5 and 25 ms (solver cap after estimator
//! deduction); 5 reps per (case, budget, arm), median wall per seed,
//! then median over seeds. Three arms: base (p0 unchanged), spec-v1
//! (v1 ESPRIT core override), spec-v2 (constant-aware override).
//! Gate success per seed: loss <= 1e-16 AND best-permutation
//! (bottleneck assignment over (a,b) components, constant error as an
//! extra floor for odd p) parameter error <= 1e-4. An estimator-only
//! table (v1 vs v2 freq error, med/worst over 10 seeds) is printed
//! first for p=5,7,10 plus clean p=8 (even, no constant; early-exit
//! sanity).
//!
//! 2x CRITERION: the primary class is the one v2 targets — odd-p
//! constant-bearing sin mixtures p in {5,7}, near+far x 10 seeds = 40
//! seed-cases per budget (p=10 even is the control class). A class
//! "meets 2x" iff spec-v2 gates >= base gates AND the paired median
//! speedup (base total wall / spec-v2 total wall) over common successes
//! is >= 2.0 with common successes covering at least half the class
//! (>=20/40 pooled, >=8/20 per p in the per-p tag). `regress` if v2
//! gates < base gates or ratio-of-medians < 0.9 with no rescue. The
//! fit-free ceiling (paired median base wall / v2 estimator time) is
//! printed alongside: ceiling < 2 means 2x is impossible even with a
//! free spectral fit. Negative results are reported as-is.

#![allow(dead_code)]

use std::f64::consts::PI;
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::{compile, Data, FitOptions};

// ---------------------------------------------------------------- generators
// Copied from windowsweep.rs `sin_mixture` (identical to ../main.rs).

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
    expr: String,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    theta_true: Vec<f64>,
    k: usize,
    odd: bool,
    freq_idx: Vec<usize>,
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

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
    let freq_idx: Vec<usize> = (0..k).map(|i| 2 * i + 1).collect();
    Case { expr, x, y, p0, theta_true, k, odd, freq_idx }
}

// ======================= BEGIN estimators copied from src/spectral.rs =======================
const W_LO: f64 = 0.5;
const W_HI: f64 = 4.0 * PI;

/// Least squares via SVD (nalgebra), singular values below `1e-13 * smax`
/// truncated; zeros if the solve fails. Copied from the bench bin.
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

/// Common precondition check: equal lengths, `k >= 1`, all finite, and `x`
/// strictly increasing with constant spacing. Returns the spacing `h`.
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
        // 1e-9 relative on the spacing, plus a few ulps of the abscissae so a
        // linspace-generated grid at a large offset still passes.
        let tol = 1e-9 * h + 1e-12 * (1.0 + w[0].abs() + w[1].abs());
        if d <= 0.0 || (d - h).abs() > tol {
            return None;
        }
    }
    Some(h)
}

/// Deterministic farthest-first fill of frequencies from a 40-point grid on
/// [`W_LO`, `W_HI`], exactly as in the bench bin.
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

/// Deterministic farthest-first (in log) fill of rates from a 24-point
/// log grid on `[0.3, 6]`, exactly as in the bench bin.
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

/// SSE of the least-squares fit `a * f(x) + c` to `y`, from sufficient
/// statistics (`syy = Σy²`, `sy = Σy` supplied by the caller). `f64::INFINITY`
/// when the basis is (near-)constant so the 2x2 solve is singular.
fn affine_sse<F: Fn(f64) -> f64>(x: &[f64], y: &[f64], syy: f64, sy: f64, f: F) -> f64 {
    let m = x.len() as f64;
    let (mut sf, mut sff, mut sfy) = (0.0, 0.0, 0.0);
    for (&xi, &yi) in x.iter().zip(y) {
        let v = f(xi);
        sf += v;
        sff += v * v;
        sfy += v * yi;
    }
    let det = m * sff - sf * sf;
    if !(det > 0.0) {
        return f64::INFINITY;
    }
    let a = (m * sfy - sf * sy) / det;
    let c = (sff * sy - sf * sfy) / det;
    (syy - a * sfy - c * sy).max(0.0)
}

/// Cheap `k == 1` frequency estimate (no Hankel SVD): count zero crossings
/// of the demeaned signal for a first estimate (`b ≈ π·crossings/span`),
/// bracket it to ±1.5 alias periods, coarse-scan 7 points there, then
/// golden-section refine (12 iterations) on the 1-D linear-least-squares
/// residual `‖y − a·sin(bx) − c‖²`. Total ~22 residual evaluations of
/// length `m`; each evaluation generates `sin(b·x_i)` by the uniform-grid
/// recurrence `s_{i+1} = 2cos(bh)·s_i − s_{i−1}` (one sincos per evaluation,
/// then flops only — scalar libm `sin` per point costs ~4x the target).
/// Accepted only if the refined fit's relative RMS residual is below 1%
/// (clean sinusoids refine to ~0.1%; exponential data fits poorly and is
/// rejected so the caller falls back to [`prony_rates`]).
fn esprit_k1(x: &[f64], y: &[f64], h: f64) -> Option<Vec<f64>> {
    let m = y.len();
    if m < 8 {
        return None;
    }
    let mean = y.iter().sum::<f64>() / m as f64;
    let var = y.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / m as f64;
    let span = x[m - 1] - x[0];
    if !(var > 0.0) || !(span > 0.0) {
        return None;
    }
    let mut crossings = 0usize;
    let mut prev = 0.0f64;
    for &v in y {
        let s = v - mean;
        if s != 0.0 {
            if prev != 0.0 && (s < 0.0) != (prev < 0.0) {
                crossings += 1;
            }
            prev = s;
        }
    }
    if crossings == 0 {
        return None;
    }
    let b_zc = PI * crossings as f64 / span;
    let half = 1.5 * PI / span;
    let lo = (b_zc - half).max(0.2);
    let hi = (b_zc + half).min(4.0 * PI + 0.5);
    if hi <= lo {
        return None;
    }
    let syy: f64 = y.iter().map(|v| v * v).sum();
    let sy: f64 = y.iter().sum();
    // Residual via recurrence-generated sin values (uniform grid, spacing h).
    let resid = |b: f64| -> f64 {
        let (s0, c0) = (b * x[0]).sin_cos();
        let (sb, cb) = (b * h).sin_cos();
        let two_cos = 2.0 * cb;
        let (mut s_prev, mut s_cur) = (s0, s0 * cb + c0 * sb);
        let (mut sf, mut sff, mut sfy) = (s0, s0 * s0, s0 * y[0]);
        sf += s_cur;
        sff += s_cur * s_cur;
        sfy += s_cur * y[1];
        for &yi in &y[2..] {
            let s_next = two_cos * s_cur - s_prev;
            sf += s_next;
            sff += s_next * s_next;
            sfy += s_next * yi;
            s_prev = s_cur;
            s_cur = s_next;
        }
        let mf = m as f64;
        let det = mf * sff - sf * sf;
        if !(det > 0.0) {
            return f64::INFINITY;
        }
        let a = (mf * sfy - sf * sy) / det;
        let c = (sff * sy - sf * sfy) / det;
        (syy - a * sfy - c * sy).max(0.0)
    };
    const GRID: usize = 7;
    let step = (hi - lo) / (GRID - 1) as f64;
    let (mut best_i, mut best_v) = (0usize, f64::INFINITY);
    for i in 0..GRID {
        let v = resid(lo + step * i as f64);
        if v < best_v {
            best_v = v;
            best_i = i;
        }
    }
    let (mut a, mut b) = (
        (lo + step * best_i.saturating_sub(1) as f64).max(lo),
        (lo + step * (best_i + 1).min(GRID - 1) as f64).min(hi),
    );
    let gr = (5.0f64.sqrt() - 1.0) / 2.0;
    let (mut c, mut d) = (b - gr * (b - a), a + gr * (b - a));
    let (mut fc, mut fd) = (resid(c), resid(d));
    for _ in 0..12 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = resid(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = resid(d);
        }
    }
    let b_best = 0.5 * (a + b);
    let rel = (resid(b_best) / m as f64).sqrt() / var.sqrt();
    if rel < 1e-2 {
        Some(vec![b_best])
    } else {
        None
    }
}

/// V1 ESPRIT core for `k >= 2`: truncate the Hankel matrix SVD to the
/// rank-`2k` signal subspace, solve the shift invariance `U1 * Phi = U2`
/// by least squares, and read frequencies off the eigenvalue angles
/// (`b = angle / h`). Roots must sit near the unit circle
/// (`| |z| - 1 | < 0.25`) with implied frequency in `[0.2, 4*pi + 0.5]`
/// to be accepted; roots of a decaying exponential (real, inside the
/// circle, angle ~0) are rejected there. If at most half of the expected
/// roots pass the tighter unit-circle check (`< 0.1`) this returns `None`
/// rather than mostly grid-filled guesses — a minority passing is
/// consistent with off-signal scatter (measured: 1 of 5 seeds of a clean
/// exp mixture produced a spurious tight root) — so the caller can fall
/// back to [`prony_rates`]. Accepted frequencies beyond `k` are
/// truncated; missing slots are grid-filled. Returns `k` frequencies
/// sorted ascending.
fn esprit_v1(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let h = uniform_step(x, y, k)?;
    let m = y.len();
    let ord = 2 * k;
    if m < ord + 2 {
        return None;
    }
    let l = m / 2; // Hankel window rows
    let cols = m - l + 1;
    // The shift-invariance solve needs both Hankel dims to exceed the
    // subspace dimension (the bench bin relied on m >> k for this).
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
    // Signal subspace Uk (l x ord), shift-invariance solve U1 * Phi = U2.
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
        let ang = z.im.atan2(z.re); // (-pi, pi]
        // Plausibility filter (bench bin): true roots are on the unit
        // circle with small positive angles. Reject off-circle scatter and
        // the zero-angle roots of non-oscillatory signals.
        let f = ang / h;
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && (0.2..4.0 * PI + 0.5).contains(&f) {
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

/// Joint linear least squares of `y` on `[sin(f_j x), cos(f_j x)]_j + 1`;
/// returns `(constant coefficient, residual MSE)`. The sin+cos basis spans
/// `a*sin(bx + c)` at any phase, so this estimates a constant term without
/// knowing phases/amplitudes, and the MSE scores a candidate frequency
/// set on the original signal.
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

/// Demean refinement: LS-estimate the constant at the current frequencies,
/// subtract it, and re-run the v1 core ESPRIT on the demeaned signal
/// (two iterations). Keeps the last good frequencies if a re-run returns
/// `None`. Deliberately calls [`esprit_v1`], not the public v2 entry
/// point, so it cannot recurse.
fn demean_iterate(x: &[f64], y: &[f64], k: usize, mut f: Vec<f64>) -> Vec<f64> {
    for _ in 0..2 {
        let d = ls_sin_cos_const(x, y, &f).0;
        let yd: Vec<f64> = y.iter().map(|v| v - d).collect();
        match esprit_v1(x, &yd, k) {
            Some(f2) => f = f2,
            None => break,
        }
    }
    f
}

/// Constant-aware (v2) estimate of `k` angular frequencies of an undamped
/// sinusoid mixture `y[t] = sum_i a_i sin(b_i x[t])` (+ optional constant,
/// any phase per term) on a uniform grid. Candidates:
///
/// 1. the v1 ESPRIT estimate on `y` ([`esprit_v1`], rank-`2k`);
/// 2. ESPRIT on the first difference `dy[i] = y[i+1] - y[i]` (grid step
///    `h` unchanged): differencing deletes a constant pole at `z = 1`
///    exactly and leaves every oscillatory pole `e^{+-i b h}` unchanged,
///    restoring a clean rank-`2k` Hankel problem;
/// 3. demean iterations of (2): LS-estimate the constant at those
///    frequencies on the original `y`, subtract it, and re-run the v1
///    core on the demeaned signal ([`demean_iterate`], two rounds).
///
/// Each candidate is scored by the joint `[sin(b_i x), cos(b_i x), 1]`
/// linear-least-squares residual MSE on the original `y`
/// ([`ls_sin_cos_const`]); the best wins (ties keep the earlier candidate
/// in the order v1, demeaned-diff, diff). Early exit: if the v1
/// candidate's residual is `<= 1e-14 * mean(y^2)` it is returned
/// immediately — clean constant-free signals (where v1 is already exact
/// to numerical precision) keep the v1 cost (one Hankel SVD + one small
/// LS) and the v1 values bit-for-bit. Returns `None` iff every candidate
/// is `None` (e.g. exponential data, where all ESPRIT candidates reject
/// the real roots, leaving the [`prony_rates`] fallback unchanged).
/// `k == 1` keeps the cheap [`esprit_k1`] path, whose affine LS residual
/// already absorbs a constant.
fn esprit_frequencies(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let h = uniform_step(x, y, k)?;
    if k == 1 {
        return esprit_k1(x, y, h);
    }
    let mut best: Option<(f64, Vec<f64>)> = None;
    let consider = |cand: Option<Vec<f64>>, best: &mut Option<(f64, Vec<f64>)>| {
        if let Some(f) = cand {
            let (_, mse) = ls_sin_cos_const(x, y, &f);
            let better = match best {
                None => true,
                Some((bm, _)) => mse < *bm,
            };
            if better {
                *best = Some((mse, f));
            }
        }
    };
    let v1 = esprit_v1(x, y, k);
    // Early exit: v1 already explains y to numerical precision (clean
    // constant-free signals keep v1 cost/quality); constant-bearing and
    // phase-offset signals sit orders of magnitude above this.
    if let Some(f) = &v1 {
        let (_, mse) = ls_sin_cos_const(x, y, f);
        let scale = y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64;
        if mse <= 1e-14 * scale {
            return Some(f.clone());
        }
    }
    consider(v1, &mut best);
    let yd: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
    let d = esprit_v1(&x[..x.len() - 1], &yd, k);
    if let Some(df) = &d {
        let dr = demean_iterate(x, y, k, df.clone());
        consider(Some(dr), &mut best);
    }
    consider(d, &mut best);
    best.map(|(_, f)| f)
}

/// Mean squared residual of the exponential-amplitude least-squares fit at
/// candidate `rates` (bench bin's stride-selection score).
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

/// Cheap `k == 1` rate estimate (no recurrence SVD): first differences of
/// `a·r^t + c` are themselves geometric with the same ratio `r = e^{−bh}`
/// (the constant cancels), so `r` is the least-squares ratio of successive
/// differences. Accepted only if the implied `a·exp(−bx) + c` least-squares
/// fit has relative RMS residual below 1% (sinusoid data is rejected).
fn prony_k1(x: &[f64], y: &[f64], h: f64) -> Option<Vec<f64>> {
    let m = y.len();
    if m < 8 {
        return None;
    }
    let mean = y.iter().sum::<f64>() / m as f64;
    let var = y.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / m as f64;
    if !(var > 0.0) {
        return None;
    }
    let (mut num, mut den) = (0.0, 0.0);
    let mut prev_d = y[1] - y[0];
    for t in 1..m - 1 {
        let d = y[t + 1] - y[t];
        num += d * prev_d;
        den += prev_d * prev_d;
        prev_d = d;
    }
    if !(den > 0.0) {
        return None;
    }
    let r = num / den;
    if !(r > 0.02 && r < 1.0) {
        return None;
    }
    let b = -r.ln() / h;
    if !(0.01..50.0).contains(&b) {
        return None;
    }
    let syy: f64 = y.iter().map(|v| v * v).sum();
    let sy: f64 = y.iter().sum();
    let rel = (affine_sse(x, y, syy, sy, |xi| (-b * xi).exp()) / m as f64).sqrt() / var.sqrt();
    if rel < 1e-2 {
        Some(vec![b])
    } else {
        None
    }
}

/// Estimate `k` decay rates of `y[t] = sum_i a_i exp(-b_i x[t])` on a
/// uniform grid via Prony's method: the samples satisfy an order-`k`
/// linear recurrence; solve for its coefficients by least squares on a
/// Hankel (shifted-window) system, take companion-matrix eigenvalues as
/// the per-step roots `r_i`, and report `b_i = -ln(r_i) / h`.
///
/// Strides `{1, 2, 4, 8}` are tried (stride 1 is badly conditioned for
/// larger `k` in the bench experiments) and scored by the full-data
/// residual after an amplitude solve, preferring the larger stride on
/// near-ties, as in the bench bin. Roots count as valid only when
/// near-real with `0.02 < r < 1` and the resulting rate in `[0.01, 50]`;
/// missing slots are log-grid filled. Unlike the bench bin's always-one
/// fallback, this returns `None` when no stride is feasible or no stride
/// yields a valid root, so the caller can keep its own start (e.g. on
/// sinusoid data, whose roots are complex pairs). Returns `k` rates sorted
/// ascending. `k == 1` takes the cheap [`prony_k1`] path (no SVD).
fn prony_rates(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let h = uniform_step(x, y, k)?;
    if k == 1 {
        return prony_k1(x, y, h);
    }
    let mut best: Option<(f64, Vec<f64>, usize, usize)> = None; // (mse, rates, valid, stride)

    for &stride in &[1usize, 2, 4, 8] {
        let seq: Vec<f64> = y.iter().step_by(stride).copied().collect();
        let n = seq.len();
        if n < 2 * k || stride >= x.len() {
            continue; // need at least k recurrence equations
        }
        let h = x[stride] - x[0];
        if h <= 0.0 {
            continue;
        }
        // Hankel recurrence system: z_t = sum_j c_j z_{t-k+j}, t = k..n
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

        // Companion matrix: subdiagonal ones, last column = coef.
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
// ======================= END estimators copied from src/spectral.rs =======================

// ------------------------------------------------------- driver emulation

const SPECTRAL_MIN_P: usize = 2;
const SPECTRAL_MAX_P: usize = 10;

/// Driver emulation: gate p in [2,10], ESPRIT (v1 core or v2 selector)
/// then Prony fallback on raw (x, y).
fn driver_estimate(case: &Case, robust: bool) -> Option<Vec<f64>> {
    let p_model = case.theta_true.len();
    if !(SPECTRAL_MIN_P..=SPECTRAL_MAX_P).contains(&p_model) {
        return None;
    }
    let esp = if robust {
        esprit_frequencies(&case.x, &case.y, case.k)
    } else {
        esprit_v1(&case.x, &case.y, case.k)
    };
    esp.or_else(|| prony_rates(&case.x, &case.y, case.k))
}

/// Timed driver estimate: median of 20 runs, first run's estimate used.
fn timed_driver_estimate(case: &Case, robust: bool) -> (Option<Vec<f64>>, f64) {
    let mut times = Vec::with_capacity(20);
    let mut result: Option<Vec<f64>> = None;
    for rep in 0..20 {
        let t0 = Instant::now();
        let est = driver_estimate(case, robust);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        if rep == 0 {
            result = est;
        }
    }
    (result, median(&times))
}

/// Override only the declared b_i entries of p0 when an estimate of
/// length k was returned; otherwise p0 unchanged.
fn apply_override(case: &Case, est: &Option<Vec<f64>>) -> Vec<f64> {
    let mut p0 = case.p0.clone();
    if let Some(e) = est {
        if e.len() == case.k {
            for (&idx, &v) in case.freq_idx.iter().zip(e.iter()) {
                p0[idx] = v;
            }
        }
    }
    p0
}

/// Max |freq err| vs sorted truth (est is already sorted ascending).
fn freq_err(case: &Case, est: &[f64]) -> f64 {
    let mut tru: Vec<f64> = case.freq_idx.iter().map(|&i| case.theta_true[i]).collect();
    tru.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut e: Vec<f64> = est.to_vec();
    e.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if e.len() != tru.len() {
        return f64::NAN;
    }
    e.iter().zip(&tru).map(|(g, w)| (g - w).abs()).fold(0.0f64, f64::max)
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

/// Best-permutation (bottleneck assignment) parameter error over (a,b)
/// components; constant error floors the result for odd p.
fn param_err(est_params: &[f64], case: &Case) -> f64 {
    fn comps(theta: &[f64], k: usize) -> Vec<(f64, f64)> {
        (0..k).map(|i| (theta[2 * i], theta[2 * i + 1])).collect()
    }
    fn rec(
        i: usize,
        est: &[(f64, f64)],
        tru: &[(f64, f64)],
        used: &mut [bool],
        cur: f64,
        best: &mut f64,
    ) {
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
                let e = (est[j].0 - tru[i].0).abs().max((est[j].1 - tru[i].1).abs());
                rec(i + 1, est, tru, used, cur.max(e), best);
                used[j] = false;
            }
        }
    }
    let est = comps(est_params, case.k);
    let tru = comps(&case.theta_true, case.k);
    let extra = if case.odd {
        (est_params[2 * case.k] - case.theta_true[2 * case.k]).abs()
    } else {
        0.0
    };
    if tru.is_empty() {
        return extra;
    }
    let mut best = f64::INFINITY;
    rec(0, &est, &tru, &mut vec![false; est.len()], 0.0, &mut best);
    best.max(extra)
}

#[derive(Clone)]
struct FitRec {
    wall_ms: f64,
    total_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    perm_err: f64,
    success: bool,
}

fn run_fit(
    model: &symbfitrs::Model,
    case: &Case,
    p0: &[f64],
    solver_budget_ms: f64,
    reps: usize,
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
            w: None,
            p0: Some(p0.to_vec()),
        };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        walls.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(r);
        if walls[0] > 80.0 {
            break;
        }
    }
    let last = last.unwrap();
    let wall = median(&walls);
    let perm_err = param_err(&last.params, case);
    FitRec {
        wall_ms: wall,
        total_ms: wall + est_ms,
        steps: last.steps,
        nfev: last.nfev,
        loss: last.loss,
        perm_err,
        success: last.loss <= 1e-16 && perm_err <= 1e-4,
    }
}

fn print_row(label: &str, recs: &[FitRec], est_ms_med: f64, is_spec: bool) {
    let med = |f: &dyn Fn(&FitRec) -> f64| median(&recs.iter().map(f).collect::<Vec<_>>());
    let wall = med(&|r: &FitRec| r.wall_ms);
    let tot = med(&|r: &FitRec| r.total_ms);
    let share = if is_spec && tot > 0.0 {
        100.0 * est_ms_med / tot
    } else {
        0.0
    };
    let succ = recs.iter().filter(|r| r.success).count();
    println!(
        "{:<38} medwall {:9.3} tot {:9.3} ms  medsteps {:>7.0}  mednfev {:>7.0}  medloss {:10.2e}  medperr {:8.1e}  gate {}/{}  estmed {:.3} ms share {:.1}%",
        label,
        wall,
        tot,
        med(&|r: &FitRec| r.steps as f64),
        med(&|r: &FitRec| r.nfev as f64),
        med(&|r: &FitRec| r.loss),
        med(&|r: &FitRec| r.perm_err),
        succ,
        recs.len(),
        est_ms_med,
        share
    );
}

// ---------------------------------------------------------------------- main

const PS: [usize; 3] = [5, 7, 10];
const BUDGETS: [f64; 2] = [5.0, 25.0];
const REPS: usize = 5;

#[derive(Clone)]
struct PoolRec {
    base: FitRec,
    v1: FitRec,
    v2: FitRec,
    est1_ms: f64,
    est2_ms: f64,
    ok1: bool,
    ok2: bool,
}

#[derive(Clone)]
struct SeedFit {
    near: bool,
    bi: usize,
    base: FitRec,
    v1: FitRec,
    v2: FitRec,
    est1_ms: f64,
    est2_ms: f64,
}

/// Estimator-only freq-error table: v1 vs v2 for p in {5,7,10} plus
/// clean p=8 (even, no constant). y is identical near/far, so the near
/// generator supplies the cases.
fn print_freq_table(seeds: &[u64]) {
    println!("--- estimator-only: freq err med [worst], ok n/10 (v1 core vs v2 selector) ---");
    for &p in &[5usize, 7, 8, 10] {
        for (vname, robust) in [("v1", false), ("v2", true)] {
            let mut errs: Vec<f64> = Vec::new();
            let mut ok = 0usize;
            let mut worst_seed = 0u64;
            let mut worst_err = 0.0f64;
            for &s in seeds {
                let case = sin_mixture(p, true, s);
                let est = if robust {
                    esprit_frequencies(&case.x, &case.y, case.k)
                } else {
                    esprit_v1(&case.x, &case.y, case.k)
                };
                if let Some(e) = est {
                    if e.len() == case.k {
                        ok += 1;
                        let er = freq_err(&case, &e);
                        if er > worst_err {
                            worst_err = er;
                            worst_seed = s;
                        }
                        errs.push(er);
                    }
                }
            }
            if errs.is_empty() {
                println!("p={p:2} {vname}: ok {ok}/10  (no full estimates)");
            } else {
                println!(
                    "p={p:2} {vname}: ok {ok}/10  freq_err med {:.2e} [worst {:.2e} seed {}]",
                    median(&errs),
                    errs.iter().cloned().fold(0.0f64, f64::max),
                    worst_seed
                );
            }
        }
    }
    // Per-seed candidate breakdown for the odd-p classes: v1, D (diff),
    // DR (demean iterations of D), A (demean iterations of v1, diagnostic
    // only), SEL (the v2 selector actually landed in src/spectral.rs).
    println!("--- per-seed candidates (freq err; None = estimator rejected) ---");
    let fmt = |case: &Case, est: &Option<Vec<f64>>| match est {
        Some(e) => format!("{:.2e}", freq_err(case, e)),
        None => "None".to_string(),
    };
    for &p in &[5usize, 7] {
        for &s in seeds {
            let case = sin_mixture(p, true, s);
            let v1 = esprit_v1(&case.x, &case.y, case.k);
            let yd: Vec<f64> = case.y.windows(2).map(|w| w[1] - w[0]).collect();
            let d = esprit_v1(&case.x[..case.x.len() - 1], &yd, case.k);
            let dr = d.as_ref().map(|df| demean_iterate(&case.x, &case.y, case.k, df.clone()));
            let a = v1.as_ref().map(|f| demean_iterate(&case.x, &case.y, case.k, f.clone()));
            let sel = esprit_frequencies(&case.x, &case.y, case.k);
            println!(
                "p={p} seed{s}: v1={} D={} DR={} A={} SEL={}",
                fmt(&case, &v1),
                fmt(&case, &d),
                fmt(&case, &dr),
                fmt(&case, &a),
                fmt(&case, &sel)
            );
        }
    }
    println!();
}

fn print_pooled(label: &str, cases: &[PoolRec], budget: f64, min_common: usize) {
    let n = cases.len();
    let g_base = cases.iter().filter(|c| c.base.success).count();
    let g_v1 = cases.iter().filter(|c| c.v1.success).count();
    let g_v2 = cases.iter().filter(|c| c.v2.success).count();
    let rescues = cases.iter().filter(|c| !c.base.success && c.v2.success).count();
    let losses = cases.iter().filter(|c| c.base.success && !c.v2.success).count();
    let ratios: Vec<f64> = cases
        .iter()
        .filter(|c| c.base.success && c.v2.success)
        .map(|c| c.base.total_ms / c.v2.total_ms.max(1e-9))
        .collect();
    let common = ratios.len();
    let paired = if ratios.is_empty() { f64::NAN } else { median(&ratios) };
    let ratios1: Vec<f64> = cases
        .iter()
        .filter(|c| c.base.success && c.v1.success)
        .map(|c| c.base.total_ms / c.v1.total_ms.max(1e-9))
        .collect();
    let paired1 = if ratios1.is_empty() { f64::NAN } else { median(&ratios1) };
    let med_base = median(&cases.iter().map(|c| c.base.total_ms).collect::<Vec<_>>());
    let med_v2 = median(&cases.iter().map(|c| c.v2.total_ms).collect::<Vec<_>>());
    let rom = med_base / med_v2.max(1e-9);
    let ceil_ratios: Vec<f64> = cases
        .iter()
        .filter(|c| c.ok2 && c.est2_ms > 0.0)
        .map(|c| c.base.wall_ms / c.est2_ms)
        .collect();
    let ceiling = if ceil_ratios.is_empty() { f64::NAN } else { median(&ceil_ratios) };
    let est2_med = median(&cases.iter().map(|c| c.est2_ms).collect::<Vec<_>>());
    let est1_med = median(&cases.iter().map(|c| c.est1_ms).collect::<Vec<_>>());
    let regress = g_v2 < g_base || (rom < 0.9 && rescues == 0);
    let twox = !regress && common >= min_common && paired >= 2.0;
    let tag = if regress {
        "REGRESS"
    } else if twox {
        "2x"
    } else {
        "unit"
    };
    println!(
        "{label} @{budget:.0}ms [{tag:7}] gates base {g_base}/{n} v1 {g_v1}/{n} v2 {g_v2}/{n} rescues-vs-base {rescues} losses-vs-base {losses} | \
         common-v2 {common} paired-med-v2 {paired:.2}x paired-med-v1 {paired1:.2}x rom-v2 {rom:.2}x ceiling-v2 {ceiling:.2}x | est med v1 {est1_med:.3} ms v2 {est2_med:.3} ms"
    );
}

fn main() {
    let seeds: Vec<u64> = (101..=110).collect();
    println!("== spectral_robust: constant-aware ESPRIT v2 (sin, p=5/7/10) ==");
    println!(
        "budgets {BUDGETS:?} ms; 10 seeds (101..=110); {REPS} reps/seed-median-of-medians; \
         gate: loss<=1e-16 AND best-perm param err<=1e-4; spec wall = fit + estimator (est deducted from solver budget)\n"
    );
    print_freq_table(&seeds);

    // pooled[pi][bi]; odd_pool[bi] accumulates p=5 and p=7 (primary class).
    let mut pooled: Vec<Vec<Vec<PoolRec>>> =
        PS.iter().map(|_| BUDGETS.iter().map(|_| Vec::new()).collect()).collect();
    let mut odd_pool: Vec<Vec<PoolRec>> = BUDGETS.iter().map(|_| Vec::new()).collect();

    for (pi, &p) in PS.iter().enumerate() {
        let proto = sin_mixture(p, true, seeds[0]);
        let model = compile(&proto.expr, &["x".to_string()], None).unwrap();
        assert_eq!(proto.theta_true.len(), p, "generator p mismatch");

        let mut seed_fits: Vec<SeedFit> = Vec::new();
        for &seed in &seeds {
            let case = sin_mixture(p, true, seed);
            let (est1, est1_ms) = timed_driver_estimate(&case, false);
            let (est2, est2_ms) = timed_driver_estimate(&case, true);
            let ok1 = matches!(&est1, Some(e) if e.len() == case.k);
            let ok2 = matches!(&est2, Some(e) if e.len() == case.k);
            if ok1 {
                let e = est1.as_ref().unwrap();
                let _ = freq_err(&case, e);
            }
            for near in [true, false] {
                let c = sin_mixture(p, near, seed);
                assert_eq!(c.y, case.y);
                let p0_v1 = apply_override(&c, &est1);
                let p0_v2 = apply_override(&c, &est2);
                for (bi, &budget) in BUDGETS.iter().enumerate() {
                    let b = run_fit(&model, &c, &c.p0, budget, REPS, 0.0);
                    let s1 = run_fit(&model, &c, &p0_v1, budget - est1_ms, REPS, est1_ms);
                    let s2 = run_fit(&model, &c, &p0_v2, budget - est2_ms, REPS, est2_ms);
                    seed_fits.push(SeedFit {
                        near,
                        bi,
                        base: b.clone(),
                        v1: s1.clone(),
                        v2: s2.clone(),
                        est1_ms,
                        est2_ms,
                    });
                    let rec = PoolRec { base: b, v1: s1, v2: s2, est1_ms, est2_ms, ok1, ok2 };
                    pooled[pi][bi].push(rec.clone());
                    if p % 2 == 1 {
                        odd_pool[bi].push(rec);
                    }
                }
            }
        }
        for near in [true, false] {
            let nlabel = if near { "near" } else { "far" };
            for (bi, &budget) in BUDGETS.iter().enumerate() {
                let sel: Vec<&SeedFit> =
                    seed_fits.iter().filter(|s| s.near == near && s.bi == bi).collect();
                let base: Vec<FitRec> = sel.iter().map(|s| s.base.clone()).collect();
                let v1: Vec<FitRec> = sel.iter().map(|s| s.v1.clone()).collect();
                let v2: Vec<FitRec> = sel.iter().map(|s| s.v2.clone()).collect();
                let e1 = median(&sel.iter().map(|s| s.est1_ms).collect::<Vec<_>>());
                let e2 = median(&sel.iter().map(|s| s.est2_ms).collect::<Vec<_>>());
                print_row(&format!("sin p={p:2} {nlabel} @{budget:.0}ms base"), &base, 0.0, false);
                print_row(&format!("sin p={p:2} {nlabel} @{budget:.0}ms spec-v1"), &v1, e1, true);
                print_row(&format!("sin p={p:2} {nlabel} @{budget:.0}ms spec-v2"), &v2, e2, true);
            }
        }
        println!();
    }

    println!("== per-p pooled summary (sin near+far x 10 seeds = 20 cases/budget) ==");
    for (pi, &p) in PS.iter().enumerate() {
        for (bi, &budget) in BUDGETS.iter().enumerate() {
            print_pooled(&format!("p={p:2}"), &pooled[pi][bi], budget, 8);
        }
    }
    println!("\n== primary class: odd p=5+7 pooled (40 cases/budget; 2x needs >=20 common) ==");
    for (bi, &budget) in BUDGETS.iter().enumerate() {
        print_pooled("ODD p5+p7", &odd_pool[bi], budget, 20);
    }
    println!("\n== control class p=10 is printed in the per-p summary above ==");
}
