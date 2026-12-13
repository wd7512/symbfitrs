//! Data-driven starting values for mixture frequencies and decay rates.
//!
//! A fit of a sum of sinusoids (or decaying exponentials) started far from
//! the truth can crawl for thousands of Levenberg-Marquardt steps along a
//! flat valley. On a uniform grid the samples alone determine the
//! frequencies/rates: an undamped sinusoid mixture on a uniform grid has a
//! Hankel matrix of rank `2k`, and a decaying-exponential mixture satisfies
//! an order-`k` linear recurrence. [`esprit_frequencies`] and
//! [`prony_rates`] recover those numbers from the data (no truth, no start),
//! so the driver can seed the corresponding parameters near the optimum.
//!
//! Assumptions (all checked; violations return `None`):
//! * `k` (the number of mixture terms) is the detected term count
//!   ([`detect_mixture`]).
//! * `x` is a strictly increasing, uniformly spaced grid (spacing constant
//!   to ~1e-9 relative) and `y` has the same length. Non-uniform grids,
//!   non-finite values, mismatched lengths, `k == 0`, and sample counts too
//!   small for the Hankel/recurrence systems all return `None`.
//! * The signal is (to numerical precision) a clean, noiseless mixture of
//!   the stated kind. Noisy data degrades the subspace/recurrence estimates
//!   gracefully at best; this prototype does not model noise.
//!
//! Both estimators are deterministic (fixed SVD/eigensolves and fixed fill
//! grids, no RNG) and return exactly `k` values sorted ascending, except
//! that `None` means "no credible estimate" and the caller should keep its
//! own start. Missing slots (roots rejected by the validity filters below)
//! are filled from a fixed deterministic grid farthest-first, as in the
//! exploration bench bin this code is adapted from.
//!
//! Cheap kind routing ([`spectral_estimate`], used by the driver): an
//! O(m) shape check ([`exp_like`]) decides the estimator order. On
//! exp-like data a validated Prony estimate runs first -- ESPRIT would
//! otherwise burn a full Hankel SVD (~28 us at m=24) only to reject the
//! real roots and fall back to Prony anyway. On all other data ESPRIT
//! runs first, exactly as before. See [`exp_like`] for the rule and the
//! measured separation behind it.
//!
//! The sinusoid estimator is constant-aware (v2): a constant term is a
//! rank-1 Hankel component (pole at `z = 1`), so on odd-`p` (constant-
//! bearing) mixtures the rank-`2k` ESPRIT subspace is misspecified and its
//! frequencies collapse (window sweep: errors ~0.25-0.47 at p=5/7). V2
//! scores the plain estimate plus ESPRIT on the first difference (which
//! deletes the constant pole exactly) and its demeaned refinement by the
//! joint `[sin, cos, 1]` least-squares residual, keeping the best; clean
//! constant-free signals take an early exit at the v1 estimate. See
//! [`esprit_frequencies`].

use std::f64::consts::PI;

use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::tape::{Bin, Op, Program, Un};

use nalgebra::{DMatrix, DVector};

/// Frequency search range for ESPRIT roots and the grid fill. Mirrors the
/// bench generator's stratified truth range `b in [1, 4*pi]`.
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
    let cand: Vec<f64> = (0..40)
        .map(|i| W_LO + (W_HI - W_LO) * i as f64 / 39.0)
        .collect();
    while out.len() < k {
        let mut best_c = cand[0];
        let mut best_d = f64::NEG_INFINITY;
        for &cv in &cand {
            let d = out
                .iter()
                .map(|&r| (cv - r).abs())
                .fold(f64::INFINITY, f64::min);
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
    rates
}

/// SSE of the least-squares fit `a * f(x) + c` to `y`, from sufficient
/// statistics (`syy = Σy²`, `sy = Σy` supplied by the caller). `f64::INFINITY`
/// when the basis is (near-)constant so the 2x2 solve is singular.
// NaN-catching by design: `!(det > 0)` must reject a NaN determinant.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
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
// One cohesive 1-D search (crossing estimate, coarse scan, golden refine)
// sharing one recurrence residual closure; splitting threads that closure.
#[allow(clippy::too_many_lines)]
// NaN-catching by design: `!(var > 0)` / `!(det > 0)` must reject NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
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
pub fn esprit_frequencies(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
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
            let r = yi
                - rates
                    .iter()
                    .zip(&amps)
                    .map(|(&b, &amp)| amp * (-b * xi).exp())
                    .sum::<f64>();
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
// NaN-catching by design: `!(var > 0)` / `!(den > 0)` must reject NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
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

/// One stride of the Prony recurrence solve: decimate by `stride`, solve
/// the order-`k` recurrence by least squares, take companion eigenvalues,
/// and filter roots (near-real, `0.02 < r < 1`, rate in `[0.01, 50]`);
/// missing slots are log-grid filled and the result sorted ascending.
/// Returns `(rates, valid)` where `valid` is the root-filter count before
/// filling, or `None` when the stride is infeasible (fewer than `2k`
/// decimated samples, or a non-positive decimated step).
fn prony_stride_rates(x: &[f64], y: &[f64], k: usize, stride: usize) -> Option<(Vec<f64>, usize)> {
    let seq: Vec<f64> = y.iter().step_by(stride).copied().collect();
    let n = seq.len();
    if n < 2 * k || stride >= x.len() {
        return None; // need at least k recurrence equations
    }
    let h = x[stride] - x[0];
    if h <= 0.0 {
        return None;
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
    Some((rates, valid))
}

/// Cheap-path stride rule: the smallest power of two `>= m / (4k)`, at
/// least 1 and at most 8, so the decimated length lies in `(2k, 4k]` (the
/// recurrence system is overdetermined by 1-3x) whenever the caps allow.
/// Small strides cluster the per-step roots `e^{-b·h·stride}` near 1
/// (companion-polynomial conditioning degrades, worst at larger `k`);
/// large strides push fast roots toward 0 and shrink the equation count.
/// Measured on Lanczos-like data (m=24..64, k=2..5): this rule tracks the
/// full scan's accuracy on clean data (median relative rate error ~1e-11
/// at k=3) where the smaller-stride rule `pow2 <= m/(4k)` degrades at
/// k=5, m=64 (12/16 cases within 1e-3 vs 15/16).
fn prony_cheap_stride(m: usize, k: usize) -> usize {
    let target = (m / (4 * k.max(1))).max(1);
    let mut stride = 1usize;
    while stride < target && stride < 8 {
        stride *= 2;
    }
    stride
}

/// Robust baseline for the kind-routing shape check: the median of the
/// pooled first and last [`SPECTRAL_EXP_LIKE_ENDS`] samples. `None` on
/// empty or non-finite input. Deterministic (fixed-size sort).
fn ends_median(y: &[f64]) -> Option<f64> {
    use crate::constants::SPECTRAL_EXP_LIKE_ENDS;
    if y.is_empty() || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    let e = SPECTRAL_EXP_LIKE_ENDS.min(y.len());
    let mut ends: Vec<f64> = Vec::with_capacity(2 * e);
    ends.extend_from_slice(&y[..e]);
    ends.extend_from_slice(&y[y.len() - e..]);
    ends.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = ends.len();
    if n % 2 == 1 {
        Some(ends[n / 2])
    } else {
        Some(0.5 * (ends[n / 2 - 1] + ends[n / 2]))
    }
}

/// Sign changes of `y - ends_median(y)` (exact zeros skipped, as in
/// [`esprit_k1`]'s crossing count). `None` iff [`ends_median`] is `None`.
pub fn sign_changes_after_ends_median(y: &[f64]) -> Option<usize> {
    let base = ends_median(y)?;
    let mut crossings = 0usize;
    let mut prev = 0.0f64;
    for &v in y {
        let s = v - base;
        if s != 0.0 {
            if prev != 0.0 && (s < 0.0) != (prev < 0.0) {
                crossings += 1;
            }
            prev = s;
        }
    }
    Some(crossings)
}

/// Direction changes (local extrema) of `y`: sign changes of the first
/// differences, zero differences skipped. `None` on non-finite input.
pub fn direction_changes(y: &[f64]) -> Option<usize> {
    if !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut changes = 0usize;
    let mut prev = 0.0f64;
    for w in y.windows(2) {
        let d = w[1] - w[0];
        if d != 0.0 {
            if prev != 0.0 && (d < 0.0) != (prev < 0.0) {
                changes += 1;
            }
            prev = d;
        }
    }
    Some(changes)
}

/// O(m) exp-like shape check for kind routing: is `y` shaped like a
/// decaying-exponential mixture (few baseline crossings, near-monotone)
/// rather than an oscillatory mixture? True iff `k >= 2`, `m >= 8`, all
/// values finite, crossings of `y - ends_median(y)` at most
/// [`SPECTRAL_EXP_LIKE_MAX_CROSSINGS`] and direction changes at most
/// [`SPECTRAL_EXP_LIKE_MAX_EXTREMA`]. The thresholds are measured, not
/// derived from `k`: on the suite generators (unit span, sinusoid
/// frequencies <= 4*pi) crossings alone do not separate the kinds (~35%
/// of sin mixtures cross an ends-median baseline only once, like exp
/// data), while direction changes do (exp: median 0, <= 1 in >= 98% of
/// cases including mixed-sign amplitudes and digit-rounded Lanczos
/// data; sin with `k >= 2`: median 3, <= 1 in ~1-3%). False negatives
/// (e.g. an exp mixture with several turns) cost only the missed
/// shortcut -- the caller keeps the ESPRIT-first order. Deterministic;
/// no RNG.
pub fn exp_like(y: &[f64], k: usize) -> bool {
    use crate::constants::{SPECTRAL_EXP_LIKE_MAX_CROSSINGS, SPECTRAL_EXP_LIKE_MAX_EXTREMA};
    if k < 2 || y.len() < 8 {
        return false;
    }
    let (Some(crossings), Some(extrema)) =
        (sign_changes_after_ends_median(y), direction_changes(y))
    else {
        return false;
    };
    crossings <= SPECTRAL_EXP_LIKE_MAX_CROSSINGS && extrema <= SPECTRAL_EXP_LIKE_MAX_EXTREMA
}

/// Validated Prony attempt for the routed path: the single cheap stride
/// ([`prony_cheap_stride`]) at any `m`, accepted only when every root
/// passes the validity filter (`valid == k`, no grid-filled slots).
/// Sinusoid data (complex root pairs) essentially never satisfies this,
/// so a misrouted sin case falls back to ESPRIT instead of taking filled
/// Prony guesses; clean exp data satisfies it at the cheap-path sizes
/// where routing matters (m <= `PRONY_CHEAP_MAX_M`). `k == 1` delegates
/// to the self-validating [`prony_k1`] (the routed path does not select
/// it -- see [`spectral_estimate`] -- but the helper stays total).
fn prony_first(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let h = uniform_step(x, y, k)?;
    if k == 1 {
        return prony_k1(x, y, h);
    }
    let (rates, valid) = prony_stride_rates(x, y, k, prony_cheap_stride(y.len(), k))?;
    if valid == k {
        Some(rates)
    } else {
        None
    }
}

/// Routed spectral estimate used by the driver: exp-like data (see
/// [`exp_like`]) tries the validated cheap Prony path ([`prony_first`])
/// first and falls back to ESPRIT, then to the full Prony scan, only if
/// that returns `None`; all other data keeps the ESPRIT-first order
/// ([`esprit_frequencies`] then [`prony_rates`]) unchanged. The routed
/// attempt never changes the result on sinusoid data: [`prony_first`]
/// rejects it (`valid < k`) and ESPRIT then runs exactly as before.
/// On clean exp data the result is the cheap-stride Prony estimate --
/// the same values `prony_rates` returns via its own cheap path at
/// `m <= PRONY_CHEAP_MAX_M` -- without paying ESPRIT's Hankel SVD first
/// (measured ~28 us at m=24, vs ~1.5 us for the whole routed estimate;
/// bench bin `kindroute`).
pub fn spectral_estimate(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    if exp_like(y, k) {
        if let Some(rates) = prony_first(x, y, k) {
            return Some(rates);
        }
    }
    esprit_frequencies(x, y, k).or_else(|| prony_rates(x, y, k))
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
///
/// Cheap small-`m` path (`m <= PRONY_CHEAP_MAX_M`): a single stride from
/// [`prony_cheap_stride`] is tried first, without the `exp_mse` scoring
/// (the scoring solve costs about as much as the recurrence solve itself
/// at these sizes: measured 1.1 us vs 0.6 us on the m=24 Lanczos system).
/// The result is accepted only when every root passes the validity
/// filter (`valid == k`, so no grid-filled slots); otherwise execution
/// falls through to the full scan above, unchanged. At m=24, k=3 the
/// estimator drops from ~8.2 us (four strides, each an SVD solve + an
/// eigendecomposition + a scoring solve) to ~1.5 us, which is what makes
/// a Prony start net >2x on the microsecond Lanczos fits (see
/// `PRONY_CHEAP_MAX_M` in `constants`).
pub fn prony_rates(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let h = uniform_step(x, y, k)?;
    if k == 1 {
        return prony_k1(x, y, h);
    }
    if x.len() <= crate::constants::PRONY_CHEAP_MAX_M {
        if let Some((rates, valid)) = prony_stride_rates(x, y, k, prony_cheap_stride(x.len(), k)) {
            if valid == k {
                return Some(rates);
            }
        }
        // Infeasible or partially valid: fall through to the full scan.
    }
    let mut best: Option<(f64, Vec<f64>, usize, usize)> = None; // (mse, rates, valid, stride)

    for &stride in &[1usize, 2, 4, 8] {
        let Some((rates, valid)) = prony_stride_rates(x, y, k, stride) else {
            continue;
        };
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

/// Structural mixture grammar for the default-on spectral start
/// (compile-time detection, see [`detect_mixture`]): the compiled
/// `f` program's output must be a sum/subtraction of offset parameters
/// and same-kind spectral terms `amp * Sin(freq * x)` /
/// `amp * Exp(-rate * x)` (amplitude optional), every parameter of the
/// program accounted for exactly once in those roles. This excludes
/// the XPS widths arm structurally: a log-width is `Exp(Const * w)`
/// with no variable in its argument, the Gaussian carrier argument
/// mixes centre and width nonlinearly, and Lorentzian/Pseudo-Voigt
/// terms are quotients -- none parse as a leaf here, so no estimator
/// (and no pre-gate evaluation) is ever spent on them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MixKind {
    Sin,
    Exp,
}

enum MixLeaf {
    Offset(usize),
    Term {
        amp: Option<usize>,
        freq: usize,
        var: u32,
        kind: MixKind,
        coeff_neg: bool,
    },
}

fn signed_param(prog: &Program, r: u32) -> Option<(usize, bool)> {
    match prog.ops.get(r as usize)? {
        Op::Param(i) => Some((*i as usize, false)),
        Op::Un(Un::Neg, a) => match prog.ops.get(*a as usize) {
            Some(Op::Param(i)) => Some((*i as usize, true)),
            _ => None,
        },
        _ => None,
    }
}

/// `(freq param, var, coefficient-is-negative)` for `±freq * Var` and
/// `±(freq * Var)` arguments (either operand order).
fn freq_arg(prog: &Program, arg: u32) -> Option<(usize, u32, bool)> {
    let (outer_neg, mul_reg) = match prog.ops.get(arg as usize)? {
        Op::Un(Un::Neg, a) => (true, *a),
        _ => (false, arg),
    };
    let Op::Bin(Bin::Mul | Bin::MulZ, a, b) = prog.ops.get(mul_reg as usize)? else {
        return None;
    };
    for (x, y) in [(a, b), (b, a)] {
        // The tape writes `-x*b` as `(-x)*b`: the static side may itself
        // carry the negation, so accept `Var` and `Neg(Var)` alike.
        let var = match prog.ops.get(*y as usize) {
            Some(Op::Var(v)) => Some((*v, false)),
            Some(Op::Un(Un::Neg, inner)) => match prog.ops.get(*inner as usize) {
                Some(Op::Var(v)) => Some((*v, true)),
                _ => None,
            },
            _ => None,
        };
        if let (Some((freq, neg)), Some((v, var_neg))) = (signed_param(prog, *x), var) {
            return Some((freq, v, neg ^ var_neg ^ outer_neg));
        }
    }
    None
}

fn unary_term(prog: &Program, r: u32) -> Option<(MixKind, u32)> {
    match prog.ops.get(r as usize)? {
        Op::Un(Un::Sin, arg) => Some((MixKind::Sin, *arg)),
        Op::Un(Un::Exp, arg) => Some((MixKind::Exp, *arg)),
        _ => None,
    }
}

fn parse_mix_leaf(prog: &Program, reg: u32) -> Option<MixLeaf> {
    match prog.ops.get(reg as usize)? {
        Op::Param(i) => Some(MixLeaf::Offset(*i as usize)),
        Op::Un(Un::Neg, inner) => parse_mix_leaf(prog, *inner),
        Op::Un(Un::Sin | Un::Exp, arg) => {
            let (kind, _) = unary_term(prog, reg)?;
            let (freq, var, coeff_neg) = freq_arg(prog, *arg)?;
            Some(MixLeaf::Term {
                amp: None,
                freq,
                var,
                kind,
                coeff_neg,
            })
        }
        Op::Bin(Bin::Mul | Bin::MulZ, a, b) => {
            for (amp_side, term_side) in [(a, b), (b, a)] {
                if let Some((amp, _)) = signed_param(prog, *amp_side) {
                    if let Some((kind, arg)) = unary_term(prog, *term_side) {
                        let (freq, var, coeff_neg) = freq_arg(prog, arg)?;
                        return Some(MixLeaf::Term {
                            amp: Some(amp),
                            freq,
                            var,
                            kind,
                            coeff_neg,
                        });
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn flatten_sum(prog: &Program, reg: u32, leaves: &mut Vec<u32>) {
    match prog.ops.get(reg as usize) {
        Some(Op::Bin(Bin::Add | Bin::Sub, a, b)) => {
            flatten_sum(prog, *a, leaves);
            flatten_sum(prog, *b, leaves);
        }
        _ => leaves.push(reg),
    }
}

/// Compile-time structural detection of a mixture program (default-on
/// spectral eligibility): returns the frequency/rate parameter indices
/// in program (sum-term) order when the output parses under the
/// grammar above, else `None`. Every parameter in the program must be
/// accounted for exactly once (as an amplitude, frequency/rate, or
/// additive offset), there are at least two spectral terms, all
/// terms share one kind and one variable, Exp
/// terms are in decay form (`-rate * x`), and frequency/rate params
/// are distinct. Models outside the grammar keep the caller's start
/// with zero per-fit cost (the result is cached on `Compiled`).
#[doc(hidden)]
pub fn detect_mixture(prog: &Program) -> Option<Vec<usize>> {
    if prog.outputs.len() != 1 || prog.outputs[0].len() != 1 {
        return None;
    }
    let mut leaves = Vec::new();
    flatten_sum(prog, prog.outputs[0][0], &mut leaves);
    let mut freqs = Vec::new();
    let mut used: Vec<usize> = Vec::new();
    let mut kind: Option<MixKind> = None;
    let mut var: Option<u32> = None;
    for reg in leaves {
        match parse_mix_leaf(prog, reg)? {
            MixLeaf::Offset(p) => {
                if used.contains(&p) {
                    return None;
                }
                used.push(p);
            }
            MixLeaf::Term {
                amp,
                freq,
                var: v,
                kind: k,
                coeff_neg,
            } => {
                if k == MixKind::Exp && !coeff_neg {
                    return None;
                }
                match kind {
                    None => kind = Some(k),
                    Some(x) if x != k => return None,
                    _ => {}
                }
                match var {
                    None => var = Some(v),
                    Some(x) if x != v => return None,
                    _ => {}
                }
                for p in amp.into_iter().chain([freq]) {
                    if used.contains(&p) {
                        return None;
                    }
                    used.push(p);
                }
                freqs.push(freq);
            }
        }
    }
    // True mixtures only (k >= 2 terms): single-term models are
    // excluded on panel-v4 evidence -- their fits are microseconds
    // long from the near starts the panel uses, so even the cheap
    // K=1 estimator + pre-gate eval costs more than the steps saved
    // (synthetic/exp panel geo 1.39x slower, sin_mixture_p2 1.08x;
    // exp_mixture_p2's 0.88x gain is forgone). The k >= 2 mixture
    // classes gain 12-35x on the same panel (exp/sin p8).
    if freqs.len() < 2 {
        return None;
    }
    // Every Param op in the program belongs to the grammar, exactly once.
    for op in &prog.ops {
        if let Op::Param(i) = op {
            if !used.contains(&(*i as usize)) {
                return None;
            }
        }
    }
    for p in &used {
        let count = prog
            .ops
            .iter()
            .filter(|op| matches!(op, Op::Param(i) if *i as usize == *p))
            .count();
        if count != 1 {
            return None;
        }
    }
    Some(freqs)
}

/// Pre-gate decision for the spectral start: skip the estimator when the
/// start already explains the targets to `SPECTRAL_PREGATE_RATIO` of their
/// variance. A non-finite start loss always runs the estimator. See
/// `constants` for the calibration (the ratio sits below every measured
/// rv at which the estimator changed a fit).
fn spectral_pregate_skip(loss_p0: f64, scale: f64) -> bool {
    loss_p0.is_finite()
        && scale.is_finite()
        && loss_p0 <= crate::constants::SPECTRAL_PREGATE_RATIO * scale
}

/// Spectral loss-guard decision: the seeded candidate replaces the
/// caller's start only when every candidate value and its initial loss
/// are finite and that loss is strictly below the caller's start loss.
/// A non-finite caller loss (the case the pre-gate always runs the
/// estimator for) counts as beaten by any finite candidate loss.
fn spectral_candidate_accepted(cand: &[f64], loss_cand: f64, loss_p0: f64) -> bool {
    cand.iter().all(|v| v.is_finite())
        && loss_cand.is_finite()
        && (!loss_p0.is_finite() || loss_cand < loss_p0)
}

/// Variance of the (weighted) targets: the scale for the spectral-start
/// pre-gate. Predicting the mean gives exactly this loss, so
/// `loss(theta0) / var` reads as "fraction of target variance the start
/// fails to explain".
fn y_variance(y_eff: &[f64]) -> f64 {
    let m = y_eff.len();
    if m == 0 {
        return 0.0;
    }
    let mean = y_eff.iter().sum::<f64>() / m as f64;
    y_eff.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / m as f64
}

fn clamp_spectral(cand: &mut [f64], idx: &[usize], opts: &Option<Opts>) {
    if let Some(o) = opts {
        for &i in idx {
            let lo = o.lower.as_ref().map_or(f64::NEG_INFINITY, |b| b[i]);
            cand[i] = cand[i].clamp(lo, o.upper.as_ref().map_or(f64::INFINITY, |b| b[i]));
        }
    }
}

/// Default-on spectral start pipeline (driver calls this only for
/// structurally detected mixtures in the `p` window on single-variable
/// data): pre-gate on the caller's loss, estimate frequencies/rates,
/// then try the estimator's ascending values in both natural orders --
/// program order (the panel generators draw truth rates ascending in
/// term order, while far starts scramble `p0` order) and `p0`-value
/// order -- keeping the candidate with the lowest initial loss, seeded
/// only when the loss guard accepts it. Estimator time stays charged
/// to the caller's shared deadline either way.
#[doc(hidden)]
pub fn apply_spectral_start(
    prob: &mut Problem,
    theta0: &mut Vec<f64>,
    opts: &Option<Opts>,
    sx: &[f64],
    sy: &[f64],
    idx: &[usize],
) {
    let mut buf = vec![0.0; prob.m];
    let sse_p0 = prob.residual(theta0, &mut buf);
    let loss_p0 = prob.loss(sse_p0);
    if spectral_pregate_skip(loss_p0, y_variance(&prob.y_eff)) {
        return;
    }
    let Some(est) = spectral_estimate(sx, sy, idx.len()) else {
        return;
    };
    let mut orders = vec![idx.to_vec()];
    let mut by_p0 = idx.to_vec();
    by_p0.sort_by(|&a, &b| {
        theta0[a]
            .partial_cmp(&theta0[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if by_p0 != orders[0] {
        orders.push(by_p0);
    }
    let mut best: Option<(f64, Vec<f64>)> = None;
    for order in &orders {
        let mut cand = theta0.clone();
        for (slot, &i) in order.iter().enumerate() {
            cand[i] = est[slot];
        }
        clamp_spectral(&mut cand, idx, opts);
        let sse_cand = prob.residual(&cand, &mut buf);
        let loss_cand = prob.loss(sse_cand);
        if best.as_ref().is_none_or(|(bl, _)| loss_cand < *bl) {
            best = Some((loss_cand, cand));
        }
    }
    if let Some((loss_cand, cand)) = best {
        if spectral_candidate_accepted(&cand, loss_cand, loss_p0) {
            *theta0 = cand;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n)
            .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
            .collect()
    }

    fn assert_close_sorted(got: &[f64], want: &[f64]) {
        assert_close_sorted_tol(got, want, 1e-6);
    }

    fn assert_close_sorted_tol(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "got {got:?}, want {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < tol, "got {got:?}, want {want:?}");
        }
    }

    #[test]
    fn esprit_recovers_sin_frequencies() {
        let x = linspace(64, 0.0, 1.0);
        let amps = [1.0, -0.7, 1.3];
        let freqs = [2.0, 5.0, 9.0];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                amps.iter()
                    .zip(freqs)
                    .map(|(&a, b)| a * (b * xi).sin())
                    .sum()
            })
            .collect();
        let est = esprit_frequencies(&x, &y, 3).expect("clean sin mixture");
        assert_close_sorted(&est, &freqs);
    }

    #[test]
    fn esprit_recovers_sin_frequencies_with_large_constant_odd_k() {
        // Odd k means an odd model p = 2k+1 with a trailing constant, the
        // case the rank-2k v1 truncation collapses on (a constant is a
        // rank-1 pole at z=1 on top of the rank-2k oscillatory part).
        // The constant-aware v2 candidates (difference + demean) must
        // still recover the frequencies, even when the constant dwarfs the
        // oscillation. Tolerance: the achievable ESPRIT-on-difference
        // accuracy at m=64 degrades ~100x per increment of k (measured
        // max frequency error, arm64 release==debug: k=2 2.6e-13,
        // k=3 9.5e-9, k=4 1.13e-6 -- the differenced candidate itself sits
        // at 1.12e-6 in both profiles, since differencing a signal with
        // constant 12 cancels ~2 digits and the rank-2k Hankel eigenangles
        // dominate the rest). 1e-4 sits ~100x above that measured floor
        // and ~4 orders below the v1-collapse error on these cases (~1.5),
        // so it still certifies recovery while leaving room for the
        // rounding variation seen across profiles/platforms (release
        // demean refinement measured 1.13e-6 against debug's 9.2e-7).
        let x = linspace(64, 0.0, 1.0);
        for &(amps, freqs, c) in &[
            (&[1.0, -0.7, 1.3][..], &[2.0, 5.0, 9.0][..], 7.5f64), // k=3, p=7
            (&[0.9, -1.2][..], &[3.5, 10.0][..], -6.0),            // k=2, p=5
            (&[1.0, -0.7, 1.3, 0.8][..], &[2.0, 5.0, 9.0, 11.5][..], 12.0), // k=4, p=9
        ] {
            let y: Vec<f64> = x
                .iter()
                .map(|&xi| {
                    c + amps
                        .iter()
                        .zip(freqs.iter())
                        .map(|(&a, b)| a * (b * xi).sin())
                        .sum::<f64>()
                })
                .collect();
            let est = esprit_frequencies(&x, &y, freqs.len()).expect("sin mixture + constant");
            assert_close_sorted_tol(&est, freqs, 1e-4);
        }
        // Clean constant-free signal still recovers (v2 early-exit path).
        let amps = [1.0, -0.7, 1.3];
        let freqs = [2.0, 5.0, 9.0];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                amps.iter()
                    .zip(freqs)
                    .map(|(&a, b)| a * (b * xi).sin())
                    .sum()
            })
            .collect();
        let est = esprit_frequencies(&x, &y, 3).expect("clean sin mixture");
        assert_close_sorted(&est, &freqs);
    }

    #[test]
    fn prony_recovers_exp_rates() {
        let x = linspace(64, 0.0, 1.0);
        let amps = [1.2, 0.9, 0.6];
        let rates = [0.8, 2.5, 5.0];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                amps.iter()
                    .zip(rates)
                    .map(|(&a, b)| a * (-b * xi).exp())
                    .sum()
            })
            .collect();
        let est = prony_rates(&x, &y, 3).expect("clean exp mixture");
        assert_close_sorted(&est, &rates);
    }

    #[test]
    fn prony_cheap_stride_rule() {
        // Smallest pow2 >= m/(4k), in [1, 8]: decimated length in (2k, 4k].
        assert_eq!(prony_cheap_stride(24, 3), 2);
        assert_eq!(prony_cheap_stride(32, 3), 2);
        assert_eq!(prony_cheap_stride(64, 3), 8);
        assert_eq!(prony_cheap_stride(64, 5), 4);
        assert_eq!(prony_cheap_stride(24, 5), 1);
        assert_eq!(prony_cheap_stride(64, 2), 8);
        assert_eq!(prony_cheap_stride(16, 2), 2);
    }

    #[test]
    fn prony_cheap_small_m_recovers_lanczos_rates() {
        // The cheap path (m=24 <= PRONY_CHEAP_MAX_M, stride 2 for k=3) must
        // recover the Lanczos1 generating rates to <1e-6 (measured ~2e-9).
        let x = linspace(24, 0.0, 1.15);
        let amps = [0.0951, 0.8607, 1.5576];
        let rates = [1.0, 3.0, 5.0];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                amps.iter()
                    .zip(rates)
                    .map(|(&a, b)| a * (-b * xi).exp())
                    .sum()
            })
            .collect();
        let est = prony_rates(&x, &y, 3).expect("clean Lanczos-like exp mixture");
        assert_close_sorted(&est, &rates);
        // The cheap stride result is exactly the stride-2 result.
        assert_eq!(est, prony_stride_rates(&x, &y, 3, 2).unwrap().0);

        // m=64, k=5 exercises the cheap path at the threshold (stride 4).
        let x = linspace(64, 0.0, 1.0);
        let amps = [1.1, 0.6, 1.4, 0.8, 1.0];
        let rates = [0.5, 1.2, 2.5, 4.0, 5.5];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                amps.iter()
                    .zip(rates)
                    .map(|(&a, b)| a * (-b * xi).exp())
                    .sum()
            })
            .collect();
        let est = prony_rates(&x, &y, 5).expect("clean k=5 exp mixture");
        for (g, w) in est.iter().zip(&rates) {
            assert!((g - w).abs() < 1e-3, "est {est:?}, want {rates:?}");
        }

        // Sinusoid data at small m exercises the valid<k fall-through.
        let x = linspace(24, 0.0, 1.15);
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| (2.0 * xi).sin() + (5.0 * xi).sin() + (9.0 * xi).sin())
            .collect();
        // On this sin mixture every stride has exactly one valid root
        // (valid=1 < k=3), so the cheap stride-2 result must NOT be taken:
        // prony_rates falls through to the full scan (whose mse winner is
        // the stride-1 filled rates, the pre-cheap-path behaviour).
        let cheap = prony_stride_rates(&x, &y, 3, prony_cheap_stride(x.len(), 3)).unwrap();
        assert_eq!(cheap.1, 1);
        let est = prony_rates(&x, &y, 3).expect("full-scan fallback result");
        assert_eq!(est, prony_stride_rates(&x, &y, 3, 1).unwrap().0);
        assert_ne!(est, cheap.0);
    }

    #[test]
    fn esprit_k1_recovers_single_frequency_and_rejects_exp() {
        let x = linspace(64, 0.0, 1.0);
        for &b in &[1.0f64, 2.5, 6.0, 12.0] {
            let y: Vec<f64> = x.iter().map(|&xi| 1.3 * (b * xi).sin() + 0.4).collect();
            let est = esprit_frequencies(&x, &y, 1).expect("clean single sin");
            assert!((est[0] - b).abs() < 1e-2, "b={b} est={}", est[0]);
        }
        let y: Vec<f64> = x.iter().map(|&xi| 1.2 * (-2.0 * xi).exp() + 0.3).collect();
        assert!(
            esprit_frequencies(&x, &y, 1).is_none(),
            "exp data must be rejected"
        );
    }

    #[test]
    fn prony_k1_recovers_single_rate_and_rejects_sin() {
        let x = linspace(64, 0.0, 1.0);
        for &b in &[0.5f64, 2.0, 5.0] {
            let y: Vec<f64> = x.iter().map(|&xi| 0.9 * (-b * xi).exp() + 0.2).collect();
            let est = prony_rates(&x, &y, 1).expect("clean single exp");
            assert!((est[0] - b).abs() < 1e-6, "b={b} est={}", est[0]);
        }
        let y: Vec<f64> = x.iter().map(|&xi| (6.0 * xi).sin()).collect();
        assert!(
            prony_rates(&x, &y, 1).is_none(),
            "sin data must be rejected"
        );
    }

    #[test]
    fn kind_routing_shape_counts() {
        // Monotone decay: one baseline crossing, no direction change.
        let mono: Vec<f64> = (0..24).map(|i| (-3.0 * i as f64 / 23.0).exp()).collect();
        assert_eq!(sign_changes_after_ends_median(&mono), Some(1));
        assert_eq!(direction_changes(&mono), Some(0));
        assert!(exp_like(&mono, 3));
        // Alternating signal: many of both.
        let alt: Vec<f64> = (0..24)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        assert_eq!(direction_changes(&alt), Some(22));
        assert!(!exp_like(&alt, 3));
        // The k == 1 gate: routing never selects Prony-first there.
        assert!(!exp_like(&mono, 1));
        // Non-finite / too-short data is never exp-like.
        let mut bad = mono.clone();
        bad[3] = f64::NAN;
        assert!(!exp_like(&bad, 3));
        assert_eq!(sign_changes_after_ends_median(&bad), None);
        assert_eq!(direction_changes(&bad), None);
        assert!(!exp_like(&mono[..7], 3));
    }

    #[test]
    fn spectral_estimate_routes_exp_to_prony_and_sin_to_esprit() {
        // Lanczos-shaped exp mixture (m=24 <= PRONY_CHEAP_MAX_M): the
        // routed estimate is the cheap-stride Prony result, identical to
        // what prony_rates returns via its own cheap path.
        let x = linspace(24, 0.0, 1.15);
        let amps = [0.0951, 0.8607, 1.5576];
        let rates = [1.0, 3.0, 5.0];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                amps.iter()
                    .zip(rates)
                    .map(|(&a, b)| a * (-b * xi).exp())
                    .sum()
            })
            .collect();
        assert!(exp_like(&y, 3), "clean exp mixture must route to Prony");
        let est = spectral_estimate(&x, &y, 3).expect("routed exp estimate");
        assert_close_sorted(&est, &rates);
        assert_eq!(est, prony_rates(&x, &y, 3).expect("prony estimate"));
        assert_eq!(est, prony_first(&x, &y, 3).expect("validated prony"));

        // Sin mixture (p=8 shape, k=4): not exp-like, and even on the
        // routed path the validated Prony attempt rejects the complex
        // roots, so the estimate is bit-identical to plain ESPRIT.
        let x = linspace(64, 0.0, 1.0);
        let amps = [1.0, -0.7, 1.3, 0.9];
        let freqs = [2.0, 5.0, 9.0, 11.5];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                amps.iter()
                    .zip(freqs)
                    .map(|(&a, b)| a * (b * xi).sin())
                    .sum()
            })
            .collect();
        assert!(!exp_like(&y, 4), "sin mixture must not route to Prony");
        assert_eq!(prony_first(&x, &y, 4), None);
        let est = spectral_estimate(&x, &y, 4).expect("routed sin estimate");
        assert_eq!(est, esprit_frequencies(&x, &y, 4).expect("esprit estimate"));
        assert_close_sorted(&est, &freqs);
    }

    #[test]
    fn non_uniform_or_too_small_returns_none() {
        // Quadratic grid: spacing grows 60x across the range.
        let x: Vec<f64> = (0..64).map(|i| (i as f64 / 63.0).powi(2)).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| (2.0 * xi).sin() + (-1.5 * xi).exp())
            .collect();
        assert!(esprit_frequencies(&x, &y, 3).is_none());
        assert!(prony_rates(&x, &y, 3).is_none());

        // Uniform but far too few samples for k = 3.
        let x = linspace(4, 0.0, 1.0);
        let y: Vec<f64> = x.iter().map(|&xi| (2.0 * xi).sin()).collect();
        assert!(esprit_frequencies(&x, &y, 3).is_none());
        assert!(prony_rates(&x, &y, 3).is_none());

        // Degenerate inputs.
        assert!(esprit_frequencies(&x, &y[..3], 3).is_none());
        assert!(prony_rates(&x, &y, 0).is_none());
    }

    #[test]
    fn detect_mixture_accepts_sin_and_exp_sums() {
        let both = |expr: &str, params: Option<Vec<&str>>| {
            let powned: Option<Vec<String>> =
                params.map(|v| v.iter().map(|s| s.to_string()).collect());
            let c = crate::driver::compile(expr, &["x".into()], powned.as_deref()).unwrap();
            c.spectral.clone()
        };
        // Workload parameter order (amplitudes first): rates are 4..8.
        assert_eq!(
            both(
                "a0*exp(-b0*x) + a1*exp(-b1*x) + a2*exp(-b2*x) + a3*exp(-b3*x)",
                Some(vec!["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"])
            ),
            Some(vec![4, 5, 6, 7])
        );
        assert_eq!(
            both(
                "a0*sin(b0*x) + a1*sin(b1*x)",
                Some(vec!["a0", "a1", "b0", "b1"])
            ),
            Some(vec![2, 3])
        );
        // Two-term appearance-order and offset-bearing mixtures.
        assert_eq!(
            both("a0*exp(-b0*x) + a1*exp(-b1*x) + c", None),
            Some(vec![1, 3])
        );
        // NIST Lanczos / MGH17 shapes (operand order and offset vary).
        assert_eq!(
            both("b1*exp(-b2*x) + b3*exp(-b4*x) + b5*exp(-b6*x)", None),
            Some(vec![1, 3, 5])
        );
        assert_eq!(
            both("b1 + b2*exp(-x*b4) + b3*exp(-x*b5)", None),
            Some(vec![2, 4])
        );
    }

    #[test]
    fn detect_mixture_rejects_widths_and_non_mixtures() {
        let rejected = |expr: &str, vars: &[&str], params: Option<Vec<&str>>| {
            let powned: Option<Vec<String>> =
                params.map(|v| v.iter().map(|s| s.to_string()).collect());
            let c = crate::driver::compile(
                expr,
                &vars.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                powned.as_deref(),
            )
            .unwrap();
            assert!(c.spectral.is_none(), "must reject: {expr}");
        };
        // XPS widths arm: log-width Exp(Const*w) and nonlinear carriers.
        rejected(
            "b + h0*exp(-(-c0 + x)**2*exp(-2*w0)*log(2)) + slope*x",
            &["x"],
            Some(vec!["b", "slope", "h0", "c0", "w0"]),
        );
        rejected(
            "b + h0/((-c0 + x)**2*exp(-2*w0) + 1) + slope*x",
            &["x"],
            Some(vec!["b", "slope", "h0", "c0", "w0"]),
        );
        // Ecoli logistic/Gompertz: nested exp(s), exp(-c*x) carriers.
        rejected("a/(1 + exp(-(-c + x)*exp(s))) + b", &["x"], None);
        rejected("a*exp(-b*exp(-c*x)) + d", &["x"], None);
        // Phase-shifted / chirped / amplitude-modulated / damped trig.
        rejected("a*sin(b*x + c) + d", &["x"], None);
        rejected("a*sin(b*x + c*x**2 + d)", &["x"], None);
        rejected("a*(1 + b*cos(c*x))*sin(d*x)", &["x"], None);
        rejected("a*exp(-b*x)*sin(c*x) + d", &["x"], None);
        // Gaussian/sigmoid synthetics and growth (non-decay) exp.
        rejected("a*exp(-b*(x - c)**2) + d", &["x"], None);
        rejected("a/(1 + exp(-b*(x - c))) + d", &["x"], None);
        rejected("a*exp(b*x)", &["x"], None);
        // Mixed kinds and multivariate interaction.
        rejected("a*exp(-b*x) + c*sin(d*x)", &["x"], None);
        rejected("a*exp(-b*x*y) + c*sin(d*y*z)", &["x", "y", "z"], None);
        // Repeated frequency parameter.
        rejected("a*sin(b*x) + c*sin(b*x)", &["x"], None);
        // Single-term models (k < 2): estimator overhead dominates
        // their microsecond fits on the panel (see detect_mixture).
        rejected("a0*exp(-b0*x)", &["x"], None);
        rejected("a*exp(-b*x) + c", &["x"], None);
        rejected("a*sin(b*x)", &["x"], None);
        // Soil-retention equations (nested exp(s) carriers) and raw
        // multi-peak XPS templates (widths inside Div/Pow carriers).
        rejected(
            "r + a*(1 + exp(log(10)*(1 + exp(s))*(x - c)))**(-exp(s)/(1 + exp(s)))",
            &["x"],
            None,
        );
        rejected("r + a/(1 + exp(log(10)*exp(s)*(x - c)))", &["x"], None);
        rejected("b + slope*x + h0*exp(-log(2)*((x-c0)/exp(w0))**2) + h1*exp(-log(2)*((x-c1)/exp(w1))**2)", &["x"], None);
        rejected("b + slope*x + h0/(1+((x-c0)/exp(w0))**2)", &["x"], None);
    }

    #[test]
    fn spectral_pregate_skips_only_already_good_starts() {
        let at = crate::constants::SPECTRAL_PREGATE_RATIO;
        assert!(spectral_pregate_skip(0.0, 1.0));
        assert!(spectral_pregate_skip(at, 1.0));
        assert!(!spectral_pregate_skip(at * 10.0, 1.0));
        assert!(!spectral_pregate_skip(0.5, 1.0));
        assert!(!spectral_pregate_skip(f64::NAN, 1.0));
        assert!(!spectral_pregate_skip(f64::INFINITY, 1.0));
        assert!(spectral_pregate_skip(0.0, 0.0));
        assert!(!spectral_pregate_skip(1e-30, 0.0));
    }

    #[test]
    fn spectral_candidate_guard_requires_strict_improvement() {
        assert!(spectral_candidate_accepted(&[1.0, 2.0], 0.5, 1.0));
        assert!(!spectral_candidate_accepted(&[1.0, 2.0], 1.0, 1.0));
        assert!(!spectral_candidate_accepted(&[1.0, 2.0], 2.0, 1.0));
        assert!(!spectral_candidate_accepted(&[1.0, f64::NAN], 0.5, 1.0));
        assert!(!spectral_candidate_accepted(&[1.0, 2.0], f64::NAN, 1.0));
        assert!(!spectral_candidate_accepted(
            &[1.0, 2.0],
            f64::INFINITY,
            1.0
        ));
        assert!(spectral_candidate_accepted(&[1.0, 2.0], 0.5, f64::NAN));
        assert!(spectral_candidate_accepted(&[1.0, 2.0], 0.5, f64::INFINITY));
    }

    #[test]
    fn y_variance_matches_population_variance() {
        assert!((y_variance(&[1.0, 2.0, 3.0]) - 2.0 / 3.0).abs() < 1e-15);
        assert_eq!(y_variance(&[5.0, 5.0]), 0.0);
        assert_eq!(y_variance(&[]), 0.0);
    }
}
