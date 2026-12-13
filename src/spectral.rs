//! Data-driven starting values for mixture frequencies and decay rates
//! (exploration prototype behind the `spectral-init` feature).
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
//! * `k` (the number of mixture terms) is known to the caller.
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
pub fn prony_rates(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
    }

    fn assert_close_sorted(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len(), "got {got:?}, want {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "got {got:?}, want {want:?}");
        }
    }

    #[test]
    fn esprit_recovers_sin_frequencies() {
        let x = linspace(64, 0.0, 1.0);
        let amps = [1.0, -0.7, 1.3];
        let freqs = [2.0, 5.0, 9.0];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| amps.iter().zip(freqs).map(|(&a, b)| a * (b * xi).sin()).sum())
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
        // still recover the frequencies to < 1e-6, even when the constant
        // dwarfs the oscillation.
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
            assert_close_sorted(&est, freqs);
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
            .map(|&xi| amps.iter().zip(rates).map(|(&a, b)| a * (-b * xi).exp()).sum())
            .collect();
        let est = prony_rates(&x, &y, 3).expect("clean exp mixture");
        assert_close_sorted(&est, &rates);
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
    fn non_uniform_or_too_small_returns_none() {
        // Quadratic grid: spacing grows 60x across the range.
        let x: Vec<f64> = (0..64).map(|i| (i as f64 / 63.0).powi(2)).collect();
        let y: Vec<f64> = x.iter().map(|&xi| (2.0 * xi).sin() + (-1.5 * xi).exp()).collect();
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
}
