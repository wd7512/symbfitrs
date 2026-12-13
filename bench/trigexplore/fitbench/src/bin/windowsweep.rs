//! Window sweep for the production spectral-init gate
//! (`SPECTRAL_MIN_P=2..=SPECTRAL_MAX_P=16`, `src/constants.rs`): the panel
//! validated only p=2 and p=8, so this bin measures the whole window —
//! p = 2,4,5,6,7,8,10,12,14,16 — for sin and exp mixtures, near and far
//! starts, to find any p where the spectral start is a net loss (estimator
//! too expensive relative to the fit, bad estimate, or gate lost) and to
//! recommend final window bounds.
//!
//! HOW THE SPECTRAL ARM IS REALISED (driver emulation, public API only):
//! The required run command carries no `--features spectralinit`, so this
//! bin cannot use `FitOptions.spectral_init` nor `symbfitrs::spectral`.
//! Instead the estimator code is COPIED VERBATIM from `src/spectral.rs`
//! (`esprit_frequencies` incl. the K=1 fast path, `prony_rates` incl. the
//! K=1 fast path, and helpers; logic unchanged) and the driver block in
//! `src/driver.rs` is emulated: gate `p in [2,16]`, try ESPRIT then fall
//! back to Prony on the raw `(x, y)` (weights would be ignored; none here),
//! and if an estimate of length k is returned override ONLY the declared
//! b_i entries of p0 (ascending estimate zipped onto ascending indices
//! [1,3,5,...]), keeping every other p0 entry (amplitudes, and the constant
//! for odd p). Estimator time is charged exactly like the driver: it is
//! measured (median of 20 timed runs per seed; the first run's estimate is
//! used), ADDED to the spectral arm's reported wall, and DEDUCTED from the
//! solver budget passed to `fit` (the driver deadline starts before the
//! estimator runs; solver budget clamped at 0.05 ms if the estimate alone
//! would overrun the cap). Bounds clamping is skipped (no bounds used).
//!
//! GENERATORS: copied from `../main.rs` (fitbench): x in [0,1],
//! m = max(64, 4p), sin a = +/-U[0.5,1.5] with b stratified in [1, 4*pi],
//! exp a = U[0.5,1.5] with b log-stratified in [0.3, 6]; near p0 perturbs
//! truth by 0.05*width*N(0,1), far p0 redraws each range. Sin odd p adds a
//! constant `+c` exactly as in main.rs. Exp odd p is NOT supported by
//! main.rs (its theta has 2*(p/2) = p-1 entries), so for p=5,7 the
//! constant is added by the same pattern as sin (`+c`, c ~ U[-0.5,0.5],
//! near width 1.0) — an extension, flagged here; even-p cases are
//! bit-identical to main.rs generators.
//!
//! PROTOCOL: seeds 101..=110 (10/class, fixed); budgets 5 and 25 ms
//! (solver cap after estimator deduction for the spectral arm); 5 timed
//! reps per (case, budget, arm), median wall per seed, then median over
//! seeds. Gate success per seed: loss <= 1e-16 AND best-permutation
//! (bottleneck assignment over (a,b) components, constant error as an
//! extra floor for odd p) parameter error <= 1e-4.
//!
//! 2x CRITERION (defined per p, per budget): the class for p is the pooled
//! sin+exp x near+far x 10 seeds = 40 seed-cases. Printed per p: gate
//! counts per arm, rescues (spec-only successes), losses (base-only
//! successes), paired median speedup over common successes
//! (base wall / (spec fit wall + estimator)), ratio-of-medians over all
//! seeds, fit-free ceiling (paired median base wall / estimator time), and
//! median estimator cost + share of spectral total wall. Bin verdict tag:
//! `regress` if spec gates < base gates OR ratio-of-medians < 0.9 with no
//! rescue; else `2x` if paired median >= 2.0 over >= 8 common successes;
//! else `unit`. A negative result for some p is a successful outcome:
//! the point is the recommended window bounds.

#![allow(dead_code)]

use std::f64::consts::PI;
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::{compile, Data, FitOptions};

// ---------------------------------------------------------------- generators
// Copied from ../main.rs (fitbench) so problems/starts are identical.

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
    k: usize,            // number of mixture terms = number of declared b_i
    odd: bool,           // trailing constant parameter present
    freq_idx: Vec<usize>,
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// Copied from main.rs `sin_mixture` (incl. odd-p constant).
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

/// Copied from main.rs `exp_mixture`; odd p extends it with a trailing
/// constant `+c` by the sin pattern (main.rs exp has no odd support).
fn exp_mixture(p: usize, near: bool, seed: u64) -> Case {
    let k = p / 2;
    let odd = p % 2 == 1;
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
                s += theta_true[2 * i] * (-theta_true[2 * i + 1] * xi).exp();
            }
            s
        })
        .collect();
    let p0: Vec<f64> = if near {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                let width = if odd && j == p - 1 {
                    1.0
                } else if j % 2 == 0 {
                    1.0
                } else {
                    5.7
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
                    rng.range(0.5, 1.5)
                } else {
                    rng.range(0.3, 6.0)
                }
            })
            .collect()
    };
    let freq_idx: Vec<usize> = (0..k).map(|i| 2 * i + 1).collect();
    Case { expr, x, y, p0, theta_true, k, odd, freq_idx }
}

// ---------------------------------------------------------------- estimators
// Copied VERBATIM from src/spectral.rs (production spectral-init feature):
// esprit_frequencies (with esprit_k1 fast path), prony_rates (with
// prony_k1 fast path), and their helpers. Logic unchanged.

const W_LO: f64 = 0.5;
const W_HI: f64 = 4.0 * PI;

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

fn esprit_frequencies(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let h = uniform_step(x, y, k)?;
    if k == 1 {
        return esprit_k1(x, y, h);
    }
    let m = y.len();
    let ord = 2 * k;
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

fn prony_rates(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let h = uniform_step(x, y, k)?;
    if k == 1 {
        return prony_k1(x, y, h);
    }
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

// ------------------------------------------------------- driver emulation

const SPECTRAL_MIN_P: usize = 2;
const SPECTRAL_MAX_P: usize = 16;

/// Driver emulation (src/driver.rs spectral block): gate p in [2,16],
/// ESPRIT then Prony fallback on raw (x, y), override only the declared
/// b_i indices. Returns (p0_spec, estimate_returned, median_est_ms) with
/// the estimator timed over 20 runs (first run's estimate used).
fn spectral_override(case: &Case) -> (Vec<f64>, bool, f64) {
    let p_model = case.theta_true.len();
    let estimate = |x: &[f64], y: &[f64]| -> Option<Vec<f64>> {
        if !(SPECTRAL_MIN_P..=SPECTRAL_MAX_P).contains(&p_model) {
            return None;
        }
        esprit_frequencies(x, y, case.k).or_else(|| prony_rates(x, y, case.k))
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
    wall_ms: f64,  // median fit wall, excludes estimator
    total_ms: f64, // wall + est_ms (est_ms = 0 for base arm)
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
            break; // step counts deterministic; one rep suffices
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
        "{:<40} medwall {:9.3} tot {:9.3} ms  medsteps {:>7.0}  mednfev {:>7.0}  medloss {:10.2e}  medperr {:8.1e}  gate {}/{}  estmed {:.3} ms share {:.1}%",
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

const PS: [usize; 10] = [2, 4, 5, 6, 7, 8, 10, 12, 14, 16];
const BUDGETS: [f64; 2] = [5.0, 25.0];
const REPS: usize = 5;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Sin,
    Exp,
}

impl Kind {
    fn name(&self) -> &'static str {
        match self {
            Kind::Sin => "sin",
            Kind::Exp => "exp",
        }
    }
    fn gen(&self, p: usize, near: bool, seed: u64) -> Case {
        match self {
            Kind::Sin => sin_mixture(p, near, seed),
            Kind::Exp => exp_mixture(p, near, seed),
        }
    }
}

/// Per-seed bundle: [base@5, spec@5, base@25, spec@25] slots via budget idx.
struct SeedOut {
    est_ms: f64,
    est_ok: bool,
    freq_err: f64, // NaN when no estimate
    base: [Option<FitRec>; 2],
    spec: [Option<FitRec>; 2],
}

fn main() {
    let seeds: Vec<u64> = (101..=110).collect();
    println!("== windowsweep: spectral-init window [2,16] per-p sweep ==");
    println!(
        "p in {PS:?}; sin+exp; near/far; budgets {BUDGETS:?} ms; 10 seeds (101..=110); {REPS} reps/seed- median-of-medians; \
         gate: loss<=1e-16 AND best-perm param err<=1e-4; spec wall = fit + estimator (est deducted from solver budget)\n"
    );

    // pooled[p][budget] -> Vec<(base, spec, est_ms, est_ok, freq_err)>
    let mut pooled: Vec<Vec<Vec<(FitRec, FitRec, f64, bool, f64)>>> =
        PS.iter().map(|_| vec![Vec::new(), Vec::new()]).collect();

    for kind in [Kind::Sin, Kind::Exp] {
        for &p in &PS {
            let proto = kind.gen(p, true, seeds[0]);
            let model = compile(&proto.expr, &["x".to_string()], None).unwrap();
            assert_eq!(proto.theta_true.len(), p, "generator p mismatch");
            assert_eq!(proto.freq_idx.len(), proto.k);

            let mut est_ms_all: Vec<f64> = Vec::new();
            let mut est_ok_n = 0usize;
            let mut freq_errs: Vec<f64> = Vec::new();

            // per (near, budget): rows accumulated over seeds
            let mut rows: Vec<(bool, usize, Vec<FitRec>, Vec<FitRec>, Vec<f64>)> = Vec::new();
            for near in [true, false] {
                for (bi, &budget) in BUDGETS.iter().enumerate() {
                    rows.push((near, bi, Vec::new(), Vec::new(), Vec::new()));
                    let _ = budget;
                }
            }

            for &seed in &seeds {
                let case = kind.gen(p, true, seed); // y/theta identical near/far
                let (p0_spec_seed, est_ok, est_ms) = spectral_override(&case);
                est_ms_all.push(est_ms);
                if est_ok {
                    est_ok_n += 1;
                    let est_b: Vec<f64> = case.freq_idx.iter().map(|&i| p0_spec_seed[i]).collect();
                    let mut tru_b: Vec<f64> = case.freq_idx.iter().map(|&i| case.theta_true[i]).collect();
                    tru_b.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let mut e_sorted = est_b.clone();
                    e_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    if e_sorted.len() == tru_b.len() {
                        freq_errs.push(
                            e_sorted
                                .iter()
                                .zip(&tru_b)
                                .map(|(g, w)| (g - w).abs())
                                .fold(0.0f64, f64::max),
                        );
                    }
                }
                for near in [true, false] {
                    let c = kind.gen(p, near, seed);
                    assert_eq!(c.y, case.y);
                    let mut p0_spec = c.p0.clone();
                    if est_ok {
                        for &idx in &c.freq_idx {
                            p0_spec[idx] = p0_spec_seed[idx];
                        }
                    }
                    for (bi, &budget) in BUDGETS.iter().enumerate() {
                        let b = run_fit(&model, &c, &c.p0, budget, REPS, 0.0);
                        let s = run_fit(&model, &c, &p0_spec, budget - est_ms, REPS, est_ms);
                        let slot = rows
                            .iter_mut()
                            .find(|(n, bidx, _, _, _)| *n == near && *bidx == bi)
                            .unwrap();
                        slot.2.push(b.clone());
                        slot.3.push(s.clone());
                        slot.4.push(est_ms);
                        let ferr = if est_ok {
                            let mut e_sorted: Vec<f64> =
                                c.freq_idx.iter().map(|&i| p0_spec_seed[i]).collect();
                            e_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            let mut tru_b: Vec<f64> =
                                c.freq_idx.iter().map(|&i| c.theta_true[i]).collect();
                            tru_b.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            e_sorted
                                .iter()
                                .zip(&tru_b)
                                .map(|(g, w)| (g - w).abs())
                                .fold(0.0f64, f64::max)
                        } else {
                            f64::NAN
                        };
                        pooled[p_idx(p)][bi].push((b, s, est_ms, est_ok, ferr));
                    }
                }
            }
            let est_med = median(&est_ms_all);
            for (near, bi, base_recs, spec_recs, ests) in &rows {
                let nlabel = if *near { "near" } else { "far" };
                print_row(
                    &format!("{} p={p:2} {nlabel} @{:.0}ms base", kind.name(), BUDGETS[*bi]),
                    base_recs,
                    0.0,
                    false,
                );
                print_row(
                    &format!("{} p={p:2} {nlabel} @{:.0}ms spec", kind.name(), BUDGETS[*bi]),
                    spec_recs,
                    median(ests),
                    true,
                );
            }
            let fmed = if freq_errs.is_empty() {
                f64::NAN
            } else {
                median(&freq_errs)
            };
            println!(
                "  -> {} p={p:2}: estimator med {:.3} ms (Some {}/10, freq/rate err med {:.2e})",
                kind.name(),
                est_med,
                est_ok_n,
                fmed
            );
        }
    }

    // ------------------------------------------------------------ per-p summary
    println!("\n== per-p pooled summary (sin+exp x near+far x 10 seeds = 40 cases/budget) ==");
    println!("bin tag: REGRESS if spec gates < base gates or rom <0.9 with no rescue; else 2x if paired median over >=8 common successes >=2.0; else unit");
    for (pi, &p) in PS.iter().enumerate() {
        for (bi, &budget) in BUDGETS.iter().enumerate() {
            let cases = &pooled[pi][bi];
            let n = cases.len();
            let g_base = cases.iter().filter(|(b, _, _, _, _)| b.success).count();
            let g_spec = cases.iter().filter(|(_, s, _, _, _)| s.success).count();
            let rescues = cases.iter().filter(|(b, s, _, _, _)| !b.success && s.success).count();
            let losses = cases.iter().filter(|(b, s, _, _, _)| b.success && !s.success).count();
            let ratios: Vec<f64> = cases
                .iter()
                .filter(|(b, s, _, _, _)| b.success && s.success)
                .map(|(b, s, _, _, _)| b.total_ms / s.total_ms.max(1e-9))
                .collect();
            let common = ratios.len();
            let paired = if ratios.is_empty() { f64::NAN } else { median(&ratios) };
            let med_base = median(&cases.iter().map(|(b, _, _, _, _)| b.total_ms).collect::<Vec<_>>());
            let med_spec = median(&cases.iter().map(|(_, s, _, _, _)| s.total_ms).collect::<Vec<_>>());
            let rom = med_base / med_spec.max(1e-9);
            let ceil_ratios: Vec<f64> = cases
                .iter()
                .filter(|(_, _, e, ok, _)| *ok && *e > 0.0)
                .map(|(b, _, e, _, _)| b.wall_ms / e)
                .collect();
            let ceiling = if ceil_ratios.is_empty() {
                f64::NAN
            } else {
                median(&ceil_ratios)
            };
            let share_med = median(
                &cases
                    .iter()
                    .map(|(_, s, e, _, _)| 100.0 * e / s.total_ms.max(1e-9))
                    .collect::<Vec<_>>(),
            );
            let est_med = median(&cases.iter().map(|(_, _, e, _, _)| *e).collect::<Vec<_>>());
            let ferrs: Vec<f64> = cases
                .iter()
                .filter(|(_, _, _, ok, _)| *ok)
                .map(|(_, _, _, _, f)| *f)
                .collect();
            let est_some_cases = cases.iter().filter(|(_, _, _, ok, _)| *ok).count();
            let regress = g_spec < g_base || (rom < 0.9 && rescues == 0);
            let twox = !regress && common >= 8 && paired >= 2.0;
            let tag = if regress {
                "REGRESS"
            } else if twox {
                "2x"
            } else {
                "unit"
            };
            println!(
                "p={p:2} @{budget:4.0}ms [{tag:7}] gates base {g_base}/{n} spec {g_spec}/{n} rescues {rescues} losses {losses} | \
                 common {common} paired-med {paired:.2}x rom {rom:.2}x ceiling {ceiling:.2}x | est med {est_med:.3} ms share-med {share_med:.1}% \
                 estSome {est_some_cases}/{n}cases freqerr-med {:.2e}",
                if ferrs.is_empty() { f64::NAN } else { median(&ferrs) }
            );
        }
    }
}

fn p_idx(p: usize) -> usize {
    PS.iter().position(|&q| q == p).unwrap()
}
