//! Spectral / data-driven start exploration for sin- and exp-mixtures.
//!
//! Question (Round 3 follow-up): far-started sin-mixture fits crawl in a valley
//! (12,871 steps, ~57 ms at p=10), and mixtures are a large share of the
//! frontier set. Evaluation speed is not the lever there — step count is.
//! Can a start estimated from the data alone (no truth, no baseline p0)
//! land close enough that the fit converges in a handful of steps?
//!
//! Estimators (all deterministic; fixed grids; no RNG):
//! - sin, method MP: greedy matching pursuit. For each term, scan a 400-point
//!   frequency grid on [0.5, 4*pi]; for each candidate solve the 1-D linear
//!   amplitude LS on the current residual (reduction (s.r)^2/(s.s)), golden-
//!   section refine the winner, add it, jointly re-solve all amplitudes.
//!   After K terms, 3 coordinate-refinement rounds (each frequency re-fit
//!   against the residual with its own contribution added back).
//! - sin, method PER: periodogram |sum y e^{-i w x}|^2 on the same grid,
//!   top-K peaks with non-max suppression, analytic Newton polish of P(w),
//!   then joint linear amplitude solve. No residual iteration (the naive
//!   textbook spectral estimate; kept as the comparator for MP).
//! - sin, method ESPRIT: Hankel-matrix subspace (rank 2K) shift-invariance,
//!   eigenvalues e^{+-i b_i h}. Added after MP/PER proved Rayleigh-limited on
//!   x in [0,1] (see pre-fit table); the Prony companion form of the same
//!   recurrence is catastrophically conditioned at K=5 (tested offline).
//! - exp, method PRONY: y on a uniform grid satisfies an order-K linear
//!   recurrence. Solve for recurrence coefficients by LS on a Hankel
//!   (shifted-window) system, eigenvalues of the companion matrix are the
//!   per-step roots r_i, rates b_i = -ln(r_i)/h. Stride in {1,2,4,8} chosen
//!   by full-data residual after the amplitude solve (stride 1 is badly
//!   conditioned for K=5). Amplitudes by linear LS on the original data.
//!   Roots that are not (near-)real in (0,1) are dropped and the missing
//!   rates filled from a fixed log grid in [0.3, 6].
//!
//! K (number of mixture terms) is assumed known — in a driver it would be
//! parsed from the expression. Wrong/noisy-K behaviour is measured in the
//! robustness section at the end (estimator-only, no fits).
//!
//! A/B: baseline generator p0 (near/far) vs spectral p0, K=3,5 (p=6,10),
//! 10 seeds per class. Gate-style success: loss <= 1e-16 AND best-permutation
//! parameter error <= 1e-4 (bottleneck assignment over components).
//! Wall = median of up to 3 reps per seed, then median over seeds. Spectral
//! totals include measured estimator time (median of 20 repeats / 20).
//! Budget section re-runs everything with the solver budget capped at 5 ms
//! (the solver budget starts at fit(); estimator time is reported on top).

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

/// sin mixture like bench/suites/synthetic.py: x in [0,1], m = max(64, 4p),
/// a = +/-U[0.5,1.5], b stratified in [1, 4pi]. Order: a0,b0,a1,b1,...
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

/// Least squares via SVD (nalgebra), singular values below eps_rel*smax
/// truncated. Returns zeros if the solve fails.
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

/// frequency/rate-only view of components, for bottleneck err on b alone.
fn freq_only(comps: &[(f64, f64)]) -> Vec<(f64, f64)> {
    comps.iter().map(|&(_, b)| (0.0, b)).collect()
}

/// theta (a0,b0,a1,b1,..., [c]) -> components + constant.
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

/// Best-permutation component error: bottleneck assignment (minimise the max
/// per-component max(|da|,|db|)). For unequal sizes, match the smaller side
/// injectively into the larger (wrong-K diagnostics). `extra` floors the
/// result (e.g. constant-term error when present).
fn best_match_err(est: &[(f64, f64)], tru: &[(f64, f64)], extra: f64) -> f64 {
    let (small, large) = if est.len() <= tru.len() { (est, tru) } else { (tru, est) };
    if small.is_empty() {
        return extra;
    }
    fn rec(
        i: usize,
        small: &[(f64, f64)],
        large: &[(f64, f64)],
        used: &mut [bool],
        cur: f64,
        best: &mut f64,
    ) {
        if cur >= *best {
            return;
        }
        if i == small.len() {
            *best = cur;
            return;
        }
        for j in 0..large.len() {
            if !used[j] {
                used[j] = true;
                let e = (small[i].0 - large[j].0).abs().max((small[i].1 - large[j].1).abs());
                rec(i + 1, small, large, used, cur.max(e), best);
                used[j] = false;
            }
        }
    }
    let mut best = f64::INFINITY;
    rec(0, small, large, &mut vec![false; large.len()], 0.0, &mut best);
    best.max(extra)
}

/// Golden-section maximisation on [lo, hi].
fn golden_max<F: Fn(f64) -> f64>(f: &F, lo: f64, hi: f64, iters: usize) -> f64 {
    let gr = (5.0f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (lo, hi);
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..iters {
        if fc < fd {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = f(d);
        } else {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = f(c);
        }
    }
    0.5 * (a + b)
}

/// Joint linear amplitude (+constant) solve for a sin basis at freqs w.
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

// ---------------------------------------------------------------- estimators

struct Est {
    comps: Vec<(f64, f64)>, // (amplitude, freq/rate), sorted by freq/rate
    c: f64,                  // constant (sin odd case; 0 otherwise)
    valid_roots: usize,      // exp/Prony only meaningful
    stride: usize,           // exp/Prony only (0 for sin)
}

const GRID_N: usize = 400;
const W_LO: f64 = 0.5;
const W_HI: f64 = 4.0 * std::f64::consts::PI;

/// (b) Periodogram: |sum y e^{-i w x}|^2 on a fixed grid, top-K peaks with
/// non-max suppression (min separation 4 grid cells), Newton polish on P(w)
/// (analytic P'/P''), then joint linear amplitude solve.
fn estimate_sin_periodogram(x: &[f64], y: &[f64], k: usize, include_const: bool) -> Est {
    let step = (W_HI - W_LO) / (GRID_N - 1) as f64;
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let yd: Vec<f64> = y.iter().map(|v| v - mean).collect();
    let perio = |w: f64| -> f64 {
        let (mut cc, mut ss) = (0.0, 0.0);
        for i in 0..x.len() {
            cc += yd[i] * (w * x[i]).cos();
            ss += yd[i] * (w * x[i]).sin();
        }
        cc * cc + ss * ss
    };
    let grid: Vec<f64> = (0..GRID_N).map(|i| W_LO + step * i as f64).collect();
    let pvals: Vec<f64> = grid.iter().map(|&w| perio(w)).collect();

    // local maxima first, then all grid points as fallback, both by descending P
    let mut cand: Vec<usize> = (0..GRID_N)
        .filter(|&i| (i == 0 || pvals[i] >= pvals[i - 1]) && (i == GRID_N - 1 || pvals[i] >= pvals[i + 1]))
        .collect();
    cand.sort_by(|&a, &b| pvals[b].partial_cmp(&pvals[a]).unwrap());
    let mut rest: Vec<usize> = (0..GRID_N).collect();
    rest.sort_by(|&a, &b| pvals[b].partial_cmp(&pvals[a]).unwrap());
    cand.extend(rest);

    let min_sep = 4.0 * step;
    let mut picked: Vec<f64> = Vec::new();
    for &idx in &cand {
        let w = grid[idx];
        if picked.iter().all(|&p| (p - w).abs() > min_sep) {
            picked.push(w);
            if picked.len() == k {
                break;
            }
        }
    }
    while picked.len() < k {
        picked.push(W_LO + step * (picked.len() as f64 + 1.0) * 7.0);
    }

    // Newton polish on P(w) (analytic derivatives on demeaned y), step clamped.
    let mut freqs: Vec<f64> = picked
        .iter()
        .map(|&w0| {
            let mut w = w0;
            for _ in 0..50 {
                let (mut cc, mut ss, mut c1, mut s1, mut c2, mut s2) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for i in 0..x.len() {
                    let (sn, cs) = (w * x[i]).sin_cos();
                    let (yy, xx) = (yd[i], x[i]);
                    cc += yy * cs;
                    ss += yy * sn;
                    c1 -= yy * xx * sn;
                    s1 += yy * xx * cs;
                    c2 -= yy * xx * xx * cs;
                    s2 -= yy * xx * xx * sn;
                }
                let dp = 2.0 * (cc * c1 + ss * s1);
                let ddp = 2.0 * (c1 * c1 + cc * c2 + s1 * s1 + ss * s2);
                if ddp >= 0.0 {
                    break;
                }
                let mut dw = -dp / ddp;
                dw = dw.clamp(-step, step);
                w = (w + dw).clamp(W_LO, W_HI);
                if dw.abs() < 1e-13 {
                    break;
                }
            }
            w
        })
        .collect();

    // Newton can pull two picks onto the same merged peak; enforce a minimum
    // separation (1.5 grid cells) so the amplitude solve stays nonsingular.
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for i in 1..freqs.len() {
        if freqs[i] - freqs[i - 1] < 1.5 * step {
            freqs[i] = (freqs[i - 1] + 1.5 * step).min(W_HI);
        }
    }

    // merged peaks can leave a near-singular basis; a start needs sane amps,
    // not exact ones, so truncate the amplitude SVD at 3e-3 relative here.
    let (amps, c) = sin_amps_eps(x, y, &freqs, include_const, 3e-3);
    let mut comps: Vec<(f64, f64)> = amps.into_iter().zip(freqs).collect();
    comps.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    Est { comps, c, valid_roots: k, stride: 0 }
}

/// (a) Greedy matching pursuit on a 1-D linear-LS reduction objective, with
/// joint amplitude re-solves and coordinate frequency refinement rounds.
fn estimate_sin_mp(x: &[f64], y: &[f64], k: usize, include_const: bool) -> Est {
    let step = (W_HI - W_LO) / (GRID_N - 1) as f64;
    let grid: Vec<f64> = (0..GRID_N).map(|i| W_LO + step * i as f64).collect();
    // reduction (s.r)^2/(s.s) for a single frequency w against residual r
    let reduction = |w: f64, r: &[f64]| -> f64 {
        let (mut sr, mut ss) = (0.0, 0.0);
        for i in 0..x.len() {
            let s = (w * x[i]).sin();
            sr += s * r[i];
            ss += s * s;
        }
        if ss > 0.0 {
            sr * sr / ss
        } else {
            0.0
        }
    };

    let mut freqs: Vec<f64> = Vec::new();
    let mut resid: Vec<f64> = y.to_vec();
    if include_const {
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        resid = y.iter().map(|v| v - mean).collect();
    }
    for _ in 0..k {
        let mut best_w = grid[0];
        let mut best_v = f64::NEG_INFINITY;
        for &w in &grid {
            let v = reduction(w, &resid);
            if v > best_v {
                best_v = v;
                best_w = w;
            }
        }
        let lo = (best_w - step).max(0.05);
        let hi = best_w + step;
        let f = |w: f64| reduction(w, &resid);
        let w_ref = golden_max(&f, lo, hi, 70);
        freqs.push(w_ref);
        let (amps, c) = sin_amps(x, y, &freqs, include_const);
        let comps: Vec<(f64, f64)> = amps.into_iter().zip(freqs.iter().copied()).collect();
        resid = sin_residual(x, y, &comps, c);
    }

    // coordinate refinement: re-fit each frequency against residual+own term
    let amps0 = sin_amps(x, y, &freqs, include_const);
    let mut amps = amps0.0;
    let mut c = amps0.1;
    for round in 0..3 {
        let half = step * 0.5f64.powi(round as i32); // step, step/2, step/4
        for i in 0..k {
            let mut comps_now: Vec<(f64, f64)> = amps.iter().copied().zip(freqs.iter().copied()).collect();
            let resid_now = sin_residual(x, y, &comps_now, c);
            let ai = comps_now[i].0;
            let wi = comps_now[i].1;
            let ri: Vec<f64> = resid_now
                .iter()
                .zip(x)
                .map(|(&r, &xi)| r + ai * (wi * xi).sin())
                .collect();
            let f = |w: f64| reduction(w, &ri);
            freqs[i] = golden_max(&f, (wi - half).max(0.05), wi + half, 70);
            let solved = sin_amps(x, y, &freqs, include_const);
            amps = solved.0;
            c = solved.1;
            comps_now = amps.iter().copied().zip(freqs.iter().copied()).collect();
            let _ = comps_now;
        }
    }
    let mut comps: Vec<(f64, f64)> = amps.into_iter().zip(freqs).collect();
    comps.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    Est { comps, c, valid_roots: k, stride: 0 }
}

/// (sin, subspace) ESPRIT: the uniform-grid sequence has Hankel rank 2K.
/// Truncate the Hankel SVD to the 2K-dim signal subspace, solve the shift
/// invariance U2 ~= U1 * Phi, eigenvalues of Phi are e^{+-i b_i h}; freqs are
/// |angle|/h. Super-resolves below the Rayleigh limit that defeats the
/// periodogram/MP on x in [0,1] (freq spacing ~2.3-3.9 << 2*pi lobe width).
/// valid_roots counts roots with | |r| - 1 | < 0.1 (unit-circle check).
fn estimate_sin_esprit(x: &[f64], y: &[f64], k: usize, include_const: bool) -> Est {
    let m = y.len();
    let ord = 2 * k;
    let h = if m > 1 { x[1] - x[0] } else { 1.0 };
    let fill_freqs = |have: &[f64]| -> Vec<f64> {
        // deterministic grid fill, farthest-first, for missing frequencies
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
    if m < ord + 2 || !(h > 0.0) {
        let freqs = fill_freqs(&[]);
        let (amps, c) = sin_amps(x, y, &freqs, include_const);
        return Est { comps: amps.into_iter().zip(freqs).collect(), c, valid_roots: 0, stride: 1 };
    }
    let l = m / 2; // Hankel window rows
    let cols = m - l + 1;
    let mut hank = DMatrix::<f64>::zeros(l, cols);
    for i in 0..l {
        for j in 0..cols {
            hank[(i, j)] = y[i + j];
        }
    }
    let svd = hank.svd(true, false);
    let u = match &svd.u {
        Some(u) => u.clone(),
        None => {
            let freqs = fill_freqs(&[]);
            let (amps, c) = sin_amps(x, y, &freqs, include_const);
            return Est { comps: amps.into_iter().zip(freqs).collect(), c, valid_roots: 0, stride: 1 };
        }
    };
    // signal subspace Uk (l x ord), shift-invariance solve U1 * Phi = U2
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
        // plausibility filter: true roots are on the unit circle with small
        // angles (b*h <= 4*pi*h ~ 0.2). Under noise, roots scatter off the
        // circle with essentially random angles; reject those (grid-filled
        // below) instead of emitting freq ~ pi/h ~ 200.
        let f = ang / h;
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && (0.2..4.0 * std::f64::consts::PI + 0.5).contains(&f) {
            freqs.push(f);
            if (z.norm() - 1.0).abs() < 0.1 {
                valid += 1;
            }
        }
    }
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if freqs.len() > k {
        freqs.truncate(k);
    }
    let freqs = fill_freqs(&freqs);
    let (amps, c) = sin_amps(x, y, &freqs, include_const);
    let mut comps: Vec<(f64, f64)> = amps.into_iter().zip(freqs).collect();
    comps.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    Est { comps, c, valid_roots: valid, stride: 1 }
}

/// exp/Prony amplitude solve on the original grid for candidate rates.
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

/// (exp) Prony: order-K linear recurrence from a Hankel system, companion
/// eigenvalues = roots r_i, rates = -ln(r_i)/h. Stride chosen by residual.
fn estimate_exp_prony(x: &[f64], y: &[f64], k: usize) -> Est {
    let mut best: Option<(f64, Vec<(f64, f64)>, usize, usize)> = None; // (mse, comps, valid, stride)

    for &stride in &[1usize, 2, 4, 8] {
        let seq: Vec<f64> = y.iter().step_by(stride).copied().collect();
        let n = seq.len();
        if n < 2 * k || n - k < k {
            continue; // need at least k equations and a determined system
        }
        let h = x[stride] - x[0];
        if !(h > 0.0) {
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

        // companion matrix: subdiagonal ones, last column = coef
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

        // fill missing rates from a fixed log grid in [0.3, 6], farthest-first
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

    match best {
        Some((_, comps, valid, stride)) => Est { comps, c: 0.0, valid_roots: valid, stride },
        None => {
            // degenerate fallback: log-spaced rates + amplitude solve
            let rates: Vec<f64> = (0..k)
                .map(|i| (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + 0.5) / k as f64).exp())
                .collect();
            let (amps, _) = exp_amps(x, y, &rates);
            Est {
                comps: amps.into_iter().zip(rates).collect(),
                c: 0.0,
                valid_roots: 0,
                stride: 0,
            }
        }
    }
}

/// Time an estimator: run it `reps` times, return (result of first run, ms/run).
fn timed_est<F: Fn() -> Est>(f: F, reps: usize) -> (Est, f64) {
    let first = f();
    let t0 = Instant::now();
    for _ in 1..reps {
        let _ = f();
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
    (first, ms)
}

// --------------------------------------------------------------------- fits

struct FitRec {
    wall_ms: f64, // median wall of the reps actually run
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
    k: usize,
    odd: bool,
    budget_ms: f64,
    reps: usize,
) -> FitRec {
    let (tru_comps, tru_c) = theta_comps(&case.theta_true, k, odd);
    let opts = FitOptions { budget_ms, ..Default::default() };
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
        if walls[0] > 300.0 {
            break; // slow crawl: one rep is enough (steps are deterministic)
        }
    }
    let last = last.unwrap();
    let (comps, c) = theta_comps(&last.params, k, odd);
    let extra = if odd { (c - tru_c).abs() } else { 0.0 };
    let perm_err = best_match_err(&comps, &tru_comps, extra);
    FitRec {
        wall_ms: median(&walls),
        steps: last.steps,
        nfev: last.nfev,
        loss: last.loss,
        perm_err,
        success: last.loss <= 1e-16 && perm_err <= 1e-4,
    }
}

struct Row {
    label: String,
    recs: Vec<FitRec>,
    est_ms: Vec<f64>, // per-seed estimator time (0 for baseline)
}

impl Row {
    fn print(&self, est: bool) {
        let walls: Vec<f64> = self.recs.iter().map(|r| r.wall_ms).collect();
        let totals: Vec<f64> = self
            .recs
            .iter()
            .zip(&self.est_ms)
            .map(|(r, e)| r.wall_ms + e)
            .collect();
        let steps: Vec<f64> = self.recs.iter().map(|r| r.steps as f64).collect();
        let nfev: Vec<f64> = self.recs.iter().map(|r| r.nfev as f64).collect();
        let losses: Vec<f64> = self.recs.iter().map(|r| r.loss).collect();
        let perrs: Vec<f64> = self.recs.iter().map(|r| r.perm_err).collect();
        let succ = self.recs.iter().filter(|r| r.success).count();
        let est_txt = if est {
            format!(" (tot {:.3})", median(&totals))
        } else {
            String::new()
        };
        println!(
            "{:<34} medwall {:10.3} ms{}  medsteps {:>8.0}  mednfev {:>7.0}  medloss {:11.3e}  medperr {:9.2e}  gate {}/{}",
            self.label,
            median(&walls),
            est_txt,
            median(&steps),
            median(&nfev),
            median(&losses),
            median(&perrs),
            succ,
            self.recs.len()
        );
    }
    /// Median (wall + est) over successful seeds; None if <5 successes.
    fn med_total_success(&self) -> Option<f64> {
        let v: Vec<f64> = self
            .recs
            .iter()
            .zip(&self.est_ms)
            .filter(|(r, _)| r.success)
            .map(|(r, e)| r.wall_ms + e)
            .collect();
        if v.len() >= 5 {
            Some(median(&v))
        } else {
            None
        }
    }
    fn succ(&self) -> usize {
        self.recs.iter().filter(|r| r.success).count()
    }
    fn med_wall(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.wall_ms).collect::<Vec<_>>())
    }
    fn med_est(&self) -> f64 {
        median(&self.est_ms)
    }
}

fn speedup_txt(base: &Row, spec: &Row) -> String {
    match (base.med_total_success(), spec.med_total_success()) {
        (Some(b), Some(s)) if s > 0.0 => format!("{:.2}x (succ-median totals)", b / s),
        _ => format!(
            "n/a (succ {}/{}, medwall ratio {:.2}x)",
            spec.succ(),
            spec.recs.len(),
            base.med_wall() / spec.med_wall().max(1e-9)
        ),
    }
}

// ---------------------------------------------------------------------- main

fn main() {
    let seeds: Vec<u64> = (101..=110).collect();
    println!("== spectral-start exploration (sin MP/PER, exp Prony) ==");
    println!("gate target: loss <= 1e-16 AND best-permutation param err <= 1e-4; 10 seeds/class");
    println!("estimator K known (would be parsed from the expression); estimators deterministic (fixed grids)\n");

    // ------------- pre-fit accuracy + A/B accumulation, per kind/K -------------
    struct ClassOut {
        base_near: Row,
        base_far: Row,
        spec: Row, // MP (sin) / Prony (exp)
        spec2: Option<Row>, // PER (sin only)
        spec3: Option<Row>, // ESPRIT (sin only)
        prefit_spec: Vec<f64>,
        prefit_spec2: Vec<f64>,
        prefit_spec3: Vec<f64>,
        freq_spec: Vec<f64>,
        freq_spec2: Vec<f64>,
        freq_spec3: Vec<f64>,
        prefit_base_near: Vec<f64>,
        prefit_base_far: Vec<f64>,
        initloss_spec: Vec<f64>,
        est_ms_spec: Vec<f64>,
        valid_roots: Vec<f64>,
        strides: Vec<usize>,
    }

    let mut sin_out: Vec<(usize, ClassOut)> = Vec::new();
    let mut exp_out: Vec<(usize, ClassOut)> = Vec::new();
    let mut sin_budget: Vec<(usize, ClassOut)> = Vec::new();
    let mut exp_budget: Vec<(usize, ClassOut)> = Vec::new();

    for &k in &[3usize, 5usize] {
        let p = 2 * k;
        // ============================ SIN ============================
        {
            let model = compile(&sin_mixture(p, true, seeds[0]).expr, &["x".to_string()], None).unwrap();
            let mut co = ClassOut {
                base_near: Row { label: format!("sin K={k} near base"), recs: vec![], est_ms: vec![] },
                base_far: Row { label: format!("sin K={k} far  base"), recs: vec![], est_ms: vec![] },
                spec: Row { label: format!("sin K={k} specMP"), recs: vec![], est_ms: vec![] },
                spec2: Some(Row { label: format!("sin K={k} specPER"), recs: vec![], est_ms: vec![] }),
                spec3: Some(Row { label: format!("sin K={k} specESPRIT"), recs: vec![], est_ms: vec![] }),
                prefit_spec: vec![],
                prefit_spec2: vec![],
                prefit_spec3: vec![],
                freq_spec: vec![],
                freq_spec2: vec![],
                freq_spec3: vec![],
                prefit_base_near: vec![],
                prefit_base_far: vec![],
                initloss_spec: vec![],
                est_ms_spec: vec![],
                valid_roots: vec![],
                strides: vec![],
            };
            let mut cob = ClassOut {
                base_near: Row { label: format!("sin K={k} near base[5ms]"), recs: vec![], est_ms: vec![] },
                base_far: Row { label: format!("sin K={k} far  base[5ms]"), recs: vec![], est_ms: vec![] },
                spec: Row { label: format!("sin K={k} specMP[5ms]"), recs: vec![], est_ms: vec![] },
                spec2: Some(Row { label: format!("sin K={k} specPER[5ms]"), recs: vec![], est_ms: vec![] }),
                spec3: Some(Row { label: format!("sin K={k} specESPRIT[5ms]"), recs: vec![], est_ms: vec![] }),
                prefit_spec: vec![],
                prefit_spec2: vec![],
                prefit_spec3: vec![],
                freq_spec: vec![],
                freq_spec2: vec![],
                freq_spec3: vec![],
                prefit_base_near: vec![],
                prefit_base_far: vec![],
                initloss_spec: vec![],
                est_ms_spec: vec![],
                valid_roots: vec![],
                strides: vec![],
            };
            for &seed in &seeds {
                let near = sin_mixture(p, true, seed);
                let far = sin_mixture(p, false, seed);
                let (tru_comps, _) = theta_comps(&near.theta_true, k, false);

                let (est_mp, est_ms_mp) = timed_est(|| estimate_sin_mp(&near.x, &near.y, k, false), 20);
                let (est_per, est_ms_per) = timed_est(|| estimate_sin_periodogram(&near.x, &near.y, k, false), 20);
                let (est_esp, est_ms_esp) = timed_est(|| estimate_sin_esprit(&near.x, &near.y, k, false), 20);
                let p0_mp = comps_to_p0(&est_mp.comps, est_mp.c, false);
                let p0_per = comps_to_p0(&est_per.comps, est_per.c, false);
                let p0_esp = comps_to_p0(&est_esp.comps, est_esp.c, false);

                co.prefit_spec.push(best_match_err(&est_mp.comps, &tru_comps, 0.0));
                co.prefit_spec2.push(best_match_err(&est_per.comps, &tru_comps, 0.0));
                co.prefit_spec3.push(best_match_err(&est_esp.comps, &tru_comps, 0.0));
                let tru_b = freq_only(&tru_comps);
                co.freq_spec.push(best_match_err(&freq_only(&est_mp.comps), &tru_b, 0.0));
                co.freq_spec2.push(best_match_err(&freq_only(&est_per.comps), &tru_b, 0.0));
                co.freq_spec3.push(best_match_err(&freq_only(&est_esp.comps), &tru_b, 0.0));
                let (bc, _) = theta_comps(&near.p0, k, false);
                co.prefit_base_near.push(best_match_err(&bc, &tru_comps, 0.0));
                let (bc, _) = theta_comps(&far.p0, k, false);
                co.prefit_base_far.push(best_match_err(&bc, &tru_comps, 0.0));
                let resid = sin_residual(&near.x, &near.y, &est_mp.comps, est_mp.c);
                co.initloss_spec.push(mse_of(&resid));
                co.est_ms_spec.push(est_ms_mp);

                // unlimited budget (120 s cap per fit)
                co.base_near.recs.push(run_fit(&model, &near, &near.p0.clone(), k, false, 120_000.0, 3));
                co.base_far.recs.push(run_fit(&model, &far, &far.p0.clone(), k, false, 120_000.0, 3));
                co.spec.recs.push(run_fit(&model, &near, &p0_mp, k, false, 120_000.0, 3));
                co.spec2.as_mut().unwrap().recs.push(run_fit(&model, &near, &p0_per, k, false, 120_000.0, 3));
                co.spec3.as_mut().unwrap().recs.push(run_fit(&model, &near, &p0_esp, k, false, 120_000.0, 3));
                co.base_near.est_ms.push(0.0);
                co.base_far.est_ms.push(0.0);
                co.spec.est_ms.push(est_ms_mp);
                co.spec2.as_mut().unwrap().est_ms.push(est_ms_per);
                co.spec3.as_mut().unwrap().est_ms.push(est_ms_esp);

                // 5 ms budget (solver budget starts at fit(); est time added in totals)
                cob.base_near.recs.push(run_fit(&model, &near, &near.p0.clone(), k, false, 5.0, 3));
                cob.base_far.recs.push(run_fit(&model, &far, &far.p0.clone(), k, false, 5.0, 3));
                cob.spec.recs.push(run_fit(&model, &near, &p0_mp, k, false, 5.0, 3));
                cob.spec2.as_mut().unwrap().recs.push(run_fit(&model, &near, &p0_per, k, false, 5.0, 3));
                cob.spec3.as_mut().unwrap().recs.push(run_fit(&model, &near, &p0_esp, k, false, 5.0, 3));
                cob.base_near.est_ms.push(0.0);
                cob.base_far.est_ms.push(0.0);
                cob.spec.est_ms.push(est_ms_mp);
                cob.spec2.as_mut().unwrap().est_ms.push(est_ms_per);
                cob.spec3.as_mut().unwrap().est_ms.push(est_ms_esp);
            }
            sin_out.push((k, co));
            sin_budget.push((k, cob));
        }
        // ============================ EXP ============================
        {
            let model = compile(&exp_mixture(p, true, seeds[0]).expr, &["x".to_string()], None).unwrap();
            let mut co = ClassOut {
                base_near: Row { label: format!("exp K={k} near base"), recs: vec![], est_ms: vec![] },
                base_far: Row { label: format!("exp K={k} far  base"), recs: vec![], est_ms: vec![] },
                spec: Row { label: format!("exp K={k} specPRONY"), recs: vec![], est_ms: vec![] },
                spec2: None,
                spec3: None,
                prefit_spec: vec![],
                prefit_spec2: vec![],
                prefit_spec3: vec![],
                freq_spec: vec![],
                freq_spec2: vec![],
                freq_spec3: vec![],
                prefit_base_near: vec![],
                prefit_base_far: vec![],
                initloss_spec: vec![],
                est_ms_spec: vec![],
                valid_roots: vec![],
                strides: vec![],
            };
            let mut cob = ClassOut {
                base_near: Row { label: format!("exp K={k} near base[5ms]"), recs: vec![], est_ms: vec![] },
                base_far: Row { label: format!("exp K={k} far  base[5ms]"), recs: vec![], est_ms: vec![] },
                spec: Row { label: format!("exp K={k} specPRONY[5ms]"), recs: vec![], est_ms: vec![] },
                spec2: None,
                spec3: None,
                prefit_spec: vec![],
                prefit_spec2: vec![],
                prefit_spec3: vec![],
                freq_spec: vec![],
                freq_spec2: vec![],
                freq_spec3: vec![],
                prefit_base_near: vec![],
                prefit_base_far: vec![],
                initloss_spec: vec![],
                est_ms_spec: vec![],
                valid_roots: vec![],
                strides: vec![],
            };
            for &seed in &seeds {
                let near = exp_mixture(p, true, seed);
                let far = exp_mixture(p, false, seed);
                let (tru_comps, _) = theta_comps(&near.theta_true, k, false);

                let (est, est_ms) = timed_est(|| estimate_exp_prony(&near.x, &near.y, k), 20);
                let p0_spec = comps_to_p0(&est.comps, 0.0, false);

                co.prefit_spec.push(best_match_err(&est.comps, &tru_comps, 0.0));
                co.freq_spec.push(best_match_err(&freq_only(&est.comps), &freq_only(&tru_comps), 0.0));
                let (bc, _) = theta_comps(&near.p0, k, false);
                co.prefit_base_near.push(best_match_err(&bc, &tru_comps, 0.0));
                let (bc, _) = theta_comps(&far.p0, k, false);
                co.prefit_base_far.push(best_match_err(&bc, &tru_comps, 0.0));
                // initial loss of the spectral start on the clean data
                let resid: Vec<f64> = near
                    .x
                    .iter()
                    .zip(&near.y)
                    .map(|(&xi, &yi)| {
                        yi - est.comps.iter().map(|&(a, b)| a * (-b * xi).exp()).sum::<f64>()
                    })
                    .collect();
                co.initloss_spec.push(mse_of(&resid));
                co.est_ms_spec.push(est_ms);
                co.valid_roots.push(est.valid_roots as f64);
                co.strides.push(est.stride);

                co.base_near.recs.push(run_fit(&model, &near, &near.p0.clone(), k, false, 120_000.0, 3));
                co.base_far.recs.push(run_fit(&model, &far, &far.p0.clone(), k, false, 120_000.0, 3));
                co.spec.recs.push(run_fit(&model, &near, &p0_spec, k, false, 120_000.0, 3));
                co.base_near.est_ms.push(0.0);
                co.base_far.est_ms.push(0.0);
                co.spec.est_ms.push(est_ms);

                cob.base_near.recs.push(run_fit(&model, &near, &near.p0.clone(), k, false, 5.0, 3));
                cob.base_far.recs.push(run_fit(&model, &far, &far.p0.clone(), k, false, 5.0, 3));
                cob.spec.recs.push(run_fit(&model, &near, &p0_spec, k, false, 5.0, 3));
                cob.base_near.est_ms.push(0.0);
                cob.base_far.est_ms.push(0.0);
                cob.spec.est_ms.push(est_ms);
            }
            exp_out.push((k, co));
            exp_budget.push((k, cob));
        }
    }

    // ---------------- pre-fit accuracy ----------------
    println!("--- pre-fit estimator accuracy (10 seeds; best-perm max|d(a,b)|, median [worst]) ---");
    for (k, co) in &sin_out {
        println!(
            "sin K={k} MP : perm_err {:.3e} [{:.3e}]  freq_err {:.3e} [{:.3e}]  initloss {:.3e}  est {:.3} ms",
            median(&co.prefit_spec),
            co.prefit_spec.iter().cloned().fold(0.0f64, f64::max),
            median(&co.freq_spec),
            co.freq_spec.iter().cloned().fold(0.0f64, f64::max),
            median(&co.initloss_spec),
            median(&co.est_ms_spec),
        );
        println!(
            "sin K={k} PER: perm_err {:.3e} [{:.3e}]  freq_err {:.3e} [{:.3e}]  est {:.3} ms",
            median(&co.prefit_spec2),
            co.prefit_spec2.iter().cloned().fold(0.0f64, f64::max),
            median(&co.freq_spec2),
            co.freq_spec2.iter().cloned().fold(0.0f64, f64::max),
            co.spec2.as_ref().unwrap().med_est(),
        );
        println!(
            "sin K={k} ESPRIT: perm_err {:.3e} [{:.3e}]  freq_err {:.3e} [{:.3e}]  est {:.3} ms",
            median(&co.prefit_spec3),
            co.prefit_spec3.iter().cloned().fold(0.0f64, f64::max),
            median(&co.freq_spec3),
            co.freq_spec3.iter().cloned().fold(0.0f64, f64::max),
            co.spec3.as_ref().unwrap().med_est(),
        );
        println!(
            "sin K={k} base p0 perm_err: near {:.3e}  far {:.3e}",
            median(&co.prefit_base_near),
            median(&co.prefit_base_far)
        );
    }
    for (k, co) in &exp_out {
        let mut stride_hist = std::collections::HashMap::new();
        for &s in &co.strides {
            *stride_hist.entry(s).or_insert(0usize) += 1;
        }
        let hist: Vec<String> = stride_hist.iter().map(|(s, n)| format!("s{s}:{n}")).collect();
        println!(
            "exp K={k} PRONY: perm_err {:.3e} [{:.3e}]  rate_err {:.3e} [{:.3e}]  initloss {:.3e}  est {:.3} ms  valid_roots med {:.0}/{}  strides {}",
            median(&co.prefit_spec),
            co.prefit_spec.iter().cloned().fold(0.0f64, f64::max),
            median(&co.freq_spec),
            co.freq_spec.iter().cloned().fold(0.0f64, f64::max),
            median(&co.initloss_spec),
            median(&co.est_ms_spec),
            median(&co.valid_roots),
            k,
            hist.join(",")
        );
        println!(
            "exp K={k} base p0 perm_err: near {:.3e}  far {:.3e}",
            median(&co.prefit_base_near),
            median(&co.prefit_base_far)
        );
    }
    println!();

    // ---------------- A/B, unlimited ----------------
    println!("--- A/B unlimited budget (median over 10 seeds; spectral tot = fit + estimator) ---");
    for (k, co) in &sin_out {
        co.base_near.print(false);
        co.base_far.print(false);
        co.spec.print(true);
        co.spec2.as_ref().unwrap().print(true);
        co.spec3.as_ref().unwrap().print(true);
        println!("  sin K={k} far: MP speedup {}, PER speedup {}, ESPRIT speedup {}",
            speedup_txt(&co.base_far, &co.spec),
            speedup_txt(&co.base_far, co.spec2.as_ref().unwrap()),
            speedup_txt(&co.base_far, co.spec3.as_ref().unwrap()));
        println!("  sin K={k} near: MP speedup {}, ESPRIT speedup {}",
            speedup_txt(&co.base_near, &co.spec), speedup_txt(&co.base_near, co.spec3.as_ref().unwrap()));
    }
    for (k, co) in &exp_out {
        co.base_near.print(false);
        co.base_far.print(false);
        co.spec.print(true);
        println!("  exp K={k} far: PRONY speedup {}", speedup_txt(&co.base_far, &co.spec));
        println!("  exp K={k} near: PRONY speedup {}", speedup_txt(&co.base_near, &co.spec));
    }
    println!();

    // ---------------- A/B, 5 ms budget ----------------
    println!("--- A/B 5 ms solver budget (spectral tot adds estimator time on top of the 5 ms fit budget) ---");
    for (k, co) in &sin_budget {
        co.base_near.print(false);
        co.base_far.print(false);
        co.spec.print(true);
        co.spec2.as_ref().unwrap().print(true);
        co.spec3.as_ref().unwrap().print(true);
        println!("  sin K={k} far[5ms]: MP gate {}/10, ESPRIT gate {}/10 vs base {}/10; near[5ms]: MP {}/10, ESPRIT {}/10 vs base {}/10",
            co.spec.succ(), co.spec3.as_ref().unwrap().succ(), co.base_far.succ(),
            co.spec.succ(), co.spec3.as_ref().unwrap().succ(), co.base_near.succ());
    }
    for (k, co) in &exp_budget {
        co.base_near.print(false);
        co.base_far.print(false);
        co.spec.print(true);
        println!("  exp K={k} far[5ms]: PRONY gate {}/10 vs base {}/10; near[5ms]: PRONY gate {}/10 vs base {}/10",
            co.spec.succ(), co.base_far.succ(), co.spec.succ(), co.base_near.succ());
    }
    println!();

    // ---------------- 2x criterion / ceilings ----------------
    println!("--- 2x criterion: classes where baseline is slow are 'sin far starts'; ceilings = base wall if fit were free ---");
    for (k, co) in &sin_out {
        let bw = co.base_far.med_wall();
        let bw_near = co.base_near.med_wall();
        println!(
            "sin K={k} far: base medwall {:.3} ms, MP est {:.3} ms => fit-free ceiling {:.1}x (near base {:.3} ms => ceiling {:.1}x); ESPRIT est {:.3} ms => ceiling {:.1}x",
            bw,
            co.spec.med_est(),
            bw / co.spec.med_est().max(1e-9),
            bw_near,
            bw_near / co.spec.med_est().max(1e-9),
            co.spec3.as_ref().unwrap().med_est(),
            bw / co.spec3.as_ref().unwrap().med_est().max(1e-9)
        );
    }
    for (k, co) in &exp_out {
        let bw = co.base_far.med_wall();
        println!(
            "exp K={k} far: base medwall {:.3} ms, PRONY est {:.3} ms => fit-free ceiling {:.2}x",
            bw,
            co.spec.med_est(),
            bw / co.spec.med_est().max(1e-9)
        );
    }
    println!();

    // ---------------- robustness: noise + wrong K (estimator only) ----------------
    println!("--- robustness (estimator only; noisy y / wrong K; best-perm err median [worst], 10 seeds) ---");
    for &k in &[3usize, 5usize] {
        for &sigma in &[1e-3f64, 1e-2] {
            let (mut e_mp, mut e_per, mut e_esp) = (Vec::new(), Vec::new(), Vec::new());
            for &seed in &seeds {
                let case = sin_mixture(2 * k, true, seed);
                let (tru, _) = theta_comps(&case.theta_true, k, false);
                let mut rng = Rng(9_000_000 + seed);
                let yn: Vec<f64> = case.y.iter().map(|v| v + sigma * rng.normal()).collect();
                let est_mp = estimate_sin_mp(&case.x, &yn, k, false);
                e_mp.push(best_match_err(&est_mp.comps, &tru, 0.0));
                let est_per = estimate_sin_periodogram(&case.x, &yn, k, false);
                e_per.push(best_match_err(&est_per.comps, &tru, 0.0));
                let est_esp = estimate_sin_esprit(&case.x, &yn, k, false);
                e_esp.push(best_match_err(&est_esp.comps, &tru, 0.0));
            }
            println!(
                "sin K={k} sigma={sigma}: MP {:.3e} [{:.3e}]   PER {:.3e} [{:.3e}]   ESPRIT {:.3e} [{:.3e}]",
                median(&e_mp),
                e_mp.iter().cloned().fold(0.0f64, f64::max),
                median(&e_per),
                e_per.iter().cloned().fold(0.0f64, f64::max),
                median(&e_esp),
                e_esp.iter().cloned().fold(0.0f64, f64::max)
            );
        }
        for &dk in &[-1isize, 1isize] {
            let kest = (k as isize + dk).max(1) as usize;
            let (mut e_mp, mut e_per, mut e_esp) = (Vec::new(), Vec::new(), Vec::new());
            for &seed in &seeds {
                let case = sin_mixture(2 * k, true, seed);
                let (tru, _) = theta_comps(&case.theta_true, k, false);
                let est_mp = estimate_sin_mp(&case.x, &case.y, kest, false);
                e_mp.push(best_match_err(&est_mp.comps, &tru, 0.0));
                let est_per = estimate_sin_periodogram(&case.x, &case.y, kest, false);
                e_per.push(best_match_err(&est_per.comps, &tru, 0.0));
                let est_esp = estimate_sin_esprit(&case.x, &case.y, kest, false);
                e_esp.push(best_match_err(&est_esp.comps, &tru, 0.0));
            }
            println!(
                "sin K={k} as K={kest}: MP {:.3e} [{:.3e}]   PER {:.3e} [{:.3e}]   ESPRIT {:.3e} [{:.3e}]  (matched-subset err)",
                median(&e_mp),
                e_mp.iter().cloned().fold(0.0f64, f64::max),
                median(&e_per),
                e_per.iter().cloned().fold(0.0f64, f64::max),
                median(&e_esp),
                e_esp.iter().cloned().fold(0.0f64, f64::max)
            );
        }
    }
    for &k in &[3usize, 5usize] {
        for &sigma in &[1e-3f64, 1e-2] {
            let (mut errs, mut valids) = (Vec::new(), Vec::new());
            for &seed in &seeds {
                let case = exp_mixture(2 * k, true, seed);
                let (tru, _) = theta_comps(&case.theta_true, k, false);
                let mut rng = Rng(9_000_000 + seed);
                let yn: Vec<f64> = case.y.iter().map(|v| v + sigma * rng.normal()).collect();
                let est = estimate_exp_prony(&case.x, &yn, k);
                errs.push(best_match_err(&est.comps, &tru, 0.0));
                valids.push(est.valid_roots as f64);
            }
            println!(
                "exp K={k} sigma={sigma}: PRONY {:.3e} [{:.3e}]  valid_roots med {:.0}/{}",
                median(&errs),
                errs.iter().cloned().fold(0.0f64, f64::max),
                median(&valids),
                k
            );
        }
        for &dk in &[-1isize, 1isize] {
            let kest = (k as isize + dk).max(1) as usize;
            let (mut errs, mut valids) = (Vec::new(), Vec::new());
            for &seed in &seeds {
                let case = exp_mixture(2 * k, true, seed);
                let (tru, _) = theta_comps(&case.theta_true, k, false);
                let est = estimate_exp_prony(&case.x, &case.y, kest);
                errs.push(best_match_err(&est.comps, &tru, 0.0));
                valids.push(est.valid_roots as f64);
            }
            println!(
                "exp K={k} as K={kest}: PRONY {:.3e} [{:.3e}]  valid_roots med {:.0}/{}  (matched-subset err)",
                median(&errs),
                errs.iter().cloned().fold(0.0f64, f64::max),
                median(&valids),
                kest
            );
        }
    }
}
