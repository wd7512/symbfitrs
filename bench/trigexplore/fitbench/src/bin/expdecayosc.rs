//! Structural (data-only) start for damped-sinusoid models, A/B'd against the
//! suite-given start. Exploration only; no src/ changes.
//!
//! PRIMARY CLASS — ExpDecayOsc fits in bench/suites/fitbenchmarking.py.
//! Exact Muon form (fitbenchmarking.py:54-59):
//!   ExpDecayOsc(A, Lambda, Frequency, Phi):
//!     A * exp(-Lambda*x) * cos(2*pi*Frequency*x + Phi)
//! expressed in Rust as
//!   {A}*exp(-{Lambda}*x)*cos(2*pi*{Frequency}*x+{Phi})
//! i.e. the task's template a*exp(-b*x)*sin(c*x+d)+e with sin<->cos absorbed
//! into the phase and e supplied by a separate FlatBackground component.
//! The only loadable Muon problem (see loader counts below) is
//! EMU 67068 coadd 67108: FlatBackground + 3x ExpDecayOsc, m=612 after the
//! fit_ranges x in [0.1,10] filter, p=13, given start
//! [0.05, (0.2,0.2,0.1,0), (0.2,0.2,1,0), (0.2,0.2,5,0)].
//! The other 3 Muon files use DynamicKuboToyabe, which the suite skips as
//! Unsupported (fitbenchmarking.py:46-73 has no such component), so the
//! available Muon count is 1 loadable / 3 skipped (the loader prints both).
//!
//! ESTIMATOR (deterministic, closed-form pieces + bounded pattern search):
//!   (1) e0 = mean of the last 10% of y (far asymptote).
//!   (2) K=1 only: envelope from local maxima of |y-e0| -> log-linear LS for
//!       (ln a, b); zero crossings of y-e0 -> angular frequency c.
//!   (3) ESPRIT on y-e0: covariance form (Hankel Gram eigensystem, window
//!       L<=48) on three uniform views of the series — strided, block-mean
//!       x4, block-mean x8. Block averaging preserves exponential poles
//!       (only per-pole complex gains change) while cutting the white-noise
//!       floor, which matters here: on the raw Muon series the Hankel
//!       spectrum has one separated singular value and raw ESPRIT poles are
//!       noise scatter (measured in prototyping; block views consistently
//!       recover poles near F=1.5 and F=2.5 cycles/unit). Poles give
//!       (b_i, c_i) = (-ln|z_i|/h, angle(z_i)/h); real positive poles give a
//!       pure-decay component (c_i=0). Ord = 2K+1 (the +1 absorbs residual
//!       constant error). Candidate sets: top-K poles by LS contribution,
//!       best-real-pole + top-(K-1) complex, and a scanned pure-exp
//!       component (Lambda grid, joint LS) + top-(K-1) complex. The scanned
//!       exp component matters for Muon: the best-fit first component is
//!       effectively F~0 (a decaying exponential), which complex-pole-only
//!       sets miss (init MSE 3.1e-5 without it vs 2.3e-5 with it, best
//!       achievable 2.18e-5).
//!   (4) Linear LS (Gram normal equations) for amplitudes/phases/constant at
//!       fixed (b_i, c_i): basis [exp(-b_i x)cos(c_i x),
//!       exp(-b_i x)sin(c_i x)] (+1 column for a pure-exp component, +const).
//!       Then <=2 rounds of alternating coordinate pattern search over
//!       (b_i, c_i) with the linear solve redone per trial, evaluated on a
//!       block-mean/subsampled series (~120 pts) for speed, with a safeguard
//!       keeping the pre-search set if the refined set is worse on raw data.
//!   (5) Loss guard (as in lin-init/struct-init practice): if the model's
//!       init loss at the structural start exceeds that at the given start,
//!       fall back to the given start (estimator time still charged; the
//!       guard triggers are printed). Near-zero frequencies (phase span
//!       <0.02 rad) are snapped to a pure-exp representation (F=0, Phi=0)
//!       in both the basis and the Muon mapping, avoiding the degenerate
//!       huge-A/Phi~pi/2 parameterisation that makes LM crawl.
//!   Muon mapping: P_i,Q_i -> A_i=hypot(P,Q), Phi_i=atan2(-Q,P),
//!   Frequency_i=c_i/(2pi); components sorted by Frequency onto the
//!   ExpDecayOsc slots in file order; FlatBackground gets the LS constant.
//!
//! SECONDARY (single-var) classes:
//!   - damped: gate-synthetic form a*exp(-b*x)*sin(c*x)+d
//!     (bench/gate/workload.py:66-76), generated distributionally exactly as
//!     in smallbench.rs (x=linspace(0.05,2,m), truth U[0.3,1.7]^4, given
//!     start truth*U[0.87,1.13]; m in the gate size grid x 3 seeds = 24
//!     cases). shapes.py has no "damped" family (bench/suites/shapes.py:10-25),
//!     hence the gate-synthetic definition. Estimator: the K=1 damped-sum
//!     estimator above, projected onto the suite form via the sin-basis
//!     coefficient (truth phase is 0, so the cos coefficient -> 0).
//!     Arms: given-near, far (truth*U[0.4,1.6], shapes.py-style), structural.
//!   - am_carrier: a*(1+b*cos(c*x))*sin(d*x), centre (1,0.4,7,41)
//!     (bench/suites/shapes.py:21); the 9 exact frontier far cases embedded
//!     in shapesfrontier.rs:234-242 (truth/far/target), x=linspace(0.01,1,128).
//!     Structural arm: the established ESPRIT K=3 sideband lever copied from
//!     shapesprof.rs (am_esprit_start) — am_carrier is not damped, so the
//!     damped estimator does not apply (no decay, no offset, no phase).
//!
//! PROTOCOL: budget 25 ms per fit (config budgets include 25,
//! bench/configs/fitbenchmarking.toml:5), 7 reps per arm, median wall
//! (median-wall rep supplies steps/nfev/loss/history; structural wall
//! includes the median-of-21 estimator time). Primary success = suite
//! relative mode (fitbenchmarking.toml:6-8: targets 1e-3/1e-8,
//! success="relative", relative_floor=1e-12; scoring.py:57-68):
//!   L_norm - R_norm <= t * max(R_norm, 1e-12),
//! with R = best_found normalised loss = min over {base, structural,
//! one 500 ms given-start diagnostic} in this bin (fitbenchmarking.py:241
//! ref_mode="best_found"). The loose gate workload target (0.8*L0,
//! workload.py:192-204) is printed as context. Secondary success =
//! gate-style loss<=target AND orbit-aware param err<=1e-4 (shapesprof.rs
//! definition; am_carrier targets from shapesfrontier). Time-to-target from
//! the fit history (tracker.rs:117-120), structural tt adds estimator time.
//!
//! 2X CRITERION: class = ExpDecayOsc fits (the single available Muon case;
//! class-level statements are therefore n=1 and flagged as such). PASS iff
//! time-to-relative-target (1e-8) speedup >= 2x with no success lost;
//! ceilings reported as base_wall/(estimator_ms) (fit-free bound) and the
//! measured wall ratio. A negative result is a valid outcome.
//!
//! Run: cargo run --release --offline --manifest-path \
//!        bench/trigexplore/fitbench/Cargo.toml --bin expdecayosc
//! Data: data/external/fitbenchmarking/examples/benchmark_problems (from
//! bench/fixtures/fitbenchmarking.zip via
//! `uv run --no-sync python -m bench.prepare fitbenchmarking`), or
//! $EXPDECAYOSC_DIR=<benchmark_problems root>.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
const BUDGET_MS: f64 = 25.0;
const REPS: usize = 7;
const EST_REPS: usize = 21;
// bench/configs/fitbenchmarking.toml: targets / success / relative_floor.
const REL_TARGETS: [f64; 2] = [1e-3, 1e-8];
const REL_FLOOR: f64 = 1e-12;

// --------------------------------------------------------------------- misc

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    if n == 1 {
        return vec![lo];
    }
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// Least squares via SVD (nalgebra), singular values below eps_rel*smax
/// truncated. Copied from spectral.rs/shapesprof.rs.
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

fn fmt_params(p: &[f64]) -> String {
    let parts: Vec<String> = p.iter().map(|v| format!("{v:.6e}")).collect();
    format!("[{}]", parts.join(", "))
}

// ------------------------------------------------------------- Gram LS core
// Basis for a damped-sinusoid sum at fixed (lambda_i, omega_i):
//   [1 (const)] + per comp: w~0 -> [exp(-lam x)],
//                           else -> [exp(-lam x) cos(wx), exp(-lam x) sin(wx)].

struct Basis {
    cols: Vec<Vec<f64>>,
    /// (start, end) column range per component, in comps order.
    ranges: Vec<(usize, usize)>,
}

fn build_basis(x: &[f64], comps: &[(f64, f64)], has_const: bool) -> Basis {
    let span = (x[x.len() - 1] - x[0]).abs();
    let mut cols: Vec<Vec<f64>> = Vec::new();
    if has_const {
        cols.push(vec![1.0; x.len()]);
    }
    let mut ranges = Vec::new();
    for &(lam, w) in comps {
        let start = cols.len();
        // Pure-exp regime: phase span < 0.02 rad makes the sin column
        // ~ w*x*exp (norm ratio <~1%), which leaves the sin coefficient
        // unidentifiable (huge coef, degenerate A/Phi downstream). Collapse
        // to the single cos~1 column; the model change is O(phase span).
        if w.abs() * span < 0.02 {
            cols.push(x.iter().map(|&xi| (-lam * xi).exp()).collect());
        } else {
            let mut cc = vec![0.0; x.len()];
            let mut ss = vec![0.0; x.len()];
            for i in 0..x.len() {
                let e = (-lam * x[i]).exp();
                let (s, c) = (w * x[i]).sin_cos();
                cc[i] = e * c;
                ss[i] = e * s;
            }
            cols.push(cc);
            cols.push(ss);
        }
        ranges.push((start, cols.len()));
    }
    Basis { cols, ranges }
}

/// Solve a small dense linear system by Gaussian elimination with partial
/// pivoting (flat row-major matrix, overwritten). None if singular.
fn solve_small(a_in: &[f64], b_in: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-300 {
            return None;
        }
        if piv != col {
            for c in 0..n {
                a.swap(col * n + c, piv * n + c);
            }
            b.swap(col, piv);
        }
        let d = a[col * n + col];
        for r in (col + 1)..n {
            let f = a[r * n + col] / d;
            if f != 0.0 {
                for c in col..n {
                    a[r * n + c] -= f * a[col * n + c];
                }
                b[r] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i * n + c] * x[c];
        }
        x[i] = s / a[i * n + i];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// LS from prebuilt columns via Gram normal equations (flat storage, small
/// Gaussian-elimination solve, ridge fallback). Returns (coef, MSE).
fn ls_from_cols(cols: &[Vec<f64>], y: &[f64]) -> (Vec<f64>, f64) {
    let ncol = cols.len();
    let m = y.len();
    if ncol == 0 || m == 0 {
        return (vec![], f64::INFINITY);
    }
    let mut gram = vec![0.0f64; ncol * ncol];
    let mut rhs = vec![0.0f64; ncol];
    let yy: f64 = y.iter().map(|v| v * v).sum();
    for a in 0..ncol {
        rhs[a] = cols[a].iter().zip(y).map(|(u, v)| u * v).sum();
        for b in a..ncol {
            let g: f64 = cols[a].iter().zip(&cols[b]).map(|(u, v)| u * v).sum();
            gram[a * ncol + b] = g;
            gram[b * ncol + a] = g;
        }
    }
    let mut coef = solve_small(&gram, &rhs, ncol);
    if coef.is_none() {
        // Ridge retry (near-singular basis, e.g. duplicated frequencies).
        let tr: f64 = (0..ncol).map(|i| gram[i * ncol + i]).sum::<f64>() / ncol as f64;
        let ridge = if tr > 0.0 { tr * 1e-10 } else { 1e-12 };
        let mut g2 = gram.clone();
        for i in 0..ncol {
            g2[i * ncol + i] += ridge;
        }
        coef = solve_small(&g2, &rhs, ncol);
    }
    let Some(coef) = coef else {
        return (vec![0.0; ncol], f64::INFINITY);
    };
    let cr: f64 = coef.iter().zip(&rhs).map(|(c, r)| c * r).sum();
    let sse = (yy - cr).max(0.0);
    (coef, sse / m as f64)
}

fn gram_ls(x: &[f64], y: &[f64], comps: &[(f64, f64)], has_const: bool) -> (Vec<f64>, f64) {
    let b = build_basis(x, comps, has_const);
    ls_from_cols(&b.cols, y)
}

fn gram_mse(x: &[f64], y: &[f64], comps: &[(f64, f64)], has_const: bool) -> f64 {
    gram_ls(x, y, comps, has_const).1
}

/// Per-component contribution RMS: ||sum of coef*cols over the component||/sqrt(m).
fn contrib_scores(basis: &Basis, coef: &[f64], m: usize) -> Vec<f64> {
    basis
        .ranges
        .iter()
        .map(|&(s, e)| {
            let mut acc = 0.0f64;
            for i in 0..m {
                let mut v = 0.0f64;
                for j in s..e {
                    v += coef[j] * basis.cols[j][i];
                }
                acc += v * v;
            }
            (acc / m as f64).sqrt()
        })
        .collect()
}

// ------------------------------------------------------------------- ESPRIT

/// Median spacing if the grid is uniform within tol_frac of the median step.
fn uniform_step(x: &[f64], tol_frac: f64) -> Option<f64> {
    if x.len() < 2 {
        return None;
    }
    let mut diffs: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    if diffs.iter().any(|d| !d.is_finite() || *d <= 0.0) {
        return None;
    }
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let h = diffs[diffs.len() / 2];
    if diffs.iter().all(|d| (d - h).abs() <= tol_frac * h + 1e-12) {
        Some(h)
    } else {
        None
    }
}

fn block_mean(x: &[f64], y: &[f64], b: usize) -> (Vec<f64>, Vec<f64>) {
    let n = (x.len() / b) * b;
    let mut xb = vec![0.0; n / b];
    let mut yb = vec![0.0; n / b];
    for (k, chunk) in x[..n].chunks(b).enumerate() {
        xb[k] = chunk.iter().sum::<f64>() / b as f64;
    }
    for (k, chunk) in y[..n].chunks(b).enumerate() {
        yb[k] = chunk.iter().sum::<f64>() / b as f64;
    }
    (xb, yb)
}

/// Covariance-form ESPRIT poles: Hankel Gram C = H H^T (L<=48), top-`ord`
/// eigenvectors, shift-invariance LS, eigenvalues of Phi.
fn esprit_poles_cov(z: &[f64], ord: usize, l: usize) -> Vec<nalgebra::Complex<f64>> {
    let n = z.len();
    if n < l + 2 || l <= ord {
        return Vec::new();
    }
    let cols = n - l + 1;
    if cols <= ord {
        return Vec::new();
    }
    let mut hank = DMatrix::<f64>::zeros(l, cols);
    for i in 0..l {
        for j in 0..cols {
            hank[(i, j)] = z[i + j];
        }
    }
    let cov = &hank * hank.transpose();
    let eig = nalgebra::SymmetricEigen::new(cov);
    // Eigenvalues ascending; take the `ord` largest columns (order-free).
    let mut idx: Vec<usize> = (0..l).collect();
    idx.sort_by(|&a, &b| {
        eig.eigenvalues[b]
            .partial_cmp(&eig.eigenvalues[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut uk = DMatrix::<f64>::zeros(l, ord);
    for (c, &col) in idx.iter().take(ord).enumerate() {
        for r in 0..l {
            uk[(r, c)] = eig.eigenvectors[(r, col)];
        }
    }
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
    phi.complex_eigenvalues().iter().copied().collect()
}

/// Split poles into complex-pair components (lam, w) and real-pole
/// pure-decay lambdas. lam clamped at read time by callers.
fn poles_to_comps(poles: &[nalgebra::Complex<f64>], h: f64) -> (Vec<(f64, f64)>, Vec<f64>) {
    let mut complex = Vec::new();
    let mut real = Vec::new();
    for z in poles {
        if z.im > 1e-6 {
            let lam = -(z.norm().max(1e-300).ln()) / h;
            let w = z.im.atan2(z.re) / h;
            if w > 0.0 && w.is_finite() {
                complex.push((lam, w));
            }
        } else if z.im.abs() <= 1e-6 && z.re > 0.02 && z.re < 1.05 {
            let lam = if z.re >= 1.0 { 0.0 } else { -(z.re.ln()) / h };
            real.push(lam);
        }
    }
    (complex, real)
}

// ------------------------------------------------- envelope / zero crossings

/// Local maxima of |z| -> log-linear LS: ln|z| ~ ln a - b x. Returns (a, b).
fn envelope_fit(x: &[f64], z: &[f64]) -> Option<(f64, f64)> {
    let m = x.len();
    let zmax = z.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if !(zmax > 0.0) || m < 5 {
        return None;
    }
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for i in 1..m - 1 {
        let a = z[i].abs();
        if a >= z[i - 1].abs() && a >= z[i + 1].abs() && a > 0.08 * zmax {
            pts.push((x[i], a.ln()));
        }
    }
    if pts.len() < 3 {
        return None;
    }
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    let n = pts.len() as f64;
    for &(xi, yi) in &pts {
        sx += xi;
        sy += yi;
        sxx += xi * xi;
        sxy += xi * yi;
    }
    let den = n * sxx - sx * sx;
    if den.abs() < 1e-300 {
        return None;
    }
    let beta = (n * sxy - sx * sy) / den;
    let alpha = (sy - beta * sx) / n;
    Some((alpha.exp(), -beta))
}

/// Zero crossings of z (linear-interpolated) -> angular frequency pi/med_gap.
fn zerocross_w(x: &[f64], z: &[f64]) -> Option<f64> {
    let mut cross: Vec<f64> = Vec::new();
    for i in 1..x.len() {
        if z[i - 1] == 0.0 {
            cross.push(x[i - 1]);
        } else if z[i - 1] * z[i] < 0.0 {
            let t = z[i - 1] / (z[i - 1] - z[i]);
            cross.push(x[i - 1] + t * (x[i] - x[i - 1]));
        }
    }
    if cross.len() < 3 {
        return None;
    }
    let mut gaps: Vec<f64> = cross.windows(2).map(|w| w[1] - w[0]).filter(|g| *g > 0.0).collect();
    if gaps.len() < 2 {
        return None;
    }
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = gaps[gaps.len() / 2];
    if med > 0.0 {
        Some(std::f64::consts::PI / med)
    } else {
        None
    }
}

// --------------------------------------------------------- pattern refinement

/// Alternating coordinate pattern search over (lambda_i, omega_i), linear
/// coefficients re-solved (Gram) per trial. Bounded evals; deterministic.
/// Returns (comps, evals_used).
fn pattern_refine(
    x: &[f64],
    y: &[f64],
    comps_in: &[(f64, f64)],
    has_const: bool,
    w_max: f64,
) -> (Vec<(f64, f64)>, usize) {
    let mut comps: Vec<(f64, f64)> = comps_in.to_vec();
    let span = (x[x.len() - 1] - x[0]).abs().max(1e-12);
    let df = TWO_PI / span;
    let mut cur = gram_mse(x, y, &comps, has_const);
    let mut evals = 1usize;
    const MAX_EVALS: usize = 150;
    for round in 0..2 {
        let shrink = 0.4f64.powi(round as i32);
        for i in 0..comps.len() {
            for j in 0..2 {
                let init = (if j == 0 {
                    (0.3 * comps[i].0.abs()).max(1.0 / span)
                } else {
                    (0.03 * comps[i].1.abs()).max(0.5 * df)
                }) * shrink;
                let min_step = if j == 0 {
                    1e-5 * (1.0 + comps[i].0.abs())
                } else {
                    df * 1e-6
                };
                let mut step = init;
                let mut tries = 0usize;
                while tries < 24 && evals < MAX_EVALS && step > min_step {
                    let mut improved = false;
                    for sgn in [1.0f64, -1.0] {
                        if evals >= MAX_EVALS {
                            break;
                        }
                        let mut cand = comps.clone();
                        cand[i].0 = if j == 0 {
                            (cand[i].0 + sgn * step).clamp(0.0, 50.0)
                        } else {
                            cand[i].0
                        };
                        cand[i].1 = if j == 1 {
                            (cand[i].1 + sgn * step).clamp(0.0, w_max)
                        } else {
                            cand[i].1
                        };
                        if cand == comps {
                            continue;
                        }
                        let m = gram_mse(x, y, &cand, has_const);
                        evals += 1;
                        tries += 1;
                        if m < cur * (1.0 - 1e-12) {
                            comps = cand;
                            cur = m;
                            improved = true;
                            break;
                        }
                    }
                    if improved {
                        step = (step * 1.7).min(init * 10.0);
                    } else {
                        step *= 0.5;
                    }
                }
            }
        }
    }
    (comps, evals)
}

// ------------------------------------------------------------ the estimator

struct EstOut {
    comps: Vec<(f64, f64)>, // (lambda, omega), sorted by omega ascending
    coef: Vec<f64>,         // Gram LS layout for build_basis(comps, has_const)
    has_const: bool,
    mse: f64,               // raw-data MSE at (comps, coef)
    e0: f64,
    pattern_evals: usize,
    note: String,
}

/// Pad/truncate a component list to exactly k with farthest-frequency
/// fillers (lambda=0.2), sorted by omega.
fn pad_comps(comps: &[(f64, f64)], k: usize, df: f64) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = comps
        .iter()
        .map(|&(l, w)| (l.clamp(0.0, 50.0), w.max(0.0)))
        .collect();
    let fill_ws: Vec<f64> = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
        .iter()
        .map(|&t| t * df)
        .collect();
    while out.len() < k {
        let mut best_w = fill_ws[0];
        let mut best_d = f64::NEG_INFINITY;
        for &w in &fill_ws {
            let d = if out.is_empty() {
                w
            } else {
                out.iter().map(|&(_, ow)| (w - ow).abs()).fold(f64::INFINITY, f64::min)
            };
            if d > best_d {
                best_d = d;
                best_w = w;
            }
        }
        out.push((0.2, best_w));
    }
    // Dedupe near-identical frequencies (keep stronger/later), then truncate.
    out.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut ded: Vec<(f64, f64)> = Vec::new();
    for c in out {
        if let Some(last) = ded.last_mut() {
            if (c.1 - last.1).abs() < 0.25 * df {
                continue;
            }
        }
        ded.push(c);
    }
    while ded.len() < k {
        ded.push((0.2, df * (ded.len() as f64 + 1.0) * 3.0));
    }
    ded.truncate(k);
    ded
}

/// Structural estimate for a sum of k damped sinusoids (+ optional constant):
/// y ~ sum_i exp(-lam_i x) [P_i cos(w_i x) + Q_i sin(w_i x)] (+ const).
/// See header for the step-by-step recipe.
fn estimate_damped_sum(x: &[f64], y: &[f64], k: usize, has_const: bool) -> EstOut {
    let m = x.len();
    let span = (x[m - 1] - x[0]).abs().max(1e-12);
    let df = TWO_PI / span;
    let h_raw = uniform_step(x, 0.01).unwrap_or(if m > 1 { x[1] - x[0] } else { 1.0 });
    let w_max = std::f64::consts::PI / h_raw.max(1e-300);

    // (1) far-asymptote constant.
    let n_tail = (m / 10).max(1);
    let e0 = if has_const {
        y[m - n_tail..].iter().sum::<f64>() / n_tail as f64
    } else {
        0.0
    };
    let z: Vec<f64> = y.iter().map(|v| v - e0).collect();

    // Search series for pattern refinement: block-mean to ~120 pts.
    let (xs, ys) = if m >= 400 {
        let b = (m / 120).max(2);
        let (xb, yb) = block_mean(x, y, b);
        (xb, yb)
    } else if m > 176 {
        let s = (m / 176).max(1);
        (
            x.iter().step_by(s).copied().collect(),
            y.iter().step_by(s).copied().collect(),
        )
    } else {
        (x.to_vec(), y.to_vec())
    };

    let ord = 2 * k + has_const as usize;
    let mut cand_sets: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut complex_pool_best: Vec<(f64, f64)> = Vec::new();

    // (3) ESPRIT views.
    struct View {
        zz: Vec<f64>,
        h: f64,
        l: usize,
    }
    let mut views: Vec<View> = Vec::new();
    {
        let s0 = (m / 256).max(1);
        let zs: Vec<f64> = z.iter().step_by(s0).copied().collect();
        let hs = h_raw * s0 as f64;
        let l = (zs.len() / 2).min(32);
        views.push(View { zz: zs, h: hs, l });
    }
    if m >= 256 {
        let (xb, zb4) = block_mean(x, &z, 4);
        if let Some(h) = uniform_step(&xb, 0.05) {
            views.push(View { zz: zb4, h, l: 32.min(xb.len() / 2) });
        }
    }
    if m >= 512 {
        let (xb, zb8) = block_mean(x, &z, 8);
        if let Some(h) = uniform_step(&xb, 0.05) {
            views.push(View { zz: zb8, h, l: 32.min(xb.len() / 2) });
        }
    }

    for v in &views {
        if v.l <= ord + 1 || v.zz.len() < v.l + 2 {
            continue;
        }
        let poles = esprit_poles_cov(&v.zz, ord, v.l);
        let (mut ccomps, rcomps) = poles_to_comps(&poles, v.h);
        for c in ccomps.iter_mut() {
            c.0 = c.0.clamp(0.0, 50.0);
            c.1 = c.1.min(w_max);
        }
        if ccomps.is_empty() && rcomps.is_empty() {
            continue;
        }
        // Contribution-ranked pool on raw data.
        let mut pool: Vec<(f64, f64)> = ccomps.clone();
        for &lam in &rcomps {
            pool.push((lam.clamp(0.0, 50.0), 0.0));
        }
        let basis = build_basis(x, &pool, has_const);
        let (coef, _) = ls_from_cols(&basis.cols, y);
        let scores = contrib_scores(&basis, &coef, m);
        let mut order: Vec<usize> = (0..pool.len()).collect();
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
        let topk: Vec<(f64, f64)> = order.iter().take(k).map(|&i| pool[i]).collect();
        cand_sets.push(pad_comps(&topk, k, df));
        // best-real + top complex
        if k >= 2 && !rcomps.is_empty() {
            let best_real = rcomps
                .iter()
                .cloned()
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(0.2);
            let mut cx_sorted: Vec<(usize, f64)> = ccomps
                .iter()
                .enumerate()
                .map(|(i, _)| (i, scores[i]))
                .collect();
            cx_sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut set2 = vec![(best_real.clamp(0.0, 50.0), 0.0)];
            for &(i, _) in cx_sorted.iter().take(k - 1) {
                set2.push(pool[i]);
            }
            cand_sets.push(pad_comps(&set2, k, df));
        }
        if complex_pool_best.is_empty() && !ccomps.is_empty() {
            complex_pool_best = ccomps.clone();
        }
    }

    // Scanned pure-exp candidate (needs >=1 complex comp to pair with).
    if k >= 2 && !complex_pool_best.is_empty() {
        let mut cx: Vec<(f64, f64)> = complex_pool_best.clone();
        cx.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        cx.truncate(k - 1);
        let mut best: Option<(f64, f64)> = None; // (search mse, lam_e)
        for &lam_e in &[0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 2.0, 4.0, 8.0] {
            let mut set = vec![(lam_e, 0.0)];
            set.extend(cx.iter().copied());
            let set = pad_comps(&set, k, df);
            let mse = gram_mse(&xs, &ys, &set, has_const);
            if best.map(|(bm, _)| mse < bm).unwrap_or(true) {
                best = Some((mse, lam_e));
            }
        }
        if let Some((_, lam_e)) = best {
            let mut set = vec![(lam_e, 0.0)];
            set.extend(cx.iter().copied());
            cand_sets.push(pad_comps(&set, k, df));
        }
    }

    // (2) K=1 envelope + zero-crossing candidates.
    if k == 1 {
        let env = envelope_fit(x, &z);
        let wz = zerocross_w(x, &z);
        if let (Some((_, b_env)), Some(w_z)) = (env, wz) {
            cand_sets.push(vec![(b_env.clamp(0.0, 50.0), w_z.min(w_max))]);
        }
        if let Some((_, b_env)) = env {
            if let Some(cf) = complex_pool_best.first() {
                cand_sets.push(vec![(b_env.clamp(0.0, 50.0), cf.1)]);
            }
        }
        if let Some(w_z) = wz {
            if let Some(cf) = complex_pool_best.first() {
                cand_sets.push(vec![(cf.0.clamp(0.0, 50.0), w_z.min(w_max))]);
            }
        }
    }

    if cand_sets.is_empty() {
        cand_sets.push(pad_comps(&[], k, df));
    }

    // Pick the best candidate on raw data, then (4) pattern-refine.
    let mut best_set: Vec<(f64, f64)> = cand_sets[0].clone();
    let mut best_mse = gram_mse(x, y, &best_set, has_const);
    for s in &cand_sets[1..] {
        let mse = gram_mse(x, y, s, has_const);
        if mse < best_mse {
            best_mse = mse;
            best_set = s.clone();
        }
    }
    let (refined, evals) = pattern_refine(&xs, &ys, &best_set, has_const, w_max);
    let refined_padded = pad_comps(&refined, k, df);
    let refined_mse = gram_mse(x, y, &refined_padded, has_const);
    let comps = if refined_mse <= best_mse {
        refined_padded
    } else {
        best_set
    };
    let (coef, mse) = gram_ls(x, y, &comps, has_const);
    EstOut {
        comps,
        coef,
        has_const,
        mse,
        e0,
        pattern_evals: evals,
        note: format!("{} candidate sets, best raw MSE {:.6e}", cand_sets.len(), best_mse),
    }
}

/// Timed estimator: first result + median ms over reps.
fn timed_est<F: Fn() -> EstOut>(f: F, reps: usize) -> (EstOut, f64) {
    let first = f();
    let mut ts = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let _ = f();
        ts.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    (first, median(&ts))
}

// ---------------------------------------------------------- Muon data loader
// Mirrors bench/suites/fitbenchmarking.py semantics for the supported
// components (FlatBackground, ExpDecayOsc): _entries/_unquote/_split_args,
// fit_ranges filtering, stable x-sort, start defaults 0.0 for missing attrs.

#[derive(Clone)]
struct MuonProb {
    name: String,
    set: String,
    comps: Vec<String>, // component names in file order
    expr: String,
    params: Vec<String>,
    start: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    model: Model,
}

fn fb_entries(text: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for line in text.split('\n') {
        if line.contains('=') && !line.trim_start().starts_with('#') {
            if let Some((k, v)) = line.split_once('=') {
                out.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
    }
    out
}

fn fb_unquote(v: &str) -> String {
    let b = v.as_bytes();
    if b.len() >= 2 && (b[0] == b'\'' || b[0] == b'"') && b[b.len() - 1] == b[0] {
        v[1..v.len() - 1].to_string()
    } else {
        v.to_string()
    }
}

fn fb_split_args(comp: &str) -> Vec<(String, String)> {
    let mut parts: Vec<String> = Vec::new();
    let mut depth: i32 = 0;
    let mut cur = String::new();
    for ch in comp.chars() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(ch);
    }
    parts.push(cur);
    let mut out = Vec::new();
    for p in &parts {
        if !p.trim().is_empty() {
            if let Some((k, v)) = p.split_once('=') {
                out.push((k.trim().to_string(), v.trim().to_string()));
            }
        }
    }
    out
}

fn fb_scan_num(s: &[u8], mut i: usize) -> Option<(f64, usize)> {
    let start = i;
    if i < s.len() && (s[i] == b'-' || s[i] == b'+') {
        i += 1;
    }
    let mut digits = 0usize;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < s.len() && s[i] == b'.' {
        i += 1;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
        let mut j = i + 1;
        if j < s.len() && (s[j] == b'-' || s[j] == b'+') {
            j += 1;
        }
        let mut ed = 0usize;
        while j < s.len() && s[j].is_ascii_digit() {
            j += 1;
            ed += 1;
        }
        if ed > 0 {
            i = j;
        }
    }
    std::str::from_utf8(&s[start..i]).ok().and_then(|t| t.parse::<f64>().ok()).map(|v| (v, i))
}

fn fb_parse_fit_range(v: &str) -> Option<(f64, f64)> {
    let xi = v.find('x')?;
    let lb = v[xi..].find('[')? + xi;
    let b = v[lb..].as_bytes();
    let (lo, n1) = fb_scan_num(b, 1)?;
    let mut j = n1;
    while j < b.len() && (b[j] == b' ' || b[j] == b',') {
        j += 1;
    }
    let (hi, _) = fb_scan_num(b, j)?;
    Some((lo, hi))
}

const FB_COMP_PARAMS: &[(&str, &[&str])] = &[
    ("FlatBackground", &["A0"]),
    ("ExpDecayOsc", &["A", "Lambda", "Frequency", "Phi"]),
];

fn fb_comp_params(name: &str) -> Option<&'static [&'static str]> {
    FB_COMP_PARAMS.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

fn fb_comp_expr(name: &str, p: &dyn Fn(&str) -> String) -> String {
    match name {
        // fitbenchmarking.py:47-48 FlatBackground: A0
        "FlatBackground" => p("A0"),
        // fitbenchmarking.py:56-58 ExpDecayOsc (verbatim formula).
        "ExpDecayOsc" => format!(
            "{}*exp(-{}*x)*cos(2*pi*{}*x+{})",
            p("A"),
            p("Lambda"),
            p("Frequency"),
            p("Phi")
        ),
        _ => unreachable!("fb_comp_expr({name})"),
    }
}

fn fb_parse_problem(path: &Path, set_name: &str) -> Result<MuonProb, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {e}"))?;
    let ent = fb_entries(&text);
    let software = fb_unquote(ent.get("software").map(|s| s.as_str()).unwrap_or(""));
    if !software.to_lowercase().contains("mantid") {
        return Err(format!("software {}", ent.get("software").cloned().unwrap_or_default()));
    }
    if ent.contains_key("n_fits") || ent.get("input_file").map(|s| s.starts_with('[')).unwrap_or(false) {
        return Err("multi-fit".to_string());
    }
    let func = fb_unquote(ent.get("function").ok_or("no function=")?);
    let mut expr = String::from("0");
    let mut params: Vec<String> = Vec::new();
    let mut start: Vec<f64> = Vec::new();
    let mut comps: Vec<String> = Vec::new();
    for (i, comp) in func.split(';').filter(|c| !c.trim().is_empty()).enumerate() {
        let args = fb_split_args(comp);
        let get = |k: &str| args.iter().rev().find(|(a, _)| a == k).map(|(_, v)| v.clone());
        let name = get("name").ok_or("no name=")?;
        if args.iter().any(|(k, _)| k == "ties" || k == "constraints") {
            return Err("ties/constraints".to_string());
        }
        let pnames = fb_comp_params(&name).ok_or_else(|| format!("function {name}"))?;
        let mut given: HashMap<String, f64> = HashMap::new();
        for (k, v) in &args {
            if k != "name" {
                given.insert(k.clone(), v.parse().map_err(|_| format!("bad value {name} {k}={v}"))?);
            }
        }
        if given.keys().any(|k| !pnames.contains(&k.as_str())) {
            return Err(format!("{name} has attributes outside {pnames:?}"));
        }
        let prefix = format!("f{i}_");
        let p = |n: &str| format!("{prefix}{n}");
        for pn in pnames {
            params.push(p(pn));
            start.push(given.get(*pn).copied().unwrap_or(0.0));
        }
        let e = fb_comp_expr(&name, &p);
        if comps.is_empty() {
            expr = e;
        } else {
            expr = format!("{expr} + {e}");
        }
        comps.push(name);
    }
    let input_file = fb_unquote(ent.get("input_file").ok_or("no input_file=")?);
    let data_path = path.parent().ok_or("no parent")?.join("data_files").join(&input_file);
    let dtext = std::fs::read_to_string(&data_path).map_err(|e| format!("read data: {e}"))?;
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for line in dtext.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let toks: Vec<&str> = s.split_whitespace().collect();
        let vals: Vec<f64> = toks.iter().filter_map(|t| t.parse::<f64>().ok()).collect();
        if vals.len() == toks.len() && vals.len() >= 2 {
            x.push(vals[0]);
            y.push(vals[1]);
        }
    }
    if x.is_empty() {
        return Err("no numeric data rows".to_string());
    }
    if let Some(fr) = ent.get("fit_ranges") {
        let (lo, hi) = fb_parse_fit_range(fr).ok_or("bad fit_ranges")?;
        let keep: Vec<usize> = (0..x.len()).filter(|&i| x[i] >= lo && x[i] <= hi).collect();
        x = keep.iter().map(|&i| x[i]).collect();
        y = keep.iter().map(|&i| y[i]).collect();
    }
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal));
    let x: Vec<f64> = idx.iter().map(|&i| x[i]).collect();
    let y: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
    let model = compile(&expr, &["x".to_string()], Some(&params))
        .map_err(|e| format!("compile: {e}"))?;
    let name = ent
        .get("name")
        .map(|v| fb_unquote(v))
        .unwrap_or_else(|| path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    Ok(MuonProb {
        name,
        set: set_name.to_string(),
        comps,
        expr,
        params,
        start,
        x,
        y,
        model,
    })
}

fn fb_collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut ents: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    ents.sort();
    for p in ents {
        if p.is_dir() {
            fb_collect(&p, out);
        } else if p.extension().map(|e| e == "txt").unwrap_or(false) {
            out.push(p);
        }
    }
}

/// Load all Muon problems the suite can load (ExpDecayOsc/FlatBackground
/// only in this bin). Returns (loaded, skipped "(file: reason)").
fn load_muon(root: &Path) -> (Vec<MuonProb>, Vec<String>) {
    let set_dir = root.join("Muon");
    let mut files = Vec::new();
    fb_collect(&set_dir, &mut files);
    files.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
    let mut probs = Vec::new();
    let mut skipped = Vec::new();
    let mut n_problem_files = 0usize;
    for f in &files {
        if f.components().any(|c| c.as_os_str() == "data_files") {
            continue;
        }
        let head = std::fs::read_to_string(f)
            .map(|t| t.chars().take(200).collect::<String>())
            .unwrap_or_default();
        if !head.contains("FitBenchmark Problem") {
            continue;
        }
        n_problem_files += 1;
        let rel = f.strip_prefix(root).unwrap_or(f).display().to_string();
        match fb_parse_problem(f, "Muon") {
            Ok(p) => probs.push(p),
            Err(e) => skipped.push(format!("{rel}: {e}")),
        }
    }
    println!(
        "Muon scan: {} problem files, {} loadable (ExpDecayOsc/FlatBackground), {} skipped",
        n_problem_files,
        probs.len(),
        skipped.len()
    );
    for s in &skipped {
        println!("  skipped: {s}");
    }
    (probs, skipped)
}

fn find_data_root() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(d) = std::env::var("EXPDECAYOSC_DIR") {
        cands.push(PathBuf::from(d));
    }
    cands.push(PathBuf::from("data/external/fitbenchmarking/examples/benchmark_problems"));
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        // bench/trigexplore/fitbench -> repo root is ../../..
        let base = PathBuf::from(m);
        cands.push(base.join("../../../data/external/fitbenchmarking/examples/benchmark_problems"));
    }
    cands.into_iter().find(|d| d.join("Muon").exists())
}

// ----------------------------------------------------------------- fit arms

struct ArmRec {
    med_wall: f64,    // median fit wall (estimator excluded)
    total_wall: f64,  // med_wall + est_ms (est_ms=0 for base)
    steps: usize,
    nfev: usize,
    loss: f64,
    status: String,
    params: Vec<f64>,
    hist_t: Vec<f64>,
    hist_loss: Vec<f64>,
}

fn init_loss(model: &Model, x: &[f64], y: &[f64], p0: &[f64]) -> f64 {
    let mut prob = Problem::new(model, vec![x.to_vec()], y.to_vec(), None).unwrap();
    let mut buf = vec![0.0; prob.m];
    let sse = prob.residual(p0, &mut buf);
    prob.loss(sse)
}

fn run_arm(
    model: &Model,
    x: &[f64],
    y: &[f64],
    p0: &[f64],
    budget_ms: f64,
    reps: usize,
    est_ms: f64,
) -> ArmRec {
    let opts = FitOptions { budget_ms, record_history: true, ..Default::default() };
    let mut timed: Vec<(f64, FitResult)> = Vec::new();
    for _ in 0..reps {
        let data = Data {
            x: vec![x.to_vec()],
            y: y.to_vec(),
            w: None,
            p0: Some(p0.to_vec()),
        };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    timed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
    let med_wall = median(&walls);
    walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (_w, r) = &timed[timed.len() / 2];
    ArmRec {
        med_wall,
        total_wall: med_wall + est_ms,
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        status: r.status.to_string(),
        params: r.params.clone(),
        hist_t: r.history_ms.clone(),
        hist_loss: r.history_loss.clone(),
    }
}

/// Time-to-target from the (compressed) improvement history; None if missed.
fn time_to_target(rec: &ArmRec, thr_loss: f64, est_ms: f64) -> Option<f64> {
    for (i, &l) in rec.hist_loss.iter().enumerate() {
        if l <= thr_loss {
            return Some(est_ms + rec.hist_t.get(i).copied().unwrap_or(0.0));
        }
    }
    if rec.loss <= thr_loss {
        // History may miss the final point if it equals an earlier best; use wall.
        return Some(rec.total_wall);
    }
    None
}

fn fmt_opt(v: Option<f64>, unit: &str) -> String {
    match v {
        Some(t) => format!("{t:.3}{unit}"),
        None => format!("miss{unit}"),
    }
}

// ------------------------------------------------------------ Muon mapping

/// Map (comps, coef) from estimate_damped_sum onto the Muon model layout:
/// FlatBackground -> const coef; ExpDecayOsc slots (file order) get the
/// components sorted by omega ascending. Pure-exp comp (w~0): F=0, Phi=0,
/// A = single-basis coefficient.
fn muon_p0(prob: &MuonProb, est: &EstOut) -> Vec<f64> {
    let k_exp = prob.comps.iter().filter(|c| *c == "ExpDecayOsc").count();
    let has_flat = prob.comps.iter().any(|c| *c == "FlatBackground");
    let mut comps_sorted: Vec<(f64, f64)> = est.comps.clone();
    comps_sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    // Rebuild coef layout for the sorted comps to read amplitudes correctly.
    let (coef, _) = gram_ls(&prob.x, &prob.y, &comps_sorted, est.has_const);
    let basis = build_basis(&prob.x, &comps_sorted, est.has_const);
    let const_coef = if est.has_const && has_flat { coef[0] } else if has_flat { est.e0 } else { 0.0 };
    // Pad missing oscillators with zeros (should not happen: est pads to k).
    let span = (prob.x[prob.x.len() - 1] - prob.x[0]).abs();
    let mut osc_params: Vec<(f64, f64, f64, f64)> = Vec::new(); // A, Lam, F, Phi
    for (idx, &(lam, w)) in comps_sorted.iter().enumerate() {
        let (s, _e) = basis.ranges[idx];
        // Same pure-exp criterion as build_basis: snap to F=0, Phi=0 with
        // A = the exp-basis coefficient (avoids the degenerate huge-A,
        // Phi~pi/2 representation that makes LM crawl in a flat valley).
        if w.abs() * span < 0.02 {
            osc_params.push((coef[s], lam, 0.0, 0.0));
        } else {
            let p_cos = coef[s];
            let q_sin = coef[s + 1];
            osc_params.push((p_cos.hypot(q_sin), lam, w / TWO_PI, (-q_sin).atan2(p_cos)));
        }
    }
    while osc_params.len() < k_exp {
        osc_params.push((0.0, 0.2, 0.0, 0.0));
    }
    let mut out = Vec::new();
    let mut oi = 0usize;
    for c in &prob.comps {
        match c.as_str() {
            "FlatBackground" => out.push(const_coef),
            "ExpDecayOsc" => {
                let (a, lam, f, phi) = osc_params[oi];
                oi += 1;
                out.extend([a, lam, f, phi]);
            }
            _ => unreachable!(),
        }
    }
    out
}

// --------------------------------------------------------------- secondary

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
}

/// Gate-synthetic damped case (workload.py:66-76 form; smallbench.rs draws):
/// x=linspace(0.05,2,m), truth U[0.3,1.7]^4, near=truth*U[0.87,1.13] (the
/// suite given start), far=truth*U[0.4,1.6] (shapes.py-style extra arm).
struct DampedCase {
    id: String,
    x: Vec<f64>,
    y: Vec<f64>,
    truth: Vec<f64>,
    near: Vec<f64>,
    far: Vec<f64>,
}

fn make_damped_case(m: usize, seed_idx: u64) -> DampedCase {
    let state = 0x2545_F491_4F6C_DD1Du64
        ^ ((57_013u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (m as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (seed_idx + 1).wrapping_mul(0x1656_667B_19E3_7793);
    let mut rng = Rng(state.max(1));
    let truth: Vec<f64> = (0..4).map(|_| rng.range(0.3, 1.7)).collect();
    let near: Vec<f64> = truth.iter().map(|&t| t * rng.range(0.87, 1.13)).collect();
    let far: Vec<f64> = truth.iter().map(|&t| t * rng.range(0.4, 1.6)).collect();
    let x = linspace(m, 0.05, 2.0);
    let (a, b, c, d) = (truth[0], truth[1], truth[2], truth[3]);
    let y: Vec<f64> = x.iter().map(|&xi| a * (-b * xi).exp() * (c * xi).sin() + d).collect();
    DampedCase {
        id: format!("damped m={m} seed={seed_idx}"),
        x,
        y,
        truth,
        near,
        far,
    }
}

fn damped_orbit_err(est: &[f64], truth: &[f64]) -> f64 {
    if est.len() != 4 || est.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let cands = [truth.to_vec(), vec![-truth[0], truth[1], -truth[2], truth[3]]];
    cands
        .iter()
        .map(|cand| {
            est.iter()
                .zip(cand)
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(f64::INFINITY, f64::min)
}

/// Project K=1 general damped-sum estimate onto a*exp(-b x)sin(c x)+d:
/// sin-basis coefficient = a (cos coefficient is ~0 for this suite form).
fn damped_struct_p0(x: &[f64], y: &[f64]) -> (Vec<f64>, EstOut) {
    let est = estimate_damped_sum(x, y, 1, true);
    // coef layout: [const, cos, sin] for w>0 (or [const, exp] in the
    // pure-exp regime w*span<0.02, where coef[1] is the exp coefficient).
    let span = (x[x.len() - 1] - x[0]).abs();
    let (a_s, b_s, c_s, d_s) = if est.comps[0].1.abs() * span < 0.02 {
        (est.coef[1], est.comps[0].0, est.comps[0].1.max(0.05), est.coef[0])
    } else {
        (est.coef[2], est.comps[0].0, est.comps[0].1, est.coef[0])
    };
    (vec![a_s, b_s, c_s, d_s], est)
}

// am_carrier ESPRIT lever copied from shapesprof.rs (esprit_freqs/am_esprit_start).
fn sin_amps_am(x: &[f64], y: &[f64], freqs: &[f64]) -> Vec<f64> {
    let m = x.len();
    let mut a = DMatrix::<f64>::zeros(m, freqs.len().max(1));
    for (j, &w) in freqs.iter().enumerate() {
        for i in 0..m {
            a[(i, j)] = (w * x[i]).sin();
        }
    }
    solve_ls_eps(&a, y, 1e-13)
}

fn esprit_freqs_am(x: &[f64], y: &[f64], k: usize) -> Vec<f64> {
    const W_LO: f64 = 0.2;
    const W_HI: f64 = 90.0;
    let m = y.len();
    let ord = 2 * k;
    let h = if m > 1 { x[1] - x[0] } else { 1.0 };
    let fill_freqs = |have: &[f64]| -> Vec<f64> {
        let mut out = have.to_vec();
        let cand: Vec<f64> = (0..60).map(|i| W_LO + (W_HI - W_LO) * i as f64 / 59.0).collect();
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
        return fill_freqs(&[]);
    }
    let l = m / 2;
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
        None => return fill_freqs(&[]),
    };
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
    for z in &eig {
        let ang = z.im.atan2(z.re);
        let f = ang / h;
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && (W_LO..W_HI + 0.5).contains(&f) {
            freqs.push(f);
        }
    }
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if freqs.len() > k {
        freqs.truncate(k);
    }
    fill_freqs(&freqs)
}

fn am_esprit_start(x: &[f64], y: &[f64]) -> Vec<f64> {
    let freqs = esprit_freqs_am(x, y, 3);
    let amps = sin_amps_am(x, y, &freqs);
    let mut pairs: Vec<(f64, f64)> = amps.into_iter().zip(freqs).collect();
    pairs.sort_by(|p, q| p.1.partial_cmp(&q.1).unwrap());
    if pairs.len() < 3 {
        return vec![1.0, 0.4, 7.0, 41.0];
    }
    let ci = (0..pairs.len())
        .max_by(|&i, &j| pairs[i].0.abs().partial_cmp(&pairs[j].0.abs()).unwrap())
        .unwrap();
    let (a_est, d_est) = pairs[ci];
    let others: Vec<(f64, f64)> = pairs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != ci)
        .map(|(_, p)| *p)
        .collect();
    let c_est = others.iter().map(|p| (p.1 - d_est).abs()).sum::<f64>() / others.len() as f64;
    let b_est = if a_est.abs() > 1e-12 {
        others.iter().map(|p| p.0).sum::<f64>() / a_est
    } else {
        0.4
    };
    vec![a_est, b_est, c_est.max(0.05), d_est]
}

fn am_orbit_err(est: &[f64], truth: &[f64]) -> f64 {
    if est.len() != 4 || est.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let cands = [
        truth.to_vec(),
        vec![truth[0], truth[1], -truth[2], truth[3]],
        vec![-truth[0], truth[1], truth[2], -truth[3]],
        vec![-truth[0], truth[1], -truth[2], -truth[3]],
    ];
    cands
        .iter()
        .map(|cand| {
            est.iter()
                .zip(cand)
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(f64::INFINITY, f64::min)
}

// Exact frontier am_carrier far cases (shapesfrontier.rs:234-242):
// (id suffix, truth[a,b,c,d], far p0, gate target_loss).
const AM_CASES: &[(&str, [f64; 4], [f64; 4], f64)] = &[
    ("0", [0.921427987216327, 0.44881737688359813, 7.725938513779017, 48.111350633693355], [1.4704455420022633, 0.705858059680568, 8.000794614136769, 74.38508905942746], 5.159534656684014e-17),
    ("1", [0.942462179042577, 0.4559990918519498, 7.377630841966939, 44.55988427189049], [1.337379034589295, 0.282764214556356, 4.721324479518495, 56.18163076942767], 5.379126042294236e-17),
    ("2", [1.100051956131035, 0.46436817197881075, 6.369112133453238, 33.719539019137656], [1.0867938435100537, 0.6668599456114636, 4.183010622285867, 50.76151480532615], 7.044798932321617e-17),
    ("3", [1.0267383844072189, 0.3822981737283364, 7.228595310060101, 45.657734641821996], [1.195507182230596, 0.21833054241441976, 8.472365081086318, 24.653282614504285], 6.219641377996105e-17),
    ("4", [0.9214099012079647, 0.3250556321918347, 6.96500454744612, 38.07020864232958], [0.5267576391463467, 0.34252963416929005, 9.081479456852788, 53.1524690170194], 4.695315721116034e-17),
    ("5", [0.9888388452452576, 0.43377158734779525, 7.9333176956434865, 43.835383381376296], [0.8642585011771506, 0.6684729197108157, 5.161816417863076, 46.021273927836745], 5.907861014216066e-17),
    ("6", [1.196487242677688, 0.4190071297249053, 6.1849500262989086, 48.547131281160965], [1.6543069666704724, 0.2781985272189896, 8.558887398200795, 21.52605141841053], 7.764405428889894e-17),
    ("7", [1.1716629271675159, 0.3267509642856022, 8.227911563163577, 34.00853692363654], [1.3419891698694866, 0.3729586822569423, 8.792650482061672, 39.376127627174384], 7.820455116188827e-17),
    ("8", [1.1872429612981172, 0.4792811596251147, 7.057388258608352, 34.305530238343465], [0.6145721577409665, 0.3947615868787276, 6.083555714476049, 54.74868972972893], 8.703623236574261e-17),
];

// --------------------------------------------------------------------- main

struct CaseAgg {
    label: String,
    walls: Vec<f64>,
    steps: Vec<f64>,
    losses: Vec<f64>,
    succ: usize,
    n: usize,
}

impl CaseAgg {
    fn print(&self) {
        println!(
            "  {:<28} medwall {:9.3} ms  medsteps {:>6.0}  medloss {:11.3e}  succ {}/{}",
            self.label,
            median(&self.walls),
            median(&self.steps),
            median(&self.losses),
            self.succ,
            self.n
        );
    }
}

fn main() {
    println!("== expdecayosc: structural start for damped-sinusoid / ExpDecayOsc fits ==");
    println!("protocol: budget {BUDGET_MS:.0} ms, {REPS} reps/arm, median wall (median-wall rep for steps/nfev/loss/history); structural wall includes estimator time");
    println!();

    // ---------------- primary: Muon ExpDecayOsc ----------------
    let mut primary_speedup_wall: Option<f64> = None;
    let mut primary_ttt: [Option<f64>; 2] = [None, None];
    let mut primary_succ_base: [bool; 2] = [false, false];
    let mut primary_succ_struct: [bool; 2] = [false, false];
    let mut primary_est_ms = f64::NAN;
    let mut primary_base_wall = f64::NAN;
    let mut primary_struct_wall = f64::NAN;
    let mut n_primary = 0usize;

    let root = find_data_root();
    match &root {
        None => {
            eprintln!(
                "BLOCKER: FitBenchmarking data not found. Restore with:\n  uv run --no-sync python -m bench.prepare fitbenchmarking\nor set EXPDECAYOSC_DIR=<.../benchmark_problems>."
            );
            std::process::exit(2);
        }
        Some(root) => {
            println!("data root: {}", root.display());
            let (probs, _skipped) = load_muon(root);
            println!("primary class: ExpDecayOsc fits, {} loadable Muon case(s)\n", probs.len());
            for prob in &probs {
                n_primary += 1;
                let m = prob.x.len();
                let denom = (prob.y.iter().map(|v| v * v).sum::<f64>() / m as f64).max(1e-12);
                let l0 = init_loss(&prob.model, &prob.x, &prob.y, &prob.start);
                // Loose gate-workload target (context): workload.py _suite
                // fallback R=0.8*L0 with 1e-8 slack, in Rust loss units.
                let loose_target = {
                    let r_norm = 0.8 * (l0 / denom);
                    let slack = 1e-8 * r_norm.abs().max(1e-8);
                    (r_norm + slack) * denom
                };
                println!(
                    "-- PRIMARY [{}] {} m={} p={} comps={}",
                    prob.set,
                    prob.name,
                    m,
                    prob.params.len(),
                    prob.comps.join("+")
                );
                println!("   expr: {}", prob.expr);
                println!("   params: {:?}", prob.params);
                println!("   given_start: {}", fmt_params(&prob.start));
                println!(
                    "   denom(mean y^2)={:.6e}  L0(given)={:.6e} (norm {:.4})  loose gate target(0.8L0)={:.6e}",
                    denom,
                    l0,
                    l0 / denom,
                    loose_target
                );

                let k_exp = prob.comps.iter().filter(|c| *c == "ExpDecayOsc").count();
                let has_flat = prob.comps.iter().any(|c| *c == "FlatBackground");
                let (est, est_ms) = timed_est(
                    || estimate_damped_sum(&prob.x, &prob.y, k_exp, has_flat),
                    EST_REPS,
                );
                let mut struct_p0 = muon_p0(prob, &est);
                let mut struct_init = init_loss(&prob.model, &prob.x, &prob.y, &struct_p0);
                if struct_init > l0 {
                    println!(
                        "   GUARD: struct init loss {:.6e} > given {:.6e}; falling back to given start",
                        struct_init, l0
                    );
                    struct_p0 = prob.start.clone();
                    struct_init = l0;
                }
                println!(
                    "   estimator: e0(tail10%)={:.6} comps(lam,F)={} rawMSE={:.6e} pattern_evals={} [{}]",
                    est.e0,
                    est.comps
                        .iter()
                        .map(|&(l, w)| format!("({:.4},{:.4})", l, w / TWO_PI))
                        .collect::<Vec<_>>()
                        .join(" "),
                    est.mse,
                    est.pattern_evals,
                    est.note
                );
                println!("   estimator median-of-{EST_REPS} time: {:.3} ms", est_ms);
                println!("   struct_start: {}", fmt_params(&struct_p0));
                println!(
                    "   init loss: given={:.6e}  struct={:.6e}  ratio(struct/given)={:.3e}",
                    l0,
                    struct_init,
                    struct_init / l0.max(1e-300)
                );

                let base = run_arm(&prob.model, &prob.x, &prob.y, &prob.start, BUDGET_MS, REPS, 0.0);
                let strukt = run_arm(&prob.model, &prob.x, &prob.y, &struct_p0, BUDGET_MS, REPS, est_ms);
                // Long diagnostic for R_best (not part of the 25 ms A/B).
                let long = run_arm(&prob.model, &prob.x, &prob.y, &prob.start, 500.0, 1, 0.0);
                let r_best = base.loss.min(strukt.loss).min(long.loss);
                let r_norm = r_best / denom;
                println!(
                    "   long500ms given: wall {:.3} ms steps {} loss {:.6e} status {} (R_best norm {:.6e})",
                    long.med_wall, long.steps, long.loss, long.status, r_norm
                );
                println!("   ARM  base(given):  medwall {:8.3} ms steps {:>4} nfev {:>5} loss {:12.6e} status {}", base.med_wall, base.steps, base.nfev, base.loss, base.status);
                println!("   ARM  struct(+est): medwall {:8.3} ms (fit {:.3} + est {:.3}) steps {:>4} nfev {:>5} loss {:12.6e} status {}", strukt.total_wall, strukt.med_wall, est_ms, strukt.steps, strukt.nfev, strukt.loss, strukt.status);
                println!("   base params:   {}", fmt_params(&base.params));
                println!("   struct params: {}", fmt_params(&strukt.params));
                for (ti, &t) in REL_TARGETS.iter().enumerate() {
                    // scoring.py relative: L_norm - R_norm <= t*max(R_norm, floor)
                    let tol_norm = t * r_norm.max(REL_FLOOR);
                    let thr_loss = (r_norm + tol_norm) * denom;
                    let sb = base.loss <= thr_loss && base.params.iter().all(|v| v.is_finite());
                    let ss = strukt.loss <= thr_loss && strukt.params.iter().all(|v| v.is_finite());
                    primary_succ_base[ti] = sb;
                    primary_succ_struct[ti] = ss;
                    let tb = time_to_target(&base, thr_loss, 0.0);
                    let ts = time_to_target(&strukt, thr_loss, est_ms);
                    if ti == 1 {
                        primary_ttt[0] = tb;
                        primary_ttt[1] = ts;
                        primary_speedup_wall = Some(base.med_wall / strukt.total_wall.max(1e-12));
                        primary_est_ms = est_ms;
                        primary_base_wall = base.med_wall;
                        primary_struct_wall = strukt.total_wall;
                    }
                    println!(
                        "   rel@{:.0e}: thr={:.6e} base {} (ttt {}) struct {} (ttt {}) | loose(0.8L0) base {} struct {}",
                        t,
                        thr_loss,
                        if sb { "Y" } else { "N" },
                        fmt_opt(tb, " ms"),
                        if ss { "Y" } else { "N" },
                        fmt_opt(ts, " ms"),
                        if base.loss <= loose_target { "Y" } else { "N" },
                        if strukt.loss <= loose_target { "Y" } else { "N" }
                    );
                }
                println!();
            }
        }
    }

    // ---------------- secondary: gate-synthetic damped ----------------
    println!("== SECONDARY damped (gate-synthetic a*exp(-b*x)*sin(c*x)+d) ==");
    println!("24 cases (8 gate sizes x 3 seeds); success = loss<=1e-16 AND orbit param err<=1e-4");
    let damped_model = compile("a*exp(-b*x)*sin(c*x)+d", &["x".to_string()], None).unwrap();
    let sizes = [20usize, 42, 96, 128, 210, 512, 1024, 2000];
    let mut agg_near = CaseAgg { label: "damped given-near".into(), walls: vec![], steps: vec![], losses: vec![], succ: 0, n: 0 };
    let mut agg_far = CaseAgg { label: "damped given-far".into(), walls: vec![], steps: vec![], losses: vec![], succ: 0, n: 0 };
    let mut agg_struct = CaseAgg { label: "damped structural".into(), walls: vec![], steps: vec![], losses: vec![], succ: 0, n: 0 };
    let mut struct_init_ratios: Vec<f64> = Vec::new();
    let mut damp_est_ms: Vec<f64> = Vec::new();
    let mut damp_guard = 0usize;
    for &mm in &sizes {
        for seed_idx in 0..3u64 {
            let case = make_damped_case(mm, seed_idx);
            let mut est_ts: Vec<f64> = Vec::new();
            let mut sp0: Vec<f64> = Vec::new();
            for rep in 0..11 {
                let t0 = Instant::now();
                let (p, _e) = damped_struct_p0(&case.x, &case.y);
                if rep == 0 {
                    sp0 = p;
                }
                est_ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let est_ms = median(&est_ts);
            damp_est_ms.push(est_ms);
            let init_g = init_loss(&damped_model, &case.x, &case.y, &case.near);
            let init_s = init_loss(&damped_model, &case.x, &case.y, &sp0);
            struct_init_ratios.push(init_s / init_g.max(1e-300));
            if init_s > init_g {
                // Loss guard: estimator start worse than given -> given.
                sp0 = case.near.clone();
                damp_guard += 1;
            }

            let rn = run_arm(&damped_model, &case.x, &case.y, &case.near, BUDGET_MS, REPS, 0.0);
            let rf = run_arm(&damped_model, &case.x, &case.y, &case.far, BUDGET_MS, REPS, 0.0);
            let rs = run_arm(&damped_model, &case.x, &case.y, &sp0, BUDGET_MS, REPS, est_ms);
            let sn = rn.loss <= 1e-16 && damped_orbit_err(&rn.params, &case.truth) <= 1e-4;
            let sf = rf.loss <= 1e-16 && damped_orbit_err(&rf.params, &case.truth) <= 1e-4;
            let ss = rs.loss <= 1e-16 && damped_orbit_err(&rs.params, &case.truth) <= 1e-4;
            agg_near.walls.push(rn.total_wall);
            agg_near.steps.push(rn.steps as f64);
            agg_near.losses.push(rn.loss);
            agg_near.succ += sn as usize;
            agg_near.n += 1;
            agg_far.walls.push(rf.total_wall);
            agg_far.steps.push(rf.steps as f64);
            agg_far.losses.push(rf.loss);
            agg_far.succ += sf as usize;
            agg_far.n += 1;
            agg_struct.walls.push(rs.total_wall);
            agg_struct.steps.push(rs.steps as f64);
            agg_struct.losses.push(rs.loss);
            agg_struct.succ += ss as usize;
            agg_struct.n += 1;
            println!(
                "  {} near: wall {:7.3} st {:>4} loss {:.2e} {} | far: wall {:7.3} st {:>4} loss {:.2e} {} | struct: wall {:7.3} (est {:.3}) st {:>4} loss {:.2e} {}",
                case.id,
                rn.total_wall,
                rn.steps,
                rn.loss,
                if sn { "Y" } else { "N" },
                rf.total_wall,
                rf.steps,
                rf.loss,
                if sf { "Y" } else { "N" },
                rs.total_wall,
                est_ms,
                rs.steps,
                rs.loss,
                if ss { "Y" } else { "N" }
            );
        }
    }
    agg_near.print();
    agg_far.print();
    agg_struct.print();
    println!("  damped loss-guard triggered on {damp_guard}/24 cases (struct init worse than near -> near used)");
    println!(
        "  damped estimator median {:.3} ms (range {:.3}..{:.3}); median init-loss ratio struct/near {:.3e}",
        median(&damp_est_ms),
        damp_est_ms.iter().cloned().fold(f64::INFINITY, f64::min),
        damp_est_ms.iter().cloned().fold(0.0f64, f64::max),
        median(&struct_init_ratios)
    );
    println!();

    // ---------------- secondary: am_carrier frontier far ----------------
    println!("== SECONDARY am_carrier (shapes frontier far cases, ESPRIT sideband lever) ==");
    println!("{} cases; success = loss<=gate target AND orbit param err<=1e-4", AM_CASES.len());
    let am_model = compile("a*(1+b*cos(c*x))*sin(d*x)", &["x".to_string()], None).unwrap();
    let am_x = linspace(128, 0.01, 1.0);
    let mut agg_am_far = CaseAgg { label: "am_carrier given-far".into(), walls: vec![], steps: vec![], losses: vec![], succ: 0, n: 0 };
    let mut agg_am_struct = CaseAgg { label: "am_carrier structural".into(), walls: vec![], steps: vec![], losses: vec![], succ: 0, n: 0 };
    let mut am_est_ms: Vec<f64> = Vec::new();
    let mut am_init_ratios: Vec<f64> = Vec::new();
    let mut am_guard = 0usize;
    for &(id, truth, far, target) in AM_CASES {
        let (a, b, c, d) = (truth[0], truth[1], truth[2], truth[3]);
        let y: Vec<f64> = am_x.iter().map(|&xi| a * (1.0 + b * (c * xi).cos()) * (d * xi).sin()).collect();
        let mut est_ts = Vec::new();
        let mut sp0 = am_esprit_start(&am_x, &y);
        for rep in 0..11 {
            let t0 = Instant::now();
            let r = am_esprit_start(&am_x, &y);
            if rep == 0 {
                sp0 = r;
            }
            est_ts.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let est_ms = median(&est_ts);
        am_est_ms.push(est_ms);
        let init_g = init_loss(&am_model, &am_x, &y, &far);
        let init_s = init_loss(&am_model, &am_x, &y, &sp0);
        am_init_ratios.push(init_s / init_g.max(1e-300));
        if init_s > init_g {
            sp0 = far.to_vec();
            am_guard += 1;
        }
        let rf = run_arm(&am_model, &am_x, &y, &far, BUDGET_MS, REPS, 0.0);
        let rs = run_arm(&am_model, &am_x, &y, &sp0, BUDGET_MS, REPS, est_ms);
        let sf = rf.loss <= target && am_orbit_err(&rf.params, &truth) <= 1e-4;
        let ss = rs.loss <= target && am_orbit_err(&rs.params, &truth) <= 1e-4;
        agg_am_far.walls.push(rf.total_wall);
        agg_am_far.steps.push(rf.steps as f64);
        agg_am_far.losses.push(rf.loss);
        agg_am_far.succ += sf as usize;
        agg_am_far.n += 1;
        agg_am_struct.walls.push(rs.total_wall);
        agg_am_struct.steps.push(rs.steps as f64);
        agg_am_struct.losses.push(rs.loss);
        agg_am_struct.succ += ss as usize;
        agg_am_struct.n += 1;
        println!(
            "  am_carrier/{id}/far far: wall {:7.3} st {:>4} loss {:.2e} {} | struct: wall {:7.3} (est {:.3}) st {:>4} loss {:.2e} {}",
            rf.total_wall,
            rf.steps,
            rf.loss,
            if sf { "Y" } else { "N" },
            rs.total_wall,
            est_ms,
            rs.steps,
            rs.loss,
            if ss { "Y" } else { "N" }
        );
    }
    agg_am_far.print();
    agg_am_struct.print();
    println!("  am_carrier loss-guard triggered on {am_guard}/9 cases");
    println!(
        "  am_carrier ESPRIT estimator median {:.3} ms; median init-loss ratio struct/far {:.3e}",
        median(&am_est_ms),
        median(&am_init_ratios)
    );
    println!();

    // ---------------- verdict ----------------
    println!("== VERDICT vs 2x ==");
    if n_primary > 0 {
        let ttt_txt = match (primary_ttt[0], primary_ttt[1]) {
            (Some(tb), Some(ts)) if ts > 0.0 => format!("{:.2}x time-to-rel@1e-8 (base {} vs struct {} ms)", tb / ts, tb, ts),
            _ => "n/a time-to-rel@1e-8 (a miss)".to_string(),
        };
        let wall_sp = primary_speedup_wall.unwrap_or(f64::NAN);
        let ceiling = primary_base_wall / primary_est_ms.max(1e-12);
        let pass = wall_sp >= 2.0
            && primary_succ_struct[1] >= primary_succ_base[1];
        println!(
            "primary class ExpDecayOsc (n={n_primary} loadable Muon case(s)): wall speedup {:.2}x (base {:.3} ms vs struct {:.3} ms incl est {:.3} ms); fit-free ceiling base/est = {:.2}x; {ttt_txt}",
            wall_sp, primary_base_wall, primary_struct_wall, primary_est_ms, ceiling
        );
        println!(
            "  rel@1e-8 success: base {} struct {} | rel@1e-3: base {} struct {}",
            if primary_succ_base[1] { "Y" } else { "N" },
            if primary_succ_struct[1] { "Y" } else { "N" },
            if primary_succ_base[0] { "Y" } else { "N" },
            if primary_succ_struct[0] { "Y" } else { "N" }
        );
        println!(
            "  PRIMARY 2x: {} (criterion: speedup>=2x AND no rel@1e-8 success lost; n=1 class — single available case)",
            if pass { "PASS" } else { "NO" }
        );
    } else {
        println!("primary class ExpDecayOsc: NO loadable Muon case (see scan counts above)");
    }
    let damp_sp_near = median(&agg_near.walls) / median(&agg_struct.walls).max(1e-12);
    let damp_sp_far = median(&agg_far.walls) / median(&agg_struct.walls).max(1e-12);
    println!(
        "secondary damped: medwall near {:.3} ms succ {}/{} | far {:.3} ms succ {}/{} | struct {:.3} ms succ {}/{} | speedup vs near {:.2}x, vs far {:.2}x",
        median(&agg_near.walls),
        agg_near.succ,
        agg_near.n,
        median(&agg_far.walls),
        agg_far.succ,
        agg_far.n,
        median(&agg_struct.walls),
        agg_struct.succ,
        agg_struct.n,
        damp_sp_near,
        damp_sp_far
    );
    let am_sp = median(&agg_am_far.walls) / median(&agg_am_struct.walls).max(1e-12);
    println!(
        "secondary am_carrier: medwall far {:.3} ms succ {}/{} | struct {:.3} ms succ {}/{} | speedup {:.2}x (rescue lever; class verdict in success counts)",
        median(&agg_am_far.walls),
        agg_am_far.succ,
        agg_am_far.n,
        median(&agg_am_struct.walls),
        agg_am_struct.succ,
        agg_am_struct.n,
        am_sp
    );
    println!("\nDONE expdecayosc");
}
