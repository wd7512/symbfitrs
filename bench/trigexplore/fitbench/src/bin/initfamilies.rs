//! Structural (closed-form / tiny-LS) initialisation for the remaining
//! linearisable model shapes: exp mixtures (+ constant), power, rational.
//! Round-3 follow-up extending the two confirmed structural-init results
//! (ESPRIT/Prony spectral starts in `spectral.rs`; NE-Cholesky linearisation
//! init for tanh models in `tanhinit.rs`, 3.0x pooled at p>=32) to these
//! families. Question: can a data-only start land close enough that LM
//! needs far fewer steps, at an init cost << one fit?
//!
//! Estimators (all deterministic; fixed grids; no RNG in any estimator):
//! - EXP  y = sum_i a_i exp(-b_i x) + c, K=2 (p=5) / K=3 (p=7):
//!   c0 = median of the last max(5, m/20) y values (far-asymptote estimate);
//!   Prony on y-c (algorithm copied from `spectral.rs::estimate_exp_prony`,
//!   applied to a uniform subsample of <=256 points so conditioning/cost are
//!   m-independent); joint linear LS for (a_i, c) on the full data at the
//!   Prony rates; 2 rounds (round 2 re-subtracts the refined c and re-runs
//!   Prony); best round by full-data MSE wins; near-duplicate rates nudged
//!   apart by 1% for a nonsingular start.
//! - POWER y = a*x^b + c*x + d (p=4), x>0:
//!   init (c,d) from the linear LS y ~ c*x+d; then 2 rounds of
//!   [log-log LS: regress log(y-c*x-d) on log(x) over points with
//!   y-c*x-d>0 (closed form) -> (a,b); joint linear LS for (a,c,d) at that b
//!   on the full data]. Fallback (no valid log-log round): [range(y),1,0,min y].
//! - RATIONAL y = a/(1+b*x^2) + c*x + d (p=4):
//!   1-D search over b: 61-point fixed log grid on [0.01,100], inner linear
//!   LS for (a,c,d) at each b via 3x3 normal equations (Gram sums in one
//!   pass; SSE = Syy - sol.rhs), golden-section on log b in the winning grid
//!   bracket, then 2 joint-refinement rounds (golden re-search on shrinking
//!   brackets around the incumbent, inner LS re-solved throughout). The
//!   search runs on a uniform subsample of <=256 points (init cost must not
//!   grow with m); the final (a,c,d) solve is on the full data.
//!
//! Protocol: shapes above (power/rational are the p=4 shapes; exp +c shapes
//! are p=5/p=7); m in {128,512,2000}; 10 seeds (401..=410); budgets 5 ms and
//! 25 ms; 15 reps/seed (env INITFAMILIES_REPS overrides; per-seed record =
//! median-wall rep). Strategies: `given` = far start (independent draw from
//! the truth-generating box, fit wall only); `struct` = structural start
//! (wall = fit + measured init cost); `adapt` = structural iff its pre-LM
//! (analytic MSE) loss < loss(given), else given (wall = chosen fit + init +
//! guard-loss cost; the chosen fit is bit-identical to the corresponding
//! given/struct fit, so it is reused, not re-run). `near` (truth + 5% box
//! perturbation, oracle) is reported pre-fit only, as a quality reference.
//! Init cost = mean of 50 timed estimator runs. Gate success: solver
//! loss <= 1e-16 AND status in {converged,stalled} AND parameter error
//! <= 1e-4 (best-permutation over exp components + |dc|; ordered max|dtheta|
//! for power/rational).
//!
//! 2x criterion (class definition): per (family, m) pooled across K for exp
//! (20 cases) / 10 cases (power, rational) at each budget -- pooling across
//! m would mix trivial sub-0.1 ms fits at m=128 with the m=2000 fits where
//! an init could plausibly pay. Time-to-gate speedup = median per-case
//! total-wall ratio (given/struct) over cases where BOTH gate at that
//! budget (paired); the gate-success median ratio is also shown. Fit-free
//! ceiling = pooled given median wall / median structural init cost (the
//! speedup if the structural fit were free). A class clears the 2x bar only
//! if the paired speedup >= 2x with structural gate count >= given.
//!
//! No src/ edits; public symbfitrs API only; generators copied from
//! fitbench main.rs / spectral.rs conventions.

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::{compile, Data, FitOptions, Model};

// ---------------------------------------------------------------- generators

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

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Exp2,
    Exp3,
    Power,
    Rational,
}

impl Kind {
    fn label(&self) -> &'static str {
        match self {
            Kind::Exp2 => "exp K=2 p=5",
            Kind::Exp3 => "exp K=3 p=7",
            Kind::Power => "power p=4",
            Kind::Rational => "rational p=4",
        }
    }
    fn family(&self) -> &'static str {
        match self {
            Kind::Exp2 | Kind::Exp3 => "exp",
            Kind::Power => "power",
            Kind::Rational => "rational",
        }
    }
    fn k(&self) -> usize {
        match self {
            Kind::Exp2 => 2,
            Kind::Exp3 => 3,
            Kind::Power | Kind::Rational => 0,
        }
    }
    fn expr_names(&self) -> (String, Vec<String>) {
        match self {
            Kind::Exp2 | Kind::Exp3 => {
                let k = self.k();
                let mut names = Vec::new();
                let mut terms = Vec::new();
                for i in 0..k {
                    names.push(format!("a{i}"));
                    names.push(format!("b{i}"));
                    terms.push(format!("a{i}*exp(-b{i}*x)"));
                }
                names.push("c".to_string());
                (format!("{}+c", terms.join("+")), names)
            }
            Kind::Power => (
                "a*x^b+c*x+d".to_string(),
                ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect(),
            ),
            Kind::Rational => (
                "a/(1+b*x^2)+c*x+d".to_string(),
                ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect(),
            ),
        }
    }
}

struct Case {
    kind: Kind,
    x: Vec<f64>,
    y: Vec<f64>,
    given: Vec<f64>,
    near: Vec<f64>,
    tt: Vec<f64>,
    structural: Vec<f64>,
    init_ms: f64,
    guard_ms: f64,
    loss_given: f64,
    loss_struct: f64,
}

fn make_case(kind: Kind, m: usize, seed: u64) -> Case {
    let mut rng = Rng(seed);
    let (x, tt, given, near): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) = match kind {
        Kind::Exp2 | Kind::Exp3 => {
            let k = kind.k();
            let x = linspace(m, 0.0, 5.0);
            let mut tt = Vec::new();
            for i in 0..k {
                let a = rng.range(0.5, 1.5);
                let b = (0.4f64.ln() + (6.0f64.ln() - 0.4f64.ln()) * (i as f64 + rng.next()) / k as f64).exp();
                tt.push(a);
                tt.push(b);
            }
            tt.push(rng.range(-1.0, 1.0));
            let mut given = Vec::new();
            for _ in 0..k {
                given.push(rng.range(0.5, 1.5));
                given.push(rng.range(0.4, 6.0));
            }
            given.push(rng.range(-1.0, 1.0));
            let near: Vec<f64> = tt
                .iter()
                .enumerate()
                .map(|(j, &t)| {
                    let w = if j == 2 * k {
                        2.0
                    } else if j % 2 == 0 {
                        1.0
                    } else {
                        5.6
                    };
                    t + 0.05 * w * rng.normal()
                })
                .collect();
            (x, tt, given, near)
        }
        Kind::Power => {
            let x = linspace(m, 0.05, 3.0);
            let tt = vec![
                rng.range(0.5, 2.0),
                rng.range(0.3, 2.0),
                rng.range(-0.4, 0.4),
                rng.range(-0.5, 1.0),
            ];
            let given = vec![
                rng.range(0.5, 2.0),
                rng.range(0.3, 2.0),
                rng.range(-0.4, 0.4),
                rng.range(-0.5, 1.0),
            ];
            let widths = [1.5, 1.7, 0.8, 1.5];
            let near: Vec<f64> = tt
                .iter()
                .zip(&widths)
                .map(|(&t, &w)| t + 0.05 * w * rng.normal())
                .collect();
            (x, tt, given, near)
        }
        Kind::Rational => {
            let x = linspace(m, 0.0, 3.0);
            let draw = |rng: &mut Rng| {
                let a = if rng.next() < 0.5 { -1.0 } else { 1.0 } * rng.range(0.5, 2.0);
                let b = rng.range(0.2f64.ln(), 5.0f64.ln()).exp();
                vec![a, b, rng.range(-0.5, 0.5), rng.range(-0.5, 1.0)]
            };
            let tt = draw(&mut rng);
            let given = draw(&mut rng);
            let widths = [1.5, 4.8, 1.0, 1.5];
            let near: Vec<f64> = tt
                .iter()
                .zip(&widths)
                .map(|(&t, &w)| t + 0.05 * w * rng.normal())
                .collect();
            (x, tt, given, near)
        }
    };
    let y: Vec<f64> = x.iter().map(|&xi| model_value(kind, &tt, xi)).collect();
    Case {
        kind,
        x,
        y,
        given,
        near,
        tt,
        structural: Vec::new(),
        init_ms: 0.0,
        guard_ms: 0.0,
        loss_given: f64::INFINITY,
        loss_struct: f64::INFINITY,
    }
}

fn model_value(kind: Kind, th: &[f64], xi: f64) -> f64 {
    match kind {
        Kind::Exp2 | Kind::Exp3 => {
            let k = kind.k();
            (0..k).map(|i| th[2 * i] * (-th[2 * i + 1] * xi).exp()).sum::<f64>() + th[2 * k]
        }
        Kind::Power => th[0] * xi.powf(th[1]) + th[2] * xi + th[3],
        Kind::Rational => th[0] / (1.0 + th[1] * xi * xi) + th[2] * xi + th[3],
    }
}

fn loss_of(kind: Kind, x: &[f64], y: &[f64], th: &[f64]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            let r = model_value(kind, th, xi) - yi;
            r * r
        })
        .sum::<f64>()
        / x.len() as f64
}

/// Bottleneck assignment error over exp components + |dc| (copied idea from spectral.rs).
fn best_match_err(est: &[(f64, f64)], tru: &[(f64, f64)], extra: f64) -> f64 {
    if est.is_empty() || tru.is_empty() {
        return extra;
    }
    fn rec(i: usize, small: &[(f64, f64)], large: &[(f64, f64)], used: &mut [bool], cur: f64, best: &mut f64) {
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
    let (small, large) = if est.len() <= tru.len() { (est, tru) } else { (tru, est) };
    let mut best = f64::INFINITY;
    rec(0, small, large, &mut vec![false; large.len()], 0.0, &mut best);
    best.max(extra)
}

fn param_err(kind: Kind, est: &[f64], tt: &[f64]) -> f64 {
    match kind {
        Kind::Exp2 | Kind::Exp3 => {
            let k = kind.k();
            let comps = |th: &[f64]| -> Vec<(f64, f64)> {
                (0..k).map(|i| (th[2 * i], th[2 * i + 1])).collect()
            };
            best_match_err(&comps(est), &comps(tt), (est[2 * k] - tt[2 * k]).abs())
        }
        _ => est.iter().zip(tt).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max),
    }
}

// ------------------------------------------------------------------- helpers

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Least squares via SVD (copied from spectral.rs), truncated at eps_rel*smax.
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

/// Normal-equations (Gram + Cholesky) LS for tiny column counts; None if the
/// Gram is not positive definite or the solution is non-finite.
fn ls_gram(cols: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = cols.len();
    let m = b.len();
    let mut gram = DMatrix::<f64>::zeros(n, n);
    let mut rhs = DVector::<f64>::zeros(n);
    for j in 0..n {
        rhs[j] = cols[j].iter().zip(b).map(|(&u, &v)| u * v).sum();
        for k in j..n {
            let s: f64 = cols[j].iter().zip(&cols[k]).map(|(&u, &v)| u * v).sum();
            gram[(j, k)] = s;
            gram[(k, j)] = s;
        }
    }
    let _ = m;
    let chol = nalgebra::Cholesky::new(gram)?;
    let sol = chol.solve(&rhs);
    if sol.iter().all(|v| v.is_finite()) {
        Some(sol.iter().copied().collect())
    } else {
        None
    }
}

fn ls_gram_or_svd(cols: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    if let Some(sol) = ls_gram(cols, b) {
        return sol;
    }
    let m = b.len();
    let n = cols.len();
    let a = DMatrix::<f64>::from_fn(m, n, |i, j| cols[j][i]);
    solve_ls(&a, b)
}

/// Golden-section minimisation on [lo, hi].
fn golden_min<F: Fn(f64) -> f64>(f: &F, lo: f64, hi: f64, iters: usize) -> f64 {
    let gr = (5.0f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (lo, hi);
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..iters {
        if fc > fd {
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

fn mse_of(resid: &[f64]) -> f64 {
    resid.iter().map(|r| r * r).sum::<f64>() / resid.len() as f64
}

// ------------------------------------------------- exp: Prony (copied core)

/// exp/Prony amplitude solve on the given grid for candidate rates.
/// (Copied from spectral.rs::exp_amps.)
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

/// (exp) Prony on one (uniform) sequence: order-K Hankel recurrence LS,
/// companion eigenvalues = roots r_i, rates = -ln(r_i)/h. Strides {1,2,4,8}
/// chosen by residual. (Copied from spectral.rs::estimate_exp_prony, returning
/// bare components instead of its Est struct.)
fn estimate_exp_prony_seq(x: &[f64], y: &[f64], k: usize) -> Vec<(f64, f64)> {
    let mut best: Option<(f64, Vec<(f64, f64)>)> = None;

    for &stride in &[1usize, 2, 4, 8] {
        let seq: Vec<f64> = y.iter().step_by(stride).copied().collect();
        let n = seq.len();
        if n < 2 * k || n - k < k {
            continue;
        }
        if stride >= x.len() {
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
            Some((bm, _)) => resid_mse < *bm * 0.999,
        };
        if replace {
            best = Some((resid_mse, comps));
        }
    }

    match best {
        Some((_, comps)) => comps,
        None => {
            let rates: Vec<f64> = (0..k)
                .map(|i| (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + 0.5) / k as f64).exp())
                .collect();
            let (amps, _) = exp_amps(x, y, &rates);
            amps.into_iter().zip(rates).collect()
        }
    }
}

fn subsample_uniform(x: &[f64], y: &[f64], target: usize) -> (Vec<f64>, Vec<f64>) {
    let m = x.len();
    if m <= target {
        return (x.to_vec(), y.to_vec());
    }
    let stride = m.div_ceil(target);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut i = 0;
    while i < m {
        xs.push(x[i]);
        ys.push(y[i]);
        i += stride;
    }
    (xs, ys)
}

/// EXP structural start: tail-asymptote c, Prony on y-c, joint (a,c) LS,
/// one refinement round with the refined c; best round by full-data MSE.
fn estimate_exp(x: &[f64], y: &[f64], k: usize) -> Vec<f64> {
    let m = x.len();
    let tail_len = (m / 20).max(5).min(m);
    let mut c_cur = median(&y[m - tail_len..]);
    if !c_cur.is_finite() {
        c_cur = 0.0;
    }
    let ones = vec![1.0f64; m];
    let mut best: Option<(f64, Vec<f64>)> = None;
    for _round in 0..2 {
        let z: Vec<f64> = y.iter().map(|&v| v - c_cur).collect();
        let (xs, zs) = subsample_uniform(x, &z, 256);
        let comps = estimate_exp_prony_seq(&xs, &zs, k);
        let mut rates: Vec<f64> = comps.iter().map(|&(_, b)| b).collect();
        rates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for i in 1..rates.len() {
            if rates[i] <= rates[i - 1] * 1.001 {
                rates[i] = rates[i - 1] * 1.01 + 1e-9;
            }
        }
        let mut cols: Vec<Vec<f64>> = rates
            .iter()
            .map(|&b| x.iter().map(|&xi| (-b * xi).exp()).collect())
            .collect();
        cols.push(ones.clone());
        let sol = ls_gram_or_svd(&cols, y);
        if sol.len() != k + 1 || sol.iter().any(|v| !v.is_finite()) {
            break;
        }
        let mut params = Vec::new();
        for i in 0..k {
            params.push(sol[i]);
            params.push(rates[i]);
        }
        params.push(sol[k]);
        let l = loss_of(if k == 2 { Kind::Exp2 } else { Kind::Exp3 }, x, y, &params);
        if best.as_ref().is_none_or(|(bl, _)| l < *bl) {
            best = Some((l, params));
        }
        c_cur = sol[k];
    }
    match best {
        Some((_, p)) => p,
        None => {
            // deterministic fallback: log-spaced rates + joint LS
            let rates: Vec<f64> = (0..k)
                .map(|i| (0.4f64.ln() + (6.0f64.ln() - 0.4f64.ln()) * (i as f64 + 0.5) / k as f64).exp())
                .collect();
            let mut cols: Vec<Vec<f64>> = rates
                .iter()
                .map(|&b| x.iter().map(|&xi| (-b * xi).exp()).collect())
                .collect();
            cols.push(ones);
            let sol = ls_gram_or_svd(&cols, y);
            let mut params = Vec::new();
            for i in 0..k {
                params.push(sol[i]);
                params.push(rates[i]);
            }
            params.push(sol[k]);
            params
        }
    }
}

// ------------------------------------------------------------- power start

fn estimate_power(x: &[f64], y: &[f64]) -> Vec<f64> {
    let m = x.len();
    let ones = vec![1.0f64; m];
    let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let fallback = vec![(ymax - ymin).abs().max(1e-6), 1.0, 0.0, ymin];

    // initial linear part (c, d) from y ~ c*x + d
    let lin = ls_gram_or_svd(&[x.to_vec(), ones.clone()], y);
    let (mut c, mut d) = if lin.len() == 2 && lin.iter().all(|v| v.is_finite()) {
        (lin[0], lin[1])
    } else {
        (0.0, ymin)
    };
    let (mut a, mut b) = (fallback[0], 1.0f64);
    let mut success = false;

    let min_pts = (m / 10).max(20);
    for _round in 0..2 {
        // log-log LS on the positive part: log(y-cx-d) ~ log(a) + b*log(x), closed form
        let (mut sx, mut sz, mut sxx, mut sxz, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
        for i in 0..m {
            let z = y[i] - c * x[i] - d;
            if z > 0.0 && x[i] > 0.0 && z.is_finite() {
                let lx = x[i].ln();
                let lz = z.ln();
                sx += lx;
                sz += lz;
                sxx += lx * lx;
                sxz += lx * lz;
                cnt += 1;
            }
        }
        if cnt < min_pts {
            break;
        }
        let n = cnt as f64;
        let mx = sx / n;
        let mz = sz / n;
        let var = sxx / n - mx * mx;
        if !(var > 0.0) {
            break;
        }
        let cov = sxz / n - mx * mz;
        let b_new = (cov / var).clamp(-3.0, 4.0);
        let intercept = mz - b_new * mx;
        let a_new = intercept.exp();
        if !a_new.is_finite() || a_new <= 0.0 {
            break;
        }
        // joint linear LS for (a, c, d) at b_new on the full data
        let powcol: Vec<f64> = x.iter().map(|&xi| xi.powf(b_new)).collect();
        let sol = ls_gram_or_svd(&[powcol, x.to_vec(), ones.clone()], y);
        if sol.len() == 3 && sol.iter().all(|v| v.is_finite()) {
            c = sol[1];
            d = sol[2];
            a = if sol[0] > 0.0 { sol[0] } else { a_new };
        } else {
            a = a_new;
        }
        b = b_new;
        success = true;
    }
    if !success {
        return fallback;
    }
    let out = vec![a, b, c, d];
    if out.iter().all(|v| v.is_finite()) && a > 0.0 {
        out
    } else {
        fallback
    }
}

// ---------------------------------------------------------- rational start

struct RatPre {
    m: f64,
    sxx: f64,
    sx1: f64,
    syy: f64,
    sxy: f64,
    sy: f64,
}

/// Inner linear LS for (a, c, d) at fixed b via the 3x3 Gram; returns
/// (SSE, [a, c, d]). SSE = Syy - sol.rhs for the normal-equation solution.
fn rat_solve_sse(b: f64, x: &[f64], y: &[f64], pre: &RatPre) -> (f64, [f64; 3]) {
    let (mut spp, mut spx, mut sp, mut spy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..x.len() {
        let phi = 1.0 / (1.0 + b * x[i] * x[i]);
        spp += phi * phi;
        spx += phi * x[i];
        sp += phi;
        spy += phi * y[i];
    }
    let gram = DMatrix::<f64>::from_fn(3, 3, |i, j| match (i, j) {
        (0, 0) => spp,
        (0, 1) | (1, 0) => spx,
        (0, 2) | (2, 0) => sp,
        (1, 1) => pre.sxx,
        (1, 2) | (2, 1) => pre.sx1,
        _ => pre.m,
    });
    let rhs = DVector::from_vec(vec![spy, pre.sxy, pre.sy]);
    let sol = match nalgebra::Cholesky::new(gram) {
        Some(ch) => ch.solve(&rhs),
        None => return (f64::INFINITY, [0.0; 3]),
    };
    if sol.iter().any(|v| !v.is_finite()) {
        return (f64::INFINITY, [0.0; 3]);
    }
    let sse = (pre.syy - sol.iter().zip(rhs.iter()).map(|(&s, &r)| s * r).sum::<f64>()).max(0.0);
    (sse, [sol[0], sol[1], sol[2]])
}

fn estimate_rational(x: &[f64], y: &[f64]) -> Vec<f64> {
    let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mk_pre = |xs: &[f64], ys: &[f64]| RatPre {
        m: xs.len() as f64,
        sxx: xs.iter().map(|&v| v * v).sum(),
        sx1: xs.iter().sum(),
        syy: ys.iter().map(|&v| v * v).sum(),
        sxy: xs.iter().zip(ys).map(|(&u, &v)| u * v).sum(),
        sy: ys.iter().sum(),
    };
    // search on a <=256-point subsample (cost independent of m); final solve full
    let (xs, ys) = subsample_uniform(x, y, 256);
    let pre = mk_pre(&xs, &ys);
    let f = |lb: f64| rat_solve_sse(lb.exp(), &xs, &ys, &pre).0;

    // fixed 61-point log grid on [0.01, 100]
    let n_grid = 61usize;
    let lo = 0.01f64.ln();
    let hi = 100.0f64.ln();
    let step = (hi - lo) / (n_grid - 1) as f64;
    let grid: Vec<f64> = (0..n_grid).map(|i| lo + step * i as f64).collect();
    let mut best_i = 0usize;
    let mut best_v = f64::INFINITY;
    for (i, &lb) in grid.iter().enumerate() {
        let v = f(lb);
        if v < best_v {
            best_v = v;
            best_i = i;
        }
    }
    let blo = if best_i == 0 { grid[0] - step } else { grid[best_i - 1] };
    let bhi = if best_i == n_grid - 1 { grid[n_grid - 1] + step } else { grid[best_i + 1] };
    let mut lb_cur = golden_min(&f, blo, bhi, 45);
    // 2 joint-refinement rounds: shrinking golden brackets, inner LS re-solved
    for &w in &[step, step * 0.25] {
        lb_cur = golden_min(&f, lb_cur - w, lb_cur + w, 40);
    }
    let b = lb_cur.exp();
    let pre_full = mk_pre(x, y);
    let (_, sol) = rat_solve_sse(b, x, y, &pre_full);
    let out = vec![sol[0], b, sol[1], sol[2]];
    if out.iter().all(|v| v.is_finite()) && b > 0.0 {
        out
    } else {
        vec![(ymax - ymin).abs().max(1e-6), 1.0, 0.0, ymin]
    }
}

fn estimate(kind: Kind, x: &[f64], y: &[f64]) -> Vec<f64> {
    match kind {
        Kind::Exp2 | Kind::Exp3 => estimate_exp(x, y, kind.k()),
        Kind::Power => estimate_power(x, y),
        Kind::Rational => estimate_rational(x, y),
    }
}

/// Time an estimator: first run is the result; mean ms/run over the next 50.
fn timed_est<F: Fn() -> Vec<f64>>(f: F) -> (Vec<f64>, f64) {
    let first = f();
    let reps = 50usize;
    let t0 = Instant::now();
    for _ in 0..reps {
        let _ = f();
    }
    (first, t0.elapsed().as_secs_f64() * 1e3 / reps as f64)
}

// --------------------------------------------------------------------- fits

#[derive(Clone)]
struct Rec {
    total_ms: f64, // fit wall + init/guard where applicable
    fit_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    perr: f64,
    gate: bool,
}

fn run_fit_med(
    model: &Model,
    case: &Case,
    start: &[f64],
    budget_ms: f64,
    reps: usize,
    extra_ms: f64,
) -> Rec {
    let opts = FitOptions { budget_ms, ..Default::default() };
    let mut timed: Vec<(f64, symbfitrs::FitResult)> = Vec::new();
    for _ in 0..reps {
        let data = Data {
            x: vec![case.x.clone()],
            y: case.y.clone(),
            w: None,
            p0: Some(start.to_vec()),
        };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    let med_wall = median(&timed.iter().map(|t| t.0).collect::<Vec<_>>());
    let (fw, r) = timed
        .iter()
        .find(|t| (t.0 - med_wall).abs() < 1e-12)
        .unwrap_or(&timed[timed.len() / 2])
        .clone();
    let perr = param_err(case.kind, &r.params, &case.tt);
    let gate = r.loss <= 1e-16
        && (r.status == "converged" || r.status == "stalled")
        && perr <= 1e-4;
    Rec {
        total_ms: fw + extra_ms,
        fit_ms: fw,
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        perr,
        gate,
    }
}

struct Cell {
    recs: Vec<Rec>,
}

impl Cell {
    fn med_total(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.total_ms).collect::<Vec<_>>())
    }
    fn med_fit(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.fit_ms).collect::<Vec<_>>())
    }
    fn succ(&self) -> usize {
        self.recs.iter().filter(|r| r.gate).count()
    }
    fn med_total_succ(&self) -> Option<f64> {
        let v: Vec<f64> = self.recs.iter().filter(|r| r.gate).map(|r| r.total_ms).collect();
        if v.len() >= 3 {
            Some(median(&v))
        } else {
            None
        }
    }
    fn print(&self, shape: &str, m: usize, budget: f64, label: &str) {
        println!(
            "  {:<15} m={:<5} B={:>3.0}ms {:<7} medwall(tot) {:9.3} medfit {:9.3} medsteps {:>6.0} mednfev {:>6.0} medloss {:10.2e} medperr {:8.1e} gate {}/{}",
            shape,
            m,
            budget,
            label,
            self.med_total(),
            self.med_fit(),
            median(&self.recs.iter().map(|r| r.steps as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.nfev as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.loss).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.perr).collect::<Vec<_>>()),
            self.succ(),
            self.recs.len()
        );
    }
}

// ---------------------------------------------------------------------- main

fn main() {
    let reps: usize = std::env::var("INITFAMILIES_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(15);
    let seeds: Vec<u64> = (401..=410).collect();
    let ms = [128usize, 512, 2000];
    let kinds = [Kind::Exp2, Kind::Exp3, Kind::Power, Kind::Rational];
    let budgets = [5.0f64, 25.0];

    println!("== structural-init families: exp(+c) / power / rational ==");
    println!(
        "shapes exp K=2 p=5, exp K=3 p=7, power p=4, rational p=4; m in {{128,512,2000}}; 10 seeds (401..=410); budgets 5/25 ms solver; {reps} reps/seed (record = median-wall rep)"
    );
    println!("strategies: given=far box draw (fit only); struct=closed-form start (fit+init); adapt=struct iff pre-LM loss(struct)<loss(given) else given (chosen fit + init + guard). near=oracle 5% perturbation, pre-fit reference only.");
    println!("gate: loss<=1e-16 & status in {{converged,stalled}} & param_err<=1e-4 (exp: best-permutation + |dc|; else ordered max|dtheta|). Estimators deterministic (fixed grids, no RNG).\n");

    // pooled per (family, m): (family, m, budget, strategy) -> recs (identical case order)
    let mut pooled: std::collections::HashMap<(String, usize, u64, String), Vec<Rec>> = std::collections::HashMap::new();
    let mut pooled_init: std::collections::HashMap<(String, usize), Vec<f64>> = std::collections::HashMap::new();

    for &kind in &kinds {
        let (expr, names) = kind.expr_names();
        let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
        for &m in &ms {
            // ---- build cases + structural starts ----
            let mut cases: Vec<Case> = Vec::new();
            for &seed in &seeds {
                let mut c = make_case(kind, m, seed);
                let (st, ims) = timed_est(|| estimate(kind, &c.x, &c.y));
                c.structural = st;
                c.init_ms = ims;
                c.loss_given = loss_of(kind, &c.x, &c.y, &c.given);
                c.loss_struct = loss_of(kind, &c.x, &c.y, &c.structural);
                // guard cost: both pre-LM losses, mean over 100 evaluations
                let t0 = Instant::now();
                for _ in 0..100 {
                    let _ = loss_of(kind, &c.x, &c.y, &c.given);
                    let _ = loss_of(kind, &c.x, &c.y, &c.structural);
                }
                c.guard_ms = t0.elapsed().as_secs_f64() * 1e3 / 100.0;
                pooled_init
                    .entry((kind.family().to_string(), m))
                    .or_default()
                    .push(ims);
                cases.push(c);
            }

            // ---- pre-fit quality ----
            let lg: Vec<f64> = cases.iter().map(|c| c.loss_given).collect();
            let ls: Vec<f64> = cases.iter().map(|c| c.loss_struct).collect();
            let ln: Vec<f64> = cases
                .iter()
                .map(|c| loss_of(kind, &c.x, &c.y, &c.near))
                .collect();
            let eg: Vec<f64> = cases.iter().map(|c| param_err(kind, &c.given, &c.tt)).collect();
            let es: Vec<f64> = cases
                .iter()
                .map(|c| param_err(kind, &c.structural, &c.tt))
                .collect();
            let en: Vec<f64> = cases.iter().map(|c| param_err(kind, &c.near, &c.tt)).collect();
            let picks = cases.iter().filter(|c| c.loss_struct < c.loss_given).count();
            let init_med = median(&cases.iter().map(|c| c.init_ms).collect::<Vec<_>>());
            let guard_med = median(&cases.iter().map(|c| c.guard_ms).collect::<Vec<_>>());
            println!("--- {} m={} pre-fit (10 seeds) ---", kind.label(), m);
            println!(
                "  med initloss: given {:.3e} near(ref) {:.3e} struct {:.3e} | med param_err: given {:.2e} near {:.2e} struct {:.2e} | adapt picks struct {picks}/10 | init med {:.4} ms (max {:.4}) guard med {:.4} ms",
                median(&lg),
                median(&ln),
                median(&ls),
                median(&eg),
                median(&en),
                median(&es),
                init_med,
                cases.iter().map(|c| c.init_ms).fold(0.0f64, f64::max),
                guard_med
            );

            // ---- fits per budget ----
            for &budget in &budgets {
                let mut rec_given: Vec<Rec> = Vec::new();
                let mut rec_struct: Vec<Rec> = Vec::new();
                let mut rec_adapt: Vec<Rec> = Vec::new();
                for c in &cases {
                    let rg = run_fit_med(&model, c, &c.given.clone(), budget, reps, 0.0);
                    let rs = run_fit_med(&model, c, &c.structural.clone(), budget, reps, c.init_ms);
                    let pick_struct = c.loss_struct < c.loss_given;
                    let chosen = if pick_struct { &rs } else { &rg };
                    let mut ra = chosen.clone();
                    ra.total_ms = chosen.fit_ms + c.init_ms + c.guard_ms;
                    rec_given.push(rg);
                    rec_struct.push(rs);
                    rec_adapt.push(ra);
                }
                for (label, recs) in [
                    ("given", &rec_given),
                    ("struct", &rec_struct),
                    ("adapt", &rec_adapt),
                ] {
                    let cell = Cell { recs: recs.clone() };
                    cell.print(kind.label(), m, budget, label);
                    pooled
                        .entry((kind.family().to_string(), m, budget as u64, label.to_string()))
                        .or_default()
                        .extend(recs.iter().cloned());
                }
            }
            println!();
        }
    }

    // ---- 2x criterion: pooled per (family, m) ----
    println!("== 2x criterion: pooled per (family, m), exp pooled over K=2,3 ==");
    println!("class = pooled cases of the family at this m and budget; paired speedup = median per-case given/struct total-wall ratio over both-gate cases; ceiling = given median wall / struct median init (fit-free bound).\n");
    for fam in ["exp", "power", "rational"] {
        for &m in &ms {
        let init_med = median(
            pooled_init
                .get(&(fam.to_string(), m))
                .map(|v| v.as_slice())
                .unwrap_or(&[]),
        );
        for &budget in &budgets {
            let get = |label: &str| -> Cell {
                Cell {
                    recs: pooled
                        .get(&(fam.to_string(), m, budget as u64, label.to_string()))
                        .cloned()
                        .unwrap_or_default(),
                }
            };
            let gcell = get("given");
            let scell = get("struct");
            let acell = get("adapt");
            let n = gcell.recs.len();
            // paired both-gate ratio (pooled vectors are in identical case order)
            let paired: Vec<f64> = gcell
                .recs
                .iter()
                .zip(&scell.recs)
                .filter(|(g, s)| g.gate && s.gate)
                .map(|(g, s)| g.total_ms / s.total_ms.max(1e-12))
                .collect();
            let paired_txt = if paired.len() >= 3 {
                format!("{:.2}x (n={})", median(&paired), paired.len())
            } else {
                format!("n/a (both-gate n={})", paired.len())
            };
            let succ_txt = match (gcell.med_total_succ(), scell.med_total_succ()) {
                (Some(gw), Some(sw)) => format!("{:.2}x (given {:.3} ms vs struct {:.3} ms)", gw / sw, gw, sw),
                _ => "n/a".to_string(),
            };
            let ceiling = gcell.med_total() / init_med.max(1e-12);
            println!(
                "{fam:<9} m={m:<5} B={:>3.0}ms n={n}: gate given {}/{} struct {}/{} adapt {}/{} | medwall given {:.3} struct {:.3} adapt {:.3} ms | paired both-gate speedup {} | succ-median speedup {} | struct init med {:.4} ms, fit-free ceiling {:.1}x",
                budget,
                gcell.succ(),
                n,
                scell.succ(),
                n,
                acell.succ(),
                n,
                gcell.med_total(),
                scell.med_total(),
                acell.med_total(),
                paired_txt,
                succ_txt,
                init_med,
                ceiling
            );
        }
        println!();
        }
    }
    println!("Done. 2x bar per (family,m) class: paired speedup >=2x AND struct gate >= given gate (see pooled summary). Init cost vs fit: struct medfit in per-shape rows above; init must be << fit (tanhinit lesson).");
}
