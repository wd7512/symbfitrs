//! Structural initialisation for gaussian / sigmoid / damped families: A/B test.
//!
//! START-GENERATION AUDIT (verified in source):
//! - Gate synthetics (`bench/gate/workload.py:64-89`): truth U[0.3,1.7]^4 and
//!   p0 = truth * U[0.87,1.13] per component (`workload.py:68`) -- NEAR-TRUTH
//!   starts (+-13% multiplicative), not box-random. Gate target loss 1e-16
//!   (`workload.py:85`), budget 25 ms (`:86`), param_tol default 1e-5 (`:57`).
//!   Family formulas: gaussian `a*exp(-b*(x-c)^2)+d` (`:72`), damped
//!   `a*exp(-b*x)*sin(c*x)+d` (`:74`, NO phase term), sigmoid
//!   `a/(1+exp(-b*(x-c)))+d` (`:75`); x = linspace(0.05, 2.0, size) (`:65`),
//!   sizes (20,42,96,128,210,512,1024,2000) (`:33`).
//! - Bench shapes (`bench/suites/shapes.py:40-43`): truth = centre*U[0.8,1.2];
//!   "near" = truth*U[0.95,1.05], "far" = truth*U[0.4,1.6] -- also
//!   truth-relative multiplicative, never independent box draws. Shapes has
//!   no gaussian/sigmoid/damped family (closest peaks: lorentzian `:11`,
//!   pseudo_voigt `:12`).
//! => For the gate's given starts the ceiling is LOW by construction: the
//!    solver starts within 13% of truth. The honest 2x test class therefore
//!    includes independent box-random starts U[0.3,1.7]^4 ("box" below).
//!
//! ESTIMATORS (closed-form, deterministic, data-only; 2 refinement rounds):
//! (a) gaussian [a,b,c,d]: d from min level, log(y-d) quadratic LS
//!     (points y-d > 8% of range, weights (y-d)^2) -> b=-q2, c=q1/(2b);
//!     then linear LS refit of (a,d) given (b,c); iterate log-fit with new d.
//! (b) sigmoid [a,b,c,d]: d/top from averaged endpoints (far asymptotes),
//!     a = top-d; logit((y-d)/a) linear LS (points in [0.02,0.98], weights
//!     (z(1-z))^2) -> b=slope, c=-intercept/slope; linear LS refit of (a,d);
//!     one weighted logit round with refit (a,d).
//! (c) damped [a,b,c,d] (gate form: phase FIXED at 0, so the task's 5-param
//!     `sin(cx+d)` phase is not estimated): ESPRIT (rank-2 Hankel, first
//!     <=256 samples, offset=mean then refit offset, second pass) ->
//!     poles exp((-b+-ic)h) give (b,c); fallback: zero-crossing frequency +
//!     log-envelope peak LS damping; then linear LS refit of (a,d).
//!
//! STRATEGIES: `given` (workload.py:68 start), `box` (independent
//! U[0.3,1.7]^4), `struct` (estimator above; documented fallback on failure),
//! `adaptG`/`adaptB`: if analytic loss(start) <= 1e-10 keep start (estimator
//! not run, cost 0); else run estimator (cost counted) and keep the
//! lower-loss start. Protocol: 64 cases/family (8 per gate size), noise-free,
//! budgets 5 and 25 ms, 15 reps/case (env PEAKINIT_REPS; record = median-wall
//! rep). struct/adapt walls include measured estimator cost (30-run average
//! per case). Gate success: loss <= 1e-16 AND status in {converged,stalled}
//! AND max|dtheta| <= 1e-5 (ordered; params identified, no permutation).
//! 2x CLASS: per family, time-to-gate = median wall among gate successes,
//! box vs struct (and given vs adaptG). No src/ edits; public API only.

use std::time::Instant;

use nalgebra::DMatrix;
use symbfitrs::{compile, Data, FitOptions, Model};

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

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

/// Weighted LS via SVD (small column counts). Returns None on failure/non-finite.
fn ls(cols: &[&[f64]], b: &[f64], w: Option<&[f64]>) -> Option<Vec<f64>> {
    let m = b.len();
    let n = cols.len();
    if m < n || n == 0 {
        return None;
    }
    let a = DMatrix::<f64>::from_fn(m, n, |i, j| {
        let v = cols[j][i];
        match w {
            Some(w) => v * w[i].sqrt(),
            None => v,
        }
    });
    let bv: Vec<f64> = match w {
        Some(w) => b.iter().zip(w).map(|(&v, &wi)| v * wi.sqrt()).collect(),
        None => b.to_vec(),
    };
    let svd = a.svd(true, true);
    let smax = svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
    if !(smax > 0.0) || !smax.is_finite() {
        return None;
    }
    let sol = svd.solve(&nalgebra::DVector::from_vec(bv), smax * 1e-12).ok()?;
    let out: Vec<f64> = sol.iter().copied().collect();
    if out.iter().all(|v| v.is_finite()) { Some(out) } else { None }
}

fn model_val(fam: &str, xi: f64, th: &[f64]) -> f64 {
    match fam {
        "gaussian" => th[0] * (-th[1] * (xi - th[2]).powi(2)).exp() + th[3],
        "sigmoid" => th[0] / (1.0 + (-th[1] * (xi - th[2])).exp()) + th[3],
        _ => th[0] * (-th[1] * xi).exp() * (th[2] * xi).sin() + th[3], // damped
    }
}

fn loss_analytic(fam: &str, x: &[f64], y: &[f64], th: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (i, &xi) in x.iter().enumerate() {
        let r = model_val(fam, xi, th) - y[i];
        acc += r * r;
    }
    acc / x.len() as f64
}

fn max_dtheta(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max)
}

// ---------------------------------------------------------------- estimators

fn est_gaussian(x: &[f64], y: &[f64]) -> Option<[f64; 4]> {
    let m = x.len();
    let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = ymax - ymin;
    if !(range > 0.0) || m < 10 {
        return None;
    }
    let mut d = ymin - 0.05 * range;
    let (mut a, mut b, mut c) = (range, 1.0f64, x[0]);
    for _ in 0..2 {
        let (mut xs, mut x2s, mut ly, mut w) = (vec![], vec![], vec![], vec![]);
        for i in 0..m {
            let v = y[i] - d;
            if v > 0.08 * range {
                xs.push(x[i]);
                x2s.push(x[i] * x[i]);
                ly.push(v.ln());
                w.push(v * v);
            }
        }
        if xs.len() < 8 {
            return None;
        }
        let ones = vec![1.0; xs.len()];
        let sol = ls(&[&x2s, &xs, &ones], &ly, Some(&w))?;
        if sol[0] >= -1e-12 {
            return None;
        }
        b = -sol[0];
        c = sol[1] / (2.0 * b);
        let s: Vec<f64> = x.iter().map(|&xi| (-b * (xi - c).powi(2)).exp()).collect();
        let onesm = vec![1.0; m];
        let ad = ls(&[&s, &onesm], y, None)?;
        a = ad[0];
        d = ad[1];
    }
    if a.is_finite() && b > 0.0 && c.is_finite() && d.is_finite() {
        Some([a, b, c, d])
    } else {
        None
    }
}

fn est_sigmoid(x: &[f64], y: &[f64]) -> Option<[f64; 4]> {
    let m = x.len();
    if m < 10 {
        return None;
    }
    // x ascending in the gate generator; support descending by index flip logic.
    let asc = x[m - 1] >= x[0];
    let k = (m / 20).max(1);
    let (lo_end, hi_end): (&[f64], &[f64]) = if asc {
        (&y[..k], &y[m - k..])
    } else {
        (&y[m - k..], &y[..k])
    };
    let mut d = lo_end.iter().sum::<f64>() / k as f64;
    let top = hi_end.iter().sum::<f64>() / k as f64;
    let mut a = top - d;
    if !(a > 0.0) {
        return None;
    }
    let (mut b, mut c) = (1.0f64, 0.5 * (x[0] + x[m - 1]));
    for _ in 0..2 {
        let (mut xs, mut lg, mut w) = (vec![], vec![], vec![]);
        for i in 0..m {
            let z = ((y[i] - d) / a).clamp(0.0, 1.0);
            if (0.02..=0.98).contains(&z) {
                xs.push(x[i]);
                lg.push((z / (1.0 - z)).ln());
                let g = z * (1.0 - z);
                w.push(g * g);
            }
        }
        if xs.len() < 8 {
            return None;
        }
        let ones = vec![1.0; xs.len()];
        let sol = ls(&[&xs, &ones], &lg, Some(&w))?;
        if sol[0] <= 1e-12 {
            return None;
        }
        b = sol[0];
        c = -sol[1] / b;
        let s: Vec<f64> = x.iter().map(|&xi| 1.0 / (1.0 + (-b * (xi - c)).exp())).collect();
        let onesm = vec![1.0; m];
        let ad = ls(&[&s, &onesm], y, None)?;
        if ad[0] <= 0.0 {
            return None;
        }
        a = ad[0];
        d = ad[1];
    }
    if a > 0.0 && b > 0.0 && c.is_finite() && d.is_finite() {
        Some([a, b, c, d])
    } else {
        None
    }
}

/// LS-ESPRIT (rank-2) on equally spaced samples; returns (damping b, freq c).
fn esprit_damped(x: &[f64], y: &[f64], offset: f64) -> Option<(f64, f64)> {
    let n = x.len().min(256);
    if n < 24 {
        return None;
    }
    let h = x[1] - x[0];
    if !(h > 0.0) || !h.is_finite() {
        return None;
    }
    // require (near-)uniform spacing on the window used
    for i in 1..n {
        if ((x[i] - x[i - 1]) - h).abs() > 1e-9 * h.abs().max(1.0) {
            return None;
        }
    }
    let sig: Vec<f64> = (0..n).map(|i| y[i] - offset).collect();
    let l = n / 3;
    let kc = n - l + 1;
    let hank = DMatrix::<f64>::from_fn(l, kc, |i, j| sig[i + j]);
    let svd = hank.svd(true, false);
    let u = svd.u?;
    if u.nrows() < l || u.ncols() < 2 {
        return None;
    }
    // Psi = argmin ||U1 Psi - U2||, U1 = U[0..l-1,0..2], U2 = U[1..l,0..2]
    let u1 = DMatrix::<f64>::from_fn(l - 1, 2, |i, j| u[(i, j)]);
    let u2 = DMatrix::<f64>::from_fn(l - 1, 2, |i, j| u[(i + 1, j)]);
    let psi = {
        let gram = u1.tr_mul(&u1);
        let rhs = u1.tr_mul(&u2);
        let ginv = gram.clone().try_inverse()?;
        ginv * rhs
    };
    // eigenvalues of real 2x2 Psi analytically (complex pair expected)
    let (p00, p01, p10, p11) = (psi[(0, 0)], psi[(0, 1)], psi[(1, 0)], psi[(1, 1)]);
    let tr = p00 + p11;
    let det = p00 * p11 - p01 * p10;
    let disc = tr * tr / 4.0 - det;
    let (re, im) = if disc < 0.0 {
        (tr / 2.0, disc.abs().sqrt())
    } else {
        // repeated/real poles: not an oscillatory pair
        return None;
    };
    let r_abs = (re * re + im * im).sqrt();
    if !(r_abs > 0.05 && r_abs < 1.05) {
        return None;
    }
    let c = im.atan2(re).abs() / h;
    let b = -(r_abs.ln()) / h;
    if c.is_finite() && (0.05..=200.0).contains(&c) && b.is_finite() && b > -0.5 && b < 50.0 {
        Some((b.max(0.001), c))
    } else {
        None
    }
}

fn est_damped(x: &[f64], y: &[f64]) -> Option<[f64; 4]> {
    let m = x.len();
    if m < 10 {
        return None;
    }
    let mean = y.iter().sum::<f64>() / m as f64;
    let range = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - y.iter().cloned().fold(f64::INFINITY, f64::min);
    if !(range > 0.0) {
        return None;
    }
    // Pass 1: ESPRIT with offset=mean; pass 2: ESPRIT with refit offset.
    let mut bc: Option<(f64, f64)> = esprit_damped(x, y, mean);
    let ad_of = |b: f64, c: f64| -> Option<(f64, f64)> {
        let s: Vec<f64> = x.iter().map(|&xi| (-b * xi).exp() * (c * xi).sin()).collect();
        let ones = vec![1.0; m];
        ls(&[&s, &ones], y, None).map(|v| (v[0], v[1]))
    };
    if let Some((b, c)) = bc {
        if let Some((_, d1)) = ad_of(b, c) {
            if let Some(bc2) = esprit_damped(x, y, d1) {
                bc = Some(bc2);
            }
        }
    }
    let (b, c) = match bc {
        Some(v) => v,
        None => {
            // Fallback: zero-crossing frequency + log-envelope damping.
            let e0 = mean;
            let mut cross: Vec<f64> = vec![];
            for i in 1..m {
                let (s0, s1) = (y[i - 1] - e0, y[i] - e0);
                if s0 == 0.0 {
                    cross.push(x[i - 1]);
                } else if s0 * s1 < 0.0 {
                    let t = s0 / (s0 - s1);
                    cross.push(x[i - 1] + t * (x[i] - x[i - 1]));
                }
            }
            let c_est = if cross.len() >= 2 {
                (cross.len() - 1) as f64 * std::f64::consts::PI
                    / (cross[cross.len() - 1] - cross[0])
            } else if cross.len() == 1 && cross[0] > 0.05 {
                std::f64::consts::PI / cross[0] // gate phase=0: first crossing at pi/c
            } else {
                1.0
            };
            // envelope peaks (local extrema of y)
            let (mut px, mut pv) = (vec![], vec![]);
            for i in 1..m - 1 {
                if (y[i] - y[i - 1]) * (y[i + 1] - y[i]) < 0.0 {
                    px.push(x[i]);
                    pv.push((y[i] - e0).abs());
                }
            }
            let b_est = if px.len() >= 2 && pv.iter().all(|&v| v > 0.0) {
                let lv: Vec<f64> = pv.iter().map(|v| v.ln()).collect();
                let ones = vec![1.0; px.len()];
                match ls(&[&px, &ones], &lv, None) {
                    Some(sol) if sol[0].is_finite() => (-sol[0]).clamp(0.001, 20.0),
                    _ => 0.5,
                }
            } else {
                0.5
            };
            (b_est, c_est)
        }
    };
    let (a, d) = ad_of(b, c)?;
    if a.is_finite() && b.is_finite() && c > 0.0 && d.is_finite() {
        Some([a, b, c, d])
    } else {
        None
    }
}

fn estimate(fam: &str, x: &[f64], y: &[f64]) -> Option<[f64; 4]> {
    match fam {
        "gaussian" => est_gaussian(x, y),
        "sigmoid" => est_sigmoid(x, y),
        _ => est_damped(x, y),
    }
}

fn fallback_start(fam: &str, x: &[f64], y: &[f64]) -> [f64; 4] {
    let m = x.len();
    let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = (ymax - ymin).max(1e-12);
    let mean = y.iter().sum::<f64>() / m as f64;
    match fam {
        "gaussian" => {
            let imax = y.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            [range, 1.0, x[imax], ymin]
        }
        "sigmoid" => {
            let mid = 0.5 * (ymin + ymax);
            let i = (0..m).min_by(|&a, &b| (y[a] - mid).abs().partial_cmp(&(y[b] - mid).abs()).unwrap()).unwrap();
            [range, 1.0, x[i], ymin]
        }
        _ => [range, 0.5, 1.0, mean],
    }
}

// ---------------------------------------------------------------- cases

struct Case {
    fam: &'static str,
    m: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    given: Vec<f64>,
    bx: Vec<f64>,
    tt: Vec<f64>,
    strukt: Vec<f64>,
    init_ms: f64,
    fallback: bool,
}

const SIZES: [usize; 8] = [20, 42, 96, 128, 210, 512, 1024, 2000];
const FAMS: [&str; 3] = ["gaussian", "sigmoid", "damped"];
const EXPRS: [&str; 3] = [
    "a*exp(-b*(x-c)^2)+d",
    "a/(1+exp(-b*(x-c)))+d",
    "a*exp(-b*x)*sin(c*x)+d",
];

fn make_case(fam_idx: usize, j: usize) -> Case {
    let fam = FAMS[fam_idx];
    let m = SIZES[j % 8];
    let x = linspace(m, 0.05, 2.0);
    let mut rng = Rng(0x5eed_0000u64 ^ ((fam_idx as u64 + 1) << 32) ^ (j as u64 + 1) * 0x9e37);
    let tt: Vec<f64> = (0..4).map(|_| rng.range(0.3, 1.7)).collect();
    let given: Vec<f64> = tt.iter().map(|&t| t * rng.range(0.87, 1.13)).collect();
    let bx: Vec<f64> = (0..4).map(|_| rng.range(0.3, 1.7)).collect();
    let y: Vec<f64> = x.iter().map(|&xi| model_val(fam, xi, &tt)).collect();
    // estimator timing: 30-run average (deterministic estimator)
    let t0 = Instant::now();
    let mut est = None;
    for _ in 0..30 {
        est = estimate(fam, &x, &y);
    }
    let init_ms = t0.elapsed().as_secs_f64() * 1e3 / 30.0;
    let (strukt, fallback) = match est {
        Some(v) => (v.to_vec(), false),
        None => (fallback_start(fam, &x, &y).to_vec(), true),
    };
    Case { fam, m, x, y, given, bx, tt, strukt, init_ms, fallback }
}

// ---------------------------------------------------------------- fit harness

#[derive(Clone)]
struct Rec {
    wall_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    maxd: f64,
    gate: bool,
    loss_ok: bool,
}

fn run_fit_med(
    model: &Model,
    c: &Case,
    start: &[f64],
    budget_ms: f64,
    reps: usize,
    init_ms: f64,
) -> Rec {
    let opts = FitOptions { budget_ms, ..Default::default() };
    let mut timed: Vec<(f64, symbfitrs::FitResult)> = Vec::with_capacity(reps);
    for _ in 0..reps {
        let data = Data { x: vec![c.x.clone()], y: c.y.clone(), w: None, p0: Some(start.to_vec()) };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    let walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
    let med_wall = median(&walls);
    let (fw, r) = timed.iter().find(|t| (t.0 - med_wall).abs() < 1e-12).unwrap_or(&timed[timed.len() / 2]).clone();
    let maxd = max_dtheta(&r.params, &c.tt);
    let loss_ok = r.loss <= 1e-16;
    let gate = loss_ok && (r.status == "converged" || r.status == "stalled") && maxd <= 1e-5;
    Rec { wall_ms: fw + init_ms, steps: r.steps, nfev: r.nfev, loss: r.loss, maxd, gate, loss_ok }
}

struct Cell {
    label: &'static str,
    recs: Vec<Rec>,
}
impl Cell {
    fn med_wall(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.wall_ms).collect::<Vec<_>>())
    }
    fn med_wall_succ(&self) -> Option<f64> {
        let v: Vec<f64> = self.recs.iter().filter(|r| r.gate).map(|r| r.wall_ms).collect();
        if v.len() >= 3 { Some(median(&v)) } else { None }
    }
    fn succ(&self) -> usize {
        self.recs.iter().filter(|r| r.gate).count()
    }
    fn loss_ok(&self) -> usize {
        self.recs.iter().filter(|r| r.loss_ok).count()
    }
    fn print(&self, budget: f64) {
        println!(
            "  B={:>4.0}ms {:<7} medwall {:9.3} medsteps {:>6.0} mednfev {:>6.0} medloss {:10.2e} medmaxd {:8.1e} gate {}/{} lossok {}/{}",
            budget,
            self.label,
            self.med_wall(),
            median(&self.recs.iter().map(|r| r.steps as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.nfev as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.loss).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.maxd).collect::<Vec<_>>()),
            self.succ(),
            self.recs.len(),
            self.loss_ok(),
            self.recs.len()
        );
    }
}

fn main() {
    let reps: usize = std::env::var("PEAKINIT_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(15);
    println!("peakinit: structural starts for gaussian/sigmoid/damped (gate-synthetic forms).");
    println!("Audit: gate given starts are NEAR-TRUTH (workload.py:68, truth*U[0.87,1.13]); shapes.py:42-43 near U[0.95,1.05] / far U[0.4,1.6] also truth-relative. Box-random class added as the honest cold-start test.\n");

    for fam_idx in 0..3 {
        let fam = FAMS[fam_idx];
        let names: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
        let model = compile(EXPRS[fam_idx], &["x".to_string()], Some(&names)).unwrap();
        let cases: Vec<Case> = (0..64).map(|j| make_case(fam_idx, j)).collect();

        // init quality
        let fb = cases.iter().filter(|c| c.fallback).count();
        let l_given: Vec<f64> = cases.iter().map(|c| loss_analytic(fam, &c.x, &c.y, &c.given)).collect();
        let l_box: Vec<f64> = cases.iter().map(|c| loss_analytic(fam, &c.x, &c.y, &c.bx)).collect();
        let l_str: Vec<f64> = cases.iter().map(|c| loss_analytic(fam, &c.x, &c.y, &c.strukt)).collect();
        let e_given: Vec<f64> = cases.iter().map(|c| max_dtheta(&c.given, &c.tt)).collect();
        let e_box: Vec<f64> = cases.iter().map(|c| max_dtheta(&c.bx, &c.tt)).collect();
        let e_str: Vec<f64> = cases.iter().map(|c| max_dtheta(&c.strukt, &c.tt)).collect();
        let ims = median(&cases.iter().map(|c| c.init_ms).collect::<Vec<_>>());
        println!(
            "== {fam} ({}): 64 cases, sizes cycle SIZES, estimator med {:.4} ms, fallback {fb}/64 ==",
            EXPRS[fam_idx], ims
        );
        println!(
            "  init loss med: given {:.3e} box {:.3e} struct {:.3e} | med max|dtheta|: given {:.3} box {:.3} struct {:.3e}",
            median(&l_given), median(&l_box), median(&l_str),
            median(&e_given), median(&e_box), median(&e_str)
        );

        // adaptive decisions (analytic-loss based, deterministic)
        #[derive(Clone, Copy, PartialEq)]
        enum Strat { Given, Box, Struct, AdaptG, AdaptB }
        let strat_for = |c: &Case, s: Strat| -> (Vec<f64>, f64, bool) {
            match s {
                Strat::Given => (c.given.clone(), 0.0, false),
                Strat::Box => (c.bx.clone(), 0.0, false),
                Strat::Struct => (c.strukt.clone(), c.init_ms, true),
                Strat::AdaptG | Strat::AdaptB => {
                    let base = if s == Strat::AdaptG { &c.given } else { &c.bx };
                    let lb = loss_analytic(fam, &c.x, &c.y, base);
                    if lb <= 1e-10 {
                        (base.clone(), 0.0, false)
                    } else {
                        let ls = loss_analytic(fam, &c.x, &c.y, &c.strukt);
                        if ls < lb { (c.strukt.clone(), c.init_ms, true) } else { (base.clone(), c.init_ms, true) }
                    }
                }
            }
        };
        let strats = [
            (Strat::Given, "given"),
            (Strat::Box, "box"),
            (Strat::Struct, "struct"),
            (Strat::AdaptG, "adaptG"),
            (Strat::AdaptB, "adaptB"),
        ];
        for &budget in &[5.0f64, 25.0] {
            let mut cells: Vec<Cell> = vec![];
            for &(s, label) in &strats {
                let mut cell = Cell { label, recs: vec![] };
                for c in &cases {
                    let (start, im, _ran) = strat_for(c, s);
                    cell.recs.push(run_fit_med(&model, c, &start, budget, reps, im));
                }
                cell.print(budget);
                cells.push(cell);
            }
            // 2x verdicts for this family/budget
            let by = |lbl: &str| cells.iter().find(|c| c.label == lbl).unwrap();
            let ratio = |a: &Cell, b: &Cell| match (a.med_wall_succ(), b.med_wall_succ()) {
                (Some(x), Some(y)) => format!("{:.2}x (succ-med {:.3} vs {:.3} ms)", x / y, x, y),
                _ => "n/a (<3 gate successes on a side)".to_string(),
            };
            println!(
                "  -> B={budget:.0}ms time-to-gate: box/struct {} (gate box {}/64 struct {}/64) | given/struct {} (gate given {}/64) | given/adaptG {} (gate adaptG {}/64)",
                ratio(by("box"), by("struct")), by("box").succ(), by("struct").succ(),
                ratio(by("given"), by("struct")), by("given").succ(),
                ratio(by("given"), by("adaptG")), by("adaptG").succ()
            );
        }
        // adaptive trigger rates
        let trig_g = cases.iter().filter(|c| loss_analytic(fam, &c.x, &c.y, &c.given) > 1e-10).count();
        let trig_b = cases.iter().filter(|c| loss_analytic(fam, &c.x, &c.y, &c.bx) > 1e-10).count();
        println!("  adapt triggers (loss>1e-10): from-given {trig_g}/64 from-box {trig_b}/64\n");
    }
    println!("Done. 2x classes: per-family box-random starts (box vs struct) and gate given starts (given vs adaptG/struct).");
}
