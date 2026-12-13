//! A/B for the in-crate spectral start (`spectral-init` feature) through the
//! real fit driver: `FitOptions.spectral_init = Some(freq/rate indices)` vs
//! `None`, on sin/exp mixtures p=6/10 (K=3/5), near and far starts.
//!
//! Protocol: 5 seeds/class (101..=105, the bin `spectral.rs` seed set's
//! first five), 15 timed reps per seed (median wall per seed, then median
//! over seeds), unlimited budget (120 s cap). Gate success per seed:
//! loss <= 1e-16 AND best-permutation parameter error <= 1e-4. The
//! spectral fit wall includes the estimator (it runs inside `fit`, against
//! the same t0); direct estimator times are also reported separately.
//! Generators copied from `spectral.rs` so problems/starts match the bin.
//! Build with `--features spectralinit` (enables `symbfitrs/spectral-init`).
#![allow(dead_code)]

use std::time::Instant;

use symbfitrs::{Data, FitOptions};
#[cfg(feature = "spectralinit")]
use symbfitrs::compile;
#[cfg(feature = "spectralinit")]
use symbfitrs::spectral;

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
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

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
            .map(|(j, &t)| t + 0.05 * (if j % 2 == 0 { 3.0 } else { 4.0 * std::f64::consts::PI - 1.0 }) * rng.normal())
            .collect()
    } else {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, _)| if j % 2 == 0 { rng.range(-1.5, 1.5) } else { rng.range(1.0, 4.0 * std::f64::consts::PI) })
            .collect()
    };
    Case { expr, x, y, p0, theta_true }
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
        theta_true
            .iter()
            .enumerate()
            .map(|(j, _)| if j % 2 == 0 { rng.range(0.5, 1.5) } else { rng.range(0.3, 6.0) })
            .collect()
    };
    Case { expr, x, y, p0, theta_true }
}

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

/// Best-permutation component error (bottleneck assignment), as in spectral.rs.
fn best_match_err(est: &[(f64, f64)], tru: &[(f64, f64)]) -> f64 {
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
    if small.is_empty() {
        return 0.0;
    }
    let mut best = f64::INFINITY;
    rec(0, small, large, &mut vec![false; large.len()], 0.0, &mut best);
    best
}

fn comps(theta: &[f64], k: usize) -> Vec<(f64, f64)> {
    (0..k).map(|i| (theta[2 * i], theta[2 * i + 1])).collect()
}

struct Rec {
    wall_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    perm_err: f64,
    success: bool,
    status: String,
}

fn run_fit(
    model: &symbfitrs::Model,
    case: &Case,
    spec_idx: Option<Vec<usize>>,
    k: usize,
    reps: usize,
) -> Rec {
    #[cfg(not(feature = "spectralinit"))]
    let _ = spec_idx;
    #[cfg(feature = "spectralinit")]
    let opts = FitOptions {
        budget_ms: 120_000.0,
        spectral_init: spec_idx,
        ..Default::default()
    };
    #[cfg(not(feature = "spectralinit"))]
    let opts = FitOptions {
        budget_ms: 120_000.0,
        ..Default::default()
    };
    let tru = comps(&case.theta_true, k);
    let mut walls = Vec::new();
    let mut last = None;
    for _ in 0..reps {
        let data = Data {
            x: vec![case.x.clone()],
            y: case.y.clone(),
            w: None,
            p0: Some(case.p0.clone()),
        };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        walls.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(r);
        if walls[0] > 300.0 {
            break;
        }
    }
    let last = last.unwrap();
    let perm_err = best_match_err(&comps(&last.params, k), &tru);
    Rec {
        wall_ms: median(&walls),
        steps: last.steps,
        nfev: last.nfev,
        loss: last.loss,
        perm_err,
        success: last.loss <= 1e-16 && perm_err <= 1e-4,
        status: last.status.to_string(),
    }
}

struct Row {
    label: String,
    recs: Vec<Rec>,
}

impl Row {
    fn print(&self) {
        let walls: Vec<f64> = self.recs.iter().map(|r| r.wall_ms).collect();
        let steps: Vec<f64> = self.recs.iter().map(|r| r.steps as f64).collect();
        let nfev: Vec<f64> = self.recs.iter().map(|r| r.nfev as f64).collect();
        let losses: Vec<f64> = self.recs.iter().map(|r| r.loss).collect();
        let perrs: Vec<f64> = self.recs.iter().map(|r| r.perm_err).collect();
        let succ = self.recs.iter().filter(|r| r.success).count();
        let status = self.recs.iter().map(|r| r.status.clone()).collect::<Vec<_>>();
        println!(
            "{:<26} medwall {:9.3} ms  medsteps {:>7.0}  mednfev {:>7.0}  medloss {:10.2e}  medperr {:8.1e}  gate {}/{}  status {}",
            self.label,
            median(&walls),
            median(&steps),
            median(&nfev),
            median(&losses),
            median(&perrs),
            succ,
            self.recs.len(),
            status.join(",")
        );
    }
    fn med_wall(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.wall_ms).collect::<Vec<_>>())
    }
    fn med_wall_success(&self) -> Option<f64> {
        let v: Vec<f64> = self.recs.iter().filter(|r| r.success).map(|r| r.wall_ms).collect();
        if v.len() >= 3 { Some(median(&v)) } else { None }
    }
}

fn sorted_err(est: &Option<Vec<f64>>, tru_sorted: &[f64]) -> Option<f64> {
    est.as_ref().map(|e| {
        e.iter()
            .zip(tru_sorted)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f64, f64::max)
    })
}

#[cfg(feature = "spectralinit")]
fn main() {
    run();
}

#[cfg(not(feature = "spectralinit"))]
fn main() {
    println!("spectralinit bin needs --features spectralinit (symbfitrs/spectral-init)");
}

#[cfg(feature = "spectralinit")]
fn run() {
    let seeds: Vec<u64> = (101..=105).collect();
    let reps = 15usize;
    println!("== in-crate spectral-init A/B through the fit driver ==");
    println!("seeds 101..=105 (5/class), {reps} reps/seed, budget 120s; gate: loss<=1e-16 AND perm_err<=1e-4\n");

    for kind in ["sin", "exp"] {
        for &p in &[6usize, 10usize] {
            let k = p / 2;
            let idx: Vec<usize> = (0..k).map(|i| 2 * i + 1).collect();
            let model = compile(
                &if kind == "sin" { sin_mixture(p, true, seeds[0]).expr } else { exp_mixture(p, true, seeds[0]).expr },
                &["x".to_string()],
                None,
            )
            .unwrap();
            for near in [true, false] {
                let label = format!("{kind} p={p} {} ", if near { "near" } else { "far" });
                let mut base = Row { label: format!("{label}base"), recs: vec![] };
                let mut spec = Row { label: format!("{label}spec"), recs: vec![] };
                let mut esp_ms = Vec::new();
                let mut pro_ms = Vec::new();
                let mut esp_some = 0usize;
                let mut pro_some = 0usize;
                let mut esp_errs: Vec<f64> = vec![];
                let mut pro_errs: Vec<f64> = vec![];
                for &seed in &seeds {
                    let case = if kind == "sin" { sin_mixture(p, near, seed) } else { exp_mixture(p, near, seed) };
                    let tru_sorted: Vec<f64> = (0..k).map(|i| case.theta_true[2 * i + 1]).collect();

                    // Direct estimator timing (20 reps) + accuracy vs truth.
                    let t0 = Instant::now();
                    let esp = spectral::esprit_frequencies(&case.x, &case.y, k);
                    for _ in 1..20 {
                        let _ = spectral::esprit_frequencies(&case.x, &case.y, k);
                    }
                    esp_ms.push(t0.elapsed().as_secs_f64() * 1e3 / 20.0);
                    let t0 = Instant::now();
                    let pro = spectral::prony_rates(&case.x, &case.y, k);
                    for _ in 1..20 {
                        let _ = spectral::prony_rates(&case.x, &case.y, k);
                    }
                    pro_ms.push(t0.elapsed().as_secs_f64() * 1e3 / 20.0);
                    if let Some(e) = sorted_err(&esp, &tru_sorted) {
                        esp_some += 1;
                        esp_errs.push(e);
                    }
                    if let Some(e) = sorted_err(&pro, &tru_sorted) {
                        pro_some += 1;
                        pro_errs.push(e);
                    }

                    base.recs.push(run_fit(&model, &case, None, k, reps));
                    spec.recs.push(run_fit(&model, &case, Some(idx.clone()), k, reps));
                }
                base.print();
                spec.print();
                let fmt_e = |idx: fn(&Rec) -> f64| {
                    spec.recs
                        .iter()
                        .map(|r| format!("{:.1e}", idx(r)))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                println!(
                    "  spec per-seed: steps {:?} loss [{}] perr [{}]",
                    spec.recs.iter().map(|r| r.steps).collect::<Vec<_>>(),
                    fmt_e(|r| r.loss),
                    fmt_e(|r| r.perm_err)
                );
                let ratio = match (base.med_wall_success(), spec.med_wall_success()) {
                    (Some(b), Some(s)) => format!("{:.2}x (succ-median of {}/{} vs {}/{})", b / s, base.recs.iter().filter(|r| r.success).count(), base.recs.len(), spec.recs.iter().filter(|r| r.success).count(), spec.recs.len()),
                    _ => format!("n/a (medwall ratio {:.2}x)", base.med_wall() / spec.med_wall().max(1e-9)),
                };
                let esp_txt = if esp_errs.is_empty() { "None".to_string() } else { format!("{:.2e}", median(&esp_errs)) };
                let pro_txt = if pro_errs.is_empty() { "None".to_string() } else { format!("{:.2e}", median(&pro_errs)) };
                println!(
                    "  -> speedup {} | est med: esprit {:.3} ms (Some {}/5, err {}), prony {:.3} ms (Some {}/5, err {})",
                    ratio,
                    median(&esp_ms), esp_some, esp_txt,
                    median(&pro_ms), pro_some, pro_txt
                );
            }
        }
    }
}
