//! Paired-ratio measurement for the lin-init 2x class (coupled_tanh
//! p>=32) on the same seeds/starts as `lininit.rs` (truth/far
//! U[-1.5,1.5]^p, seeds 201..=210, m=max(64,4p)).
//!
//! `lininit.rs` reports success-median walls (ratio of pooled medians);
//! the panel 2x criterion is per-case: geomean/median of paired
//! base/lin wall ratios over cases solved under both modes, plus the
//! share >= 2x. This bin prints exactly those per p and pooled, at
//! budgets 5/25 ms, so a probe-count change can be judged on the
//! statistic that dropped at p=32 after hardening (panel v3: pooled
//! geomean 2.18x / median 2.09x, p32 1.809x/1.788x, share>=2x 50%->10%).
//!
//! Gate per record (same as `lininit.rs`): loss <= 1e-16 AND status in
//! {converged,stalled} AND ordered max|dtheta| <= 1e-4. Per-seed record
//! = median-wall rep (env LIN2X_REPS, default 15).
//! Build with `--features lininit`.
#![allow(dead_code)]

use std::time::Instant;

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
    if v.is_empty() {
        return f64::NAN;
    }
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

fn geomean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    (v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp()
}

fn stats_line(label: &str, ratios: &[f64], n_base: usize, n_lin: usize, n: usize) {
    let share = if ratios.is_empty() {
        f64::NAN
    } else {
        ratios.iter().filter(|&&r| r >= 2.0).count() as f64 / ratios.len() as f64
    };
    let (mn, mx) = (
        ratios.iter().copied().fold(f64::INFINITY, f64::min),
        ratios.iter().copied().fold(0.0f64, f64::max),
    );
    println!(
        "  {label:<28} paired n={} (gate base {n_base}/{n} lin {n_lin}/{n}) geomean {:.3}x median {:.3}x share>=2x {:.0}%  min {:.2}x max {:.2}x",
        ratios.len(),
        geomean(ratios),
        median(ratios),
        share * 100.0,
        mn,
        mx
    );
}

struct Rec {
    wall_ms: f64,
    gate: bool,
}

fn run_med(
    model: &Model,
    x: &[f64],
    y: &[f64],
    truth: &[f64],
    start: &[f64],
    budget_ms: f64,
    reps: usize,
    linear_init: bool,
) -> Rec {
    #[cfg(feature = "lininit")]
    let opts = FitOptions {
        budget_ms,
        linear_init,
        ..Default::default()
    };
    #[cfg(not(feature = "lininit"))]
    let opts = FitOptions {
        budget_ms,
        ..Default::default()
    };
    #[cfg(not(feature = "lininit"))]
    let _ = linear_init;
    let mut timed: Vec<(f64, symbfitrs::FitResult)> = Vec::new();
    for _ in 0..reps {
        let data = Data {
            x: vec![x.to_vec()],
            y: y.to_vec(),
            w: None,
            p0: Some(start.to_vec()),
        };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    let walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
    let med_wall = median(&walls);
    let idx = timed
        .iter()
        .position(|t| t.0 == med_wall)
        .unwrap_or(timed.len() / 2);
    let (fw, r) = timed[idx].clone();
    let maxd = truth
        .iter()
        .zip(&r.params)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f64, f64::max);
    let gate = r.loss <= 1e-16
        && (r.status == "converged" || r.status == "stalled")
        && maxd <= 1e-4;
    Rec { wall_ms: fw, gate }
}

#[cfg(not(feature = "lininit"))]
fn main() {
    println!("lininit2x bin needs --features lininit (symbfitrs/lin-init)");
}

#[cfg(feature = "lininit")]
fn main() {
    let reps: usize = std::env::var("LIN2X_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(15);
    let ps: Vec<usize> = std::env::var("LIN2X_PS")
        .ok()
        .and_then(|s| {
            s.split(',')
                .map(|t| t.trim().parse().ok())
                .collect::<Option<Vec<_>>>()
        })
        .unwrap_or_else(|| vec![32, 64, 99]);
    let budgets: Vec<f64> = std::env::var("LIN2X_BUDGETS")
        .ok()
        .and_then(|s| {
            s.split(',')
                .map(|t| t.trim().parse().ok())
                .collect::<Option<Vec<_>>>()
        })
        .unwrap_or_else(|| vec![5.0, 25.0]);
    println!("lininit2x: coupled_tanh paired base/lin ratios, seeds 201..=210, {reps} reps/seed (median-wall record)");
    let pi = std::f64::consts::PI;
    let mut pooled: std::collections::HashMap<u64, Vec<f64>> = Default::default();
    for &p in &ps {
        let m = 64usize.max(4 * p);
        let x = linspace(m, 0.0, 1.0);
        let sqrtp = (p as f64).sqrt();
        let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
        let terms: Vec<String> = (0..p)
            .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
            .collect();
        let expr = format!("tanh(({}) / {:.17e})", terms.join("+"), sqrtp);
        let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
        // Cases in lininit.rs generator order: truth then far per seed.
        let cases: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (201..=210u64)
            .map(|seed| {
                let mut rng = Rng(seed);
                let truth: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
                let far: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
                let y: Vec<f64> = x
                    .iter()
                    .map(|&xi| {
                        let z: f64 = (0..p)
                            .map(|k| truth[k] * (pi * k as f64 * xi).cos() / sqrtp)
                            .sum();
                        z.tanh()
                    })
                    .collect();
                (truth, far, y)
            })
            .collect();
        for &budget in &budgets {
            let mut ratios: Vec<f64> = Vec::new();
            let (mut nb, mut nl) = (0usize, 0usize);
            let mut per_seed: Vec<String> = Vec::new();
            for (ci, (truth, far, y)) in cases.iter().enumerate() {
                let b = run_med(&model, &x, y, truth, far, budget, reps, false);
                let l = run_med(&model, &x, y, truth, far, budget, reps, true);
                nb += b.gate as usize;
                nl += l.gate as usize;
                let r = b.wall_ms / l.wall_ms;
                per_seed.push(format!("s{}:{:.2}x({:.3}/{:.3}ms)", 201 + ci, r, b.wall_ms, l.wall_ms));
                if b.gate && l.gate {
                    ratios.push(r);
                }
            }
            println!("p={p} B={budget:.0}ms");
            println!("    {}", per_seed.join(" "));
            stats_line("paired", &ratios, nb, nl, cases.len());
            // Success-median (lininit.rs statistic) for cross-check.
            if !ratios.is_empty() {
                pooled.entry(budget as u64).or_default().extend(&ratios);
            }
        }
    }
    println!("== POOLED p>=32 paired (2x class) ==");
    for &budget in &budgets {
        if let Some(r) = pooled.get(&(budget as u64)) {
            stats_line(&format!("B={budget:.0}ms pooled"), r, r.len(), r.len(), r.len());
        }
    }
}
