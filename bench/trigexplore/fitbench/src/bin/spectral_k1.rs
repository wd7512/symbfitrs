//! K=1 cheap spectral path vs plain fit at p=2 (sin/exp mixtures, K=1):
//! does the zero-crossing/golden-section estimator (and the Prony
//! difference-ratio estimator) cost little enough that seeding `b` beats
//! the plain start, once its time is charged to the fit?
//!
//! The real driver gates `spectral_init` to p in [6,16], so at p=2 this bin
//! emulates the driver: call `esprit_frequencies(x, y, 1).or(prony_rates)`
//! directly, override `p0[b0]`, and add the measured estimator time to the
//! fit wall (the driver charges it against the same t0/budget; at these
//! microsecond costs the 5/25 ms budgets never bind on the estimator).
//!
//! Protocol: seeds 101..=110 (10/kind), near+far starts, budgets 5/25 ms,
//! 15 timed reps per (case, budget, mode), median wall per case then paired
//! ratios. Gate success: loss <= 1e-16 AND max parameter error <= 1e-4.
//! Generators follow `spectralinit.rs` (x in [0,1], m=64, b stratified).
//! Baseline for comparison: with the full ESPRIT Hankel path the suite
//! measured p=2 spectral median wall ratio 0.20x (estimator ~0.02 ms on
//! ~0.005 ms fits). Build with `--features spectralinit`.
#![allow(dead_code)]

use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions};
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
    theta_true: Vec<f64>, // [a0, b0]
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn sin_p2(near: bool, seed: u64) -> Case {
    let x = linspace(64, 0.0, 1.0);
    let mut rng = Rng(seed);
    let a = if rng.next() < 0.5 { -1.0 } else { 1.0 } * rng.range(0.5, 1.5);
    let b = 1.0 + (4.0 * std::f64::consts::PI - 1.0) * rng.next();
    let y: Vec<f64> = x.iter().map(|&xi| a * (b * xi).sin()).collect();
    let p0 = if near {
        vec![a + 0.05 * 3.0 * rng.normal(), b + 0.05 * (4.0 * std::f64::consts::PI - 1.0) * rng.normal()]
    } else {
        vec![rng.range(-1.5, 1.5), rng.range(1.0, 4.0 * std::f64::consts::PI)]
    };
    Case { expr: "a0*sin(b0*x)".to_string(), x, y, p0, theta_true: vec![a, b] }
}

fn exp_p2(near: bool, seed: u64) -> Case {
    let x = linspace(64, 0.0, 1.0);
    let mut rng = Rng(seed);
    let a = rng.range(0.5, 1.5);
    let b = (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * rng.next()).exp();
    let y: Vec<f64> = x.iter().map(|&xi| a * (-b * xi).exp()).collect();
    let p0 = if near {
        vec![a + 0.05 * rng.normal(), b + 0.05 * 5.7 * rng.normal()]
    } else {
        vec![rng.range(0.5, 1.5), rng.range(0.3, 6.0)]
    };
    Case { expr: "a0*exp(-b0*x)".to_string(), x, y, p0, theta_true: vec![a, b] }
}

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

struct Rec {
    wall_ms: f64,
    steps: usize,
    loss: f64,
    success: bool,
}

fn run_fit(
    model: &symbfitrs::Model,
    case: &Case,
    budget_ms: f64,
    emulate_spec: bool,
    reps: usize,
) -> Rec {
    let opts = FitOptions { budget_ms, ..Default::default() };
    let mut walls = Vec::new();
    let mut last = None;
    for _ in 0..reps {
        let mut p0 = case.p0.clone();
        let mut est_ms = 0.0;
        if emulate_spec {
            #[cfg(feature = "spectralinit")]
            {
                let t0 = Instant::now();
                let est = spectral::esprit_frequencies(&case.x, &case.y, 1)
                    .or_else(|| spectral::prony_rates(&case.x, &case.y, 1));
                est_ms = t0.elapsed().as_secs_f64() * 1e3;
                if let Some(e) = est {
                    p0[1] = e[0];
                }
            }
        }
        let data = Data { x: vec![case.x.clone()], y: case.y.clone(), w: None, p0: Some(p0) };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        walls.push(est_ms + t0.elapsed().as_secs_f64() * 1e3);
        last = Some(r);
    }
    let last = last.unwrap();
    let perr = last.params.iter().zip(&case.theta_true).map(|(g, w)| (g - w).abs()).fold(0.0f64, f64::max);
    Rec {
        wall_ms: median(&walls),
        steps: last.steps,
        loss: last.loss,
        success: last.loss <= 1e-16 && perr <= 1e-4,
    }
}

#[cfg(feature = "spectralinit")]
fn main() {
    run();
}

#[cfg(not(feature = "spectralinit"))]
fn main() {
    println!("spectral_k1 bin needs --features spectralinit (symbfitrs/spectral-init)");
}

#[cfg(feature = "spectralinit")]
fn run() {
    let seeds: Vec<u64> = (101..=110).collect();
    let reps = 15usize;
    println!("== K=1 cheap spectral path at p=2 (driver-emulated, estimator time charged) ==");
    println!("seeds 101..=110, {reps} reps, budgets 5/25 ms; gate: loss<=1e-16 AND param err<=1e-4\n");

    for kind in ["sin", "exp"] {
        let gen = |near: bool, seed: u64| if kind == "sin" { sin_p2(near, seed) } else { exp_p2(near, seed) };
        let model = compile(&gen(true, seeds[0]).expr, &["x".to_string()], None).unwrap();

        // Direct estimator cost + acceptance + accuracy (200 calls/case, 20 cases).
        let (mut esp_us, mut pro_us, mut esp_err, mut pro_err) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut esp_some, mut pro_some) = (0usize, 0usize);
        for near in [true, false] {
            for &seed in &seeds {
                let case = gen(near, seed);
                let tb = case.theta_true[1];
                let t0 = Instant::now();
                let esp = spectral::esprit_frequencies(&case.x, &case.y, 1);
                for _ in 1..200 {
                    let _ = spectral::esprit_frequencies(&case.x, &case.y, 1);
                }
                esp_us.push(t0.elapsed().as_secs_f64() * 1e6 / 200.0);
                let t0 = Instant::now();
                let pro = spectral::prony_rates(&case.x, &case.y, 1);
                for _ in 1..200 {
                    let _ = spectral::prony_rates(&case.x, &case.y, 1);
                }
                pro_us.push(t0.elapsed().as_secs_f64() * 1e6 / 200.0);
                if let Some(e) = esp { esp_some += 1; esp_err.push((e[0] - tb).abs()); }
                if let Some(e) = pro { pro_some += 1; pro_err.push((e[0] - tb).abs()); }
            }
        }
        let med_err = |v: &[f64]| if v.is_empty() { f64::NAN } else { median(v) };
        println!(
            "{kind}: estimator med cost esprit {:.2} us (Some {}/20, med|err| {:.1e}), prony {:.2} us (Some {}/20, med|err| {:.1e})",
            median(&esp_us), esp_some, med_err(&esp_err),
            median(&pro_us), pro_some, med_err(&pro_err),
        );

        for &budget_ms in &[5.0f64, 25.0] {
            let (mut pool_b, mut pool_s, mut pool_resc, mut pool_lost) = (Vec::new(), Vec::new(), 0usize, 0usize);
            for near in [true, false] {
                let (mut base_pairs, mut spec_pairs) = (Vec::new(), Vec::new());
                let (mut b_succ, mut s_succ, mut resc, mut lost) = (0usize, 0usize, 0usize, 0usize);
                let (mut b_steps, mut s_steps) = (Vec::new(), Vec::new());
                for &seed in &seeds {
                    let case = gen(near, seed);
                    let b = run_fit(&model, &case, budget_ms, false, reps);
                    let s = run_fit(&model, &case, budget_ms, true, reps);
                    base_pairs.push(b.wall_ms);
                    spec_pairs.push(s.wall_ms);
                    b_steps.push(b.steps as f64);
                    s_steps.push(s.steps as f64);
                    b_succ += b.success as usize;
                    s_succ += s.success as usize;
                    resc += (!b.success && s.success) as usize;
                    lost += (b.success && !s.success) as usize;
                }
                pool_b.extend(base_pairs.iter().copied());
                pool_s.extend(spec_pairs.iter().copied());
                pool_resc += resc;
                pool_lost += lost;
                let ratios: Vec<f64> = base_pairs.iter().zip(&spec_pairs).map(|(b, s)| b / s.max(1e-9)).collect();
                let tot_ratio = base_pairs.iter().sum::<f64>() / spec_pairs.iter().sum::<f64>();
                println!(
                    "{kind} budget {:>4.0}ms {:<4}: default medwall {:8.4}ms steps {:>4.0} gate {}/10 | spec medwall {:8.4}ms steps {:>4.0} gate {}/10 | ratio-of-medians {:.2}x median-ratio {:.2}x total-ratio {:.2}x rescues {} losses {}",
                    budget_ms,
                    if near { "near" } else { "far" },
                    median(&base_pairs), median(&b_steps), b_succ,
                    median(&spec_pairs), median(&s_steps), s_succ,
                    median(&base_pairs) / median(&spec_pairs).max(1e-9),
                    median(&ratios), tot_ratio, resc, lost,
                );
            }
            let pool_ratios: Vec<f64> = pool_b.iter().zip(&pool_s).map(|(b, s)| b / s.max(1e-9)).collect();
            println!(
                "{kind} budget {:>4.0}ms ALL: total-ratio {:.2}x median-ratio {:.2}x rescues {} losses {} (n=20)",
                budget_ms,
                pool_b.iter().sum::<f64>() / pool_s.iter().sum::<f64>(),
                median(&pool_ratios), pool_resc, pool_lost,
            );
        }
        println!();
    }
}
