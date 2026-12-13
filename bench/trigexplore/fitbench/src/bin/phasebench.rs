//! Phase-stop audit bench (new file; fitbench main.rs untouched).
//! Same case generators/seeds as ../main.rs. For each case: median timed fit
//! (history off), plus one record_history fit reporting, per loss threshold,
//! first crossing time and history-entry index (accepted-step proxy: every
//! accepted trial records exactly one improving history entry).
//! Build with/without feature `phase-stop` (forwards symbfitrs/phase-stop)
//! for exact-vs-phase A/B. Loss here is Rust MSE (inv_scale = 1/m).

use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * self.next() }
    fn normal(&mut self) -> f64 {
        let u1 = self.next().max(1e-300);
        let u2 = self.next();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

struct Case { name: String, expr: String, x: Vec<f64>, y: Vec<f64>, p0: Vec<f64>, theta_true: Vec<f64> }

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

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
        theta_true.push(a); theta_true.push(b);
        if i > 0 { expr.push('+'); }
        expr.push_str(&format!("a{i}*sin(b{i}*x)"));
    }
    if odd {
        theta_true.push(rng.range(-0.5, 0.5));
        if k > 0 { expr.push('+'); }
        expr.push_str("c");
    }
    let y: Vec<f64> = x.iter().map(|&xi| {
        let mut s = if odd { *theta_true.last().unwrap() } else { 0.0 };
        for i in 0..k { s += theta_true[2 * i] * (theta_true[2 * i + 1] * xi).sin(); }
        s
    }).collect();
    let p0: Vec<f64> = if near {
        theta_true.iter().enumerate().map(|(j, &t)| {
            let width = if j % 2 == 0 && !(odd && j == p - 1) { 3.0 } else if odd && j == p - 1 { 1.0 } else { 4.0 * std::f64::consts::PI - 1.0 };
            t + 0.05 * width * rng.normal()
        }).collect()
    } else {
        theta_true.iter().enumerate().map(|(j, _)| {
            if odd && j == p - 1 { rng.range(-0.5, 0.5) }
            else if j % 2 == 0 { rng.range(-1.5, 1.5) }
            else { rng.range(1.0, 4.0 * std::f64::consts::PI) }
        }).collect()
    };
    Case { name: format!("sin_mixture p={p} {}", if near { "near" } else { "far" }), expr, x, y, p0, theta_true }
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
        theta_true.push(a); theta_true.push(b);
        if i > 0 { expr.push('+'); }
        expr.push_str(&format!("a{i}*exp(-b{i}*x)"));
    }
    let y: Vec<f64> = x.iter().map(|&xi| (0..k).map(|i| theta_true[2 * i] * (-theta_true[2 * i + 1] * xi).exp()).sum()).collect();
    let p0: Vec<f64> = if near {
        theta_true.iter().enumerate().map(|(j, &t)| t + 0.05 * (if j % 2 == 0 { 1.0 } else { 5.7 }) * rng.normal()).collect()
    } else {
        theta_true.iter().enumerate().map(|(j, _)| if j % 2 == 0 { rng.range(0.5, 1.5) } else { rng.range(0.3, 6.0) }).collect()
    };
    Case { name: format!("exp_mixture p={p} {} (control)", if near { "near" } else { "far" }), expr, x, y, p0, theta_true }
}

fn simple(name: &str, expr: &str, x: Vec<f64>, y: Vec<f64>, p0: Vec<f64>, tt: Vec<f64>) -> Case {
    Case { name: name.into(), expr: expr.into(), x, y, p0, theta_true: tt }
}

fn median(mut v: Vec<f64>) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

const THRESHOLDS: [f64; 10] = [1e-6, 1e-10, 1e-12, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18, 1e-20, 1e-24];

fn run_case(c: &Case) {
    let model = compile(&c.expr, &["x".to_string()], None).unwrap();
    let data = || Data { x: vec![c.x.clone()], y: c.y.clone(), w: None, p0: Some(c.p0.clone()) };
    let opts = FitOptions { budget_ms: 120_000.0, record_history: false, ..Default::default() };
    let probe = model.fit(data(), &opts).unwrap();
    let reps = if probe.time_ms > 100.0 { 7 } else { 15 };
    let mut times = Vec::new();
    let mut last = probe.clone();
    for _ in 0..reps {
        let t0 = Instant::now();
        last = model.fit(data(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let med = median(times);
    let theta_err = last.params.iter().zip(&c.theta_true).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    println!("{:<38} med {:9.3} ms  {:<10} loss {:12.5e} steps {:>5} nfev {:>5} max|dtheta| {:.2e}",
        c.name, med, last.status, last.loss, last.steps, last.nfev, theta_err);
    // History run (single): first crossing per threshold.
    let hopts = FitOptions { budget_ms: 120_000.0, record_history: true, ..Default::default() };
    let h = model.fit(data(), &hopts).unwrap();
    let total_hist = h.history_loss.len();
    let total_t = h.history_ms.last().copied().unwrap_or(0.0);
    let mut parts = Vec::new();
    for &th in &THRESHOLDS {
        match h.history_loss.iter().position(|&l| l <= th) {
            Some(i) => parts.push(format!("{th:.0e}: idx {}/{} t {:.3}/{:.3}ms ({:.1}% wasted below)",
                i, total_hist, h.history_ms[i], total_t,
                if total_t > 0.0 { 100.0 * (1.0 - h.history_ms[i] / total_t) } else { 0.0 })),
            None => parts.push(format!("{th:.0e}: -")),
        }
    }
    println!("    hist steps={} nfev={} time_ms={:.3} hist_len={} first_loss={:.3e} | {}", h.steps, h.nfev, h.time_ms, total_hist, h.history_loss.first().copied().unwrap_or(f64::NAN), parts.join("  "));
}

fn main() {
    let mode = if cfg!(feature = "phase-stop") { "phase-stop" } else { "exact" };
    println!("== phasebench mode: {mode} ==");
    let cases = vec![
        sin_mixture(10, true, 11),
        sin_mixture(10, false, 12),
        sin_mixture(50, true, 13),
        sin_mixture(50, false, 14),
        sin_mixture(99, true, 15),
        exp_mixture(50, true, 16),
        {
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3, 0.4];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
            simple("damped osc exp(-a x)sin(b x)+c", "exp(-a*x)*sin(b*x)+c", x, y, vec![0.5, 1.5, 0.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = vec![1.0, 8.0, 19.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[1] * t + tt[2] * t * t + tt[3]).sin()).collect();
            simple("chirp sin(b x + c x^2 + d)", "a*sin(b*x+c*x^2+d)", x, y, vec![1.05, 8.3, 19.5, 0.35], tt)
        },
        {
            let x = linspace(2000, 0.05, 3.0);
            let tt = vec![1.3, 0.7, 0.4, 0.2];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * t.powf(tt[1]) + tt[2] * t + tt[3]).collect();
            simple("a*x^b + cx + d (pow)", "a*x^b+c*x+d", x, y, vec![1.0, 1.2, 0.0, 0.0], tt)
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.5, 1.2, 1.0, 0.3, 0.1];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * libm::erf(tt[1] * t - tt[2]) + tt[3] * t + tt[4]).collect();
            simple("a*erf(bx-c)+dx+e (erf)", "a*erf(b*x-c)+d*x+e", x, y, vec![1.0, 1.0, 0.5, 0.0, 0.0], tt)
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.2, 0.8, 0.7, 2.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t).tanh() + tt[2] * (tt[3] * t).tanh() + tt[4]).collect();
            simple("a*tanh(bx)+c*tanh(dx)+e", "a*tanh(b*x)+c*tanh(d*x)+e", x, y, vec![1.0, 0.6, 0.5, 1.5, 0.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 5.0);
            let tt = vec![1.2, 0.9, 3.0, 0.5];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t).sin() * (tt[2] * t).cos() + tt[3] * t).collect();
            simple("a*sin(bx)*cos(cx)+dx", "a*sin(b*x)*cos(c*x)+d*x", x, y, vec![1.0, 1.2, 2.5, 0.4], tt)
        },
    ];
    for c in &cases { run_case(c); }
}
