//! Fit-level A/B: identical problems fitted by the exact build and by each
//! trig-approximation feature build. Reports median wall time, status, loss,
//! steps, nfev, argument-magnitude histogram, and a tape-eval time share.
//! Usage: cargo run --release [--features approx|cheap|bhaskara]

use std::time::Instant;

use symbfitrs::{compile, trig, Data, FitOptions};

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
                let width = if j % 2 == 0 && !(odd && j == p - 1) { 3.0 } else if odd && j == p - 1 { 1.0 } else { 4.0 * std::f64::consts::PI - 1.0 };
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

fn simple(name: &str, expr: &str, x: Vec<f64>, y: Vec<f64>, p0: Vec<f64>, tt: Vec<f64>) -> Case {
    Case { name: name.into(), expr: expr.into(), x, y, p0, theta_true: tt }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn load_p0s(path: &str) -> std::collections::HashMap<String, Vec<f64>> {
    let mut map = std::collections::HashMap::new();
    if let Ok(text) = std::fs::read_to_string(path) {
        for line in text.lines() {
            let mut it = line.split('\t');
            if let (Some(name), Some(params)) = (it.next(), it.next()) {
                let v: Vec<f64> = params.split(',').filter_map(|s| s.parse().ok()).collect();
                if !v.is_empty() {
                    map.insert(name.to_string(), v);
                }
            }
        }
    }
    map
}

fn run_case(c: &Case, p0_override: &std::collections::HashMap<String, Vec<f64>>) {
    let model = compile(&c.expr, &["x".to_string()], None).unwrap();
    let p0 = p0_override.get(&c.name).cloned().unwrap_or_else(|| c.p0.clone());
    let data = || Data {
        x: vec![c.x.clone()],
        y: c.y.clone(),
        w: None,
        p0: Some(p0.clone()),
    };
    let budget_ms: f64 = std::env::var("FITBENCH_BUDGET_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(120_000.0);
    let opts = FitOptions { budget_ms, ..Default::default() };
    // probe once for reps/status
    let probe = model.fit(data(), &opts).unwrap();
    let reps = if probe.time_ms > 100.0 { 7 } else { 15 };
    trig::stats_reset();
    let mut times = Vec::new();
    let mut last = probe.clone();
    for _ in 0..reps {
        let t0 = Instant::now();
        last = model.fit(data(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let med = median(times);
    let hist = trig::stats_snapshot();
    let hist_total: u64 = hist.iter().sum();
    // true-model loss of returned params (exact sin): refit-free check via theta distance
    let theta_err = last
        .params
        .iter()
        .zip(&c.theta_true)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!(
        "{:<38} med {:9.3} ms  {:<10} loss {:12.5e} steps {:>4} nfev {:>5} max|dtheta| {:.2e}",
        c.name, med, last.status, last.loss, last.steps, last.nfev, theta_err
    );
    if let Ok(path) = std::env::var("FITBENCH_OUT") {
        use std::io::Write;
        let params: Vec<String> = last.params.iter().map(|v| format!("{v:.17e}")).collect();
        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(&path) {
            let _ = writeln!(f, "{}\t{}\t{:e}", c.name, params.join(","), last.loss);
        }
    }
    if hist_total > 0 {
        let labels = ["<.01", ".01-pi/4", "pi/4-pi", "pi-4pi", "4pi-100", "100-1e4", "1e4-1e6", ">1e6/inf"];
        print!("    arg hist:");
        for (l, n) in labels.iter().zip(&hist) {
            print!(" {l}={:.1}%", 100.0 * *n as f64 / hist_total as f64);
        }
        println!();
    }
    let _ = &hist;
}

fn main() {
    let mode = if cfg!(feature = "bhaskara") {
        "bhaskara"
    } else if cfg!(feature = "cheap") {
        "cheap(taylor5)"
    } else if cfg!(feature = "approx") {
        "approx(taylor7/8)"
    } else if cfg!(feature = "mixedprec") {
        "mixedprec(f32 factor)"
    } else if cfg!(feature = "fastall") {
        "fastall(exp+pow+erf+tanh)"
    } else if cfg!(feature = "fastexp") {
        "fast-exp"
    } else if cfg!(feature = "fastpow") {
        "fast-pow"
    } else if cfg!(feature = "fasterf") {
        "fast-erf"
    } else if cfg!(feature = "fasttanh") {
        "fast-tanh"
    } else {
        "exact"
    };
    println!("== fit-bench mode: {mode} ==");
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
            let y: Vec<f64> = x
                .iter()
                .map(|&t| tt[0] * libm::erf(tt[1] * t - tt[2]) + tt[3] * t + tt[4])
                .collect();
            simple("a*erf(bx-c)+dx+e (erf)", "a*erf(b*x-c)+d*x+e", x, y, vec![1.0, 1.0, 0.5, 0.0, 0.0], tt)
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.2, 0.8, 0.7, 2.0, 0.3];
            let y: Vec<f64> = x
                .iter()
                .map(|&t| tt[0] * (tt[1] * t).tanh() + tt[2] * (tt[3] * t).tanh() + tt[4])
                .collect();
            simple("a*tanh(bx)+c*tanh(dx)+e", "a*tanh(b*x)+c*tanh(d*x)+e", x, y, vec![1.0, 0.6, 0.5, 1.5, 0.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 5.0);
            let tt = vec![1.2, 0.9, 3.0, 0.5];
            let y: Vec<f64> = x
                .iter()
                .map(|&t| tt[0] * (tt[1] * t).sin() * (tt[2] * t).cos() + tt[3] * t)
                .collect();
            simple("a*sin(bx)*cos(cx)+dx", "a*sin(b*x)*cos(c*x)+d*x", x, y, vec![1.0, 1.2, 2.5, 0.4], tt)
        },
    ];
    let overrides = std::env::var("FITBENCH_IN")
        .map(|p| load_p0s(&p))
        .unwrap_or_default();
    for c in &cases {
        run_case(c, &overrides);
    }
}
