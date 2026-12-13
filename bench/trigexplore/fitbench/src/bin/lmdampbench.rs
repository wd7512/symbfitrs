//! LM damping-schedule sweep A/B: identical cases under the exact
//! (baseline damping) build and under `--features lmdamp`, where the
//! schedule is selected per process by the library env knobs
//! (`LMDAMP=<preset>[+<preset>...]`, `LMDAMP_TAU`, `LMDAMP_ACCEPT_FLOOR`,
//! `LMDAMP_ACCEPT_DIV`, `LMDAMP_REJECT_MULT`, `LMDAMP_GROWTH_CAP`,
//! `LMDAMP_NU_CAP`, `LMDAMP_RESET_AFTER`; see `src/solvers/core.rs`).
//! Presets: baseline, marquardt10, marquardt10_3, marquardt3, nielsen,
//! growthcap4, shrink01, tau1e-6, tau1e-3, tau1e-1, reset3 (reset2/reset5).
//! Reports median ms, status, loss, steps, nfev, max|dtheta| (greedy
//! pair matching for mixtures) and the gate verdict (loss <= 1e-16 AND
//! param err <= 1e-4), per case class (crawl / few-step / stationary).
//! Usage: cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin lmdampbench [--features lmdamp]
//! Env: LMDAMPBENCH_ONLY=<substring> runs only matching cases;
//! LMDAMPBENCH_REPS=<n> overrides the adaptive rep count;
//! LMDAMPBENCH_BUDGET_MS=<ms> per-fit budget (default 10000);
//! LMDAMPBENCH_SEED_SHIFT=<n> shifts every mixture seed by n (default 0).

use std::time::Instant;

use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions};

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
    class: &'static str,
    expr: String,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    theta_true: Vec<f64>,
    pairs: bool,
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn sin_mixture(p: usize, near: bool, seed: u64, class: &'static str) -> Case {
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
        name: format!("sinmix p={p} {}", if near { "near" } else { "far" }),
        class,
        expr,
        x,
        y,
        p0,
        theta_true,
        pairs: true,
    }
}

fn exp_mixture(p: usize, near: bool, seed: u64, class: &'static str) -> Case {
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
        name: format!("expmix p={p} {} (control)", if near { "near" } else { "far" }),
        class,
        expr,
        x,
        y,
        p0,
        theta_true,
        pairs: true,
    }
}

fn simple(
    name: &str,
    class: &'static str,
    expr: &str,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    tt: Vec<f64>,
) -> Case {
    Case {
        name: name.into(),
        class,
        expr: expr.into(),
        x,
        y,
        p0,
        theta_true: tt,
        pairs: false,
    }
}

fn pair_err(params: &[f64], truth: &[f64]) -> f64 {
    let npairs = truth.len() / 2;
    let mut used = vec![false; npairs];
    let mut worst = 0.0f64;
    for i in 0..npairs {
        let (a, b) = (params[2 * i], params[2 * i + 1]);
        let mut best: Option<(usize, f64)> = None;
        for j in 0..npairs {
            if used[j] {
                continue;
            }
            let d = (a - truth[2 * j]).abs() + (b - truth[2 * j + 1]).abs();
            if best.is_none_or(|(_, bd)| d < bd) {
                best = Some((j, d));
            }
        }
        let (j, _) = best.expect("unmatched pair");
        used[j] = true;
        worst = worst.max((a - truth[2 * j]).abs()).max((b - truth[2 * j + 1]).abs());
    }
    if truth.len() % 2 == 1 {
        worst = worst.max((params[truth.len() - 1] - truth[truth.len() - 1]).abs());
    }
    worst
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn run_case(c: &Case, budget_ms: f64, reps_env: Option<usize>) {
    let model = compile(&c.expr, &["x".to_string()], None).unwrap();
    let route = {
        let prob = Problem::new(&model, vec![c.x.clone()], c.y.clone(), None).unwrap();
        if prob.nonlin.is_empty() {
            "linear"
        } else if prob.lin.is_empty() {
            "full"
        } else {
            "varpro"
        }
    };
    let data = || Data {
        x: vec![c.x.clone()],
        y: c.y.clone(),
        w: None,
        p0: Some(c.p0.clone()),
    };
    let opts = FitOptions { budget_ms, ..Default::default() };
    let probe = model.fit(data(), &opts).unwrap();
    let reps = reps_env.unwrap_or(if probe.time_ms > 500.0 {
        3
    } else if probe.time_ms > 100.0 {
        7
    } else {
        15
    });
    let mut times = Vec::new();
    let mut last = probe;
    for _ in 0..reps {
        let t0 = Instant::now();
        last = model.fit(data(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let med = median(times);
    let theta_err = if c.pairs {
        pair_err(&last.params, &c.theta_true)
    } else {
        last.params
            .iter()
            .zip(&c.theta_true)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    };
    let gate = last.loss <= 1e-16 && theta_err <= 1e-4;
    println!(
        "{:<38} {:<10} {:<7} med {:9.3} ms (x{reps}) {:<10} loss {:12.5e} steps {:>6} nfev {:>6} max|dth| {:.2e} gate {}",
        c.name, c.class, route, med, last.status, last.loss, last.steps, last.nfev, theta_err, if gate { "PASS" } else { "fail" }
    );
}

fn main() {
    let mode = if cfg!(feature = "lmdamp") { "lm-damping" } else { "exact(LM)" };
    println!("== lmdampbench mode: {mode} ==");
    println!("gate: loss<=1e-16 AND param-err<=1e-4 (pair-matched for mixtures). Classes: crawl = sinmix p=10 near/far (thousands of baseline steps); few-step = panel-like cases converging in a handful of steps; stationary = chirp (local min, gate fails in every arm).");
    let variant_env: Vec<String> = [
        "LMDAMP",
        "LMDAMP_TAU",
        "LMDAMP_ACCEPT_FLOOR",
        "LMDAMP_ACCEPT_DIV",
        "LMDAMP_REJECT_MULT",
        "LMDAMP_GROWTH_CAP",
        "LMDAMP_NU_CAP",
        "LMDAMP_RESET_AFTER",
    ]
    .iter()
    .filter_map(|k| std::env::var(k).ok().map(|v| format!("{k}={v}")))
    .collect();
    println!(
        "variant env: {}",
        if variant_env.is_empty() {
            "(none: build defaults)".to_string()
        } else {
            variant_env.join(" ")
        }
    );
    let only = std::env::var("LMDAMPBENCH_ONLY").unwrap_or_default();
    let budget_ms: f64 = std::env::var("LMDAMPBENCH_BUDGET_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10_000.0);
    let reps_env: Option<usize> = std::env::var("LMDAMPBENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok());
    let seed_shift: u64 = std::env::var("LMDAMPBENCH_SEED_SHIFT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let cases = vec![
        sin_mixture(10, true, 11 + seed_shift, "crawl"),
        sin_mixture(10, false, 12 + seed_shift, "crawl"),
        sin_mixture(50, true, 13 + seed_shift, "few-step"),
        sin_mixture(50, false, 14 + seed_shift, "few-step"),
        sin_mixture(99, true, 15 + seed_shift, "few-step"),
        exp_mixture(50, true, 16 + seed_shift, "few-step"),
        {
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3, 0.4];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
            simple("damped osc m5000", "few-step", "exp(-a*x)*sin(b*x)+c", x, y, vec![0.5, 1.5, 0.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3, 0.4];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
            simple("damped osc m5000 far", "few-step", "exp(-a*x)*sin(b*x)+c", x, y, vec![0.35, 1.1, -0.6], tt)
        },
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = vec![1.0, 8.0, 19.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[1] * t + tt[2] * t * t + tt[3]).sin()).collect();
            simple("chirp m5000 (local min)", "stationary", "a*sin(b*x+c*x^2+d)", x, y, vec![1.05, 8.3, 19.5, 0.35], tt)
        },
        {
            let x = linspace(5000, 0.0, 4.0);
            let tt = vec![1.2, 0.9, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (-tt[1] * t).exp() + tt[2]).collect();
            simple("exp m5000 far", "few-step", "a*exp(-b*x)+c", x, y, vec![0.7, 0.25, 0.0], tt)
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.5, 1.2, 1.0, 0.3, 0.1];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * libm::erf(tt[1] * t - tt[2]) + tt[3] * t + tt[4]).collect();
            simple("erf m2000", "few-step", "a*erf(b*x-c)+d*x+e", x, y, vec![1.0, 1.0, 0.5, 0.0, 0.0], tt)
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.2, 0.8, 0.7, 2.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t).tanh() + tt[2] * (tt[3] * t).tanh() + tt[4]).collect();
            simple("tanh m2000", "few-step", "a*tanh(b*x)+c*tanh(d*x)+e", x, y, vec![1.0, 0.6, 0.5, 1.5, 0.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 5.0);
            let tt = vec![1.2, 0.9, 3.0, 0.5];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t).sin() * (tt[2] * t).cos() + tt[3] * t).collect();
            simple("sincos m5000 far", "few-step", "a*sin(b*x)*cos(c*x)+d*x", x, y, vec![0.8, 0.55, 2.2, 0.35], tt)
        },
    ];
    for c in &cases {
        if !only.is_empty() && !c.name.contains(&only) {
            continue;
        }
        run_case(c, budget_ms, reps_env);
    }
}
