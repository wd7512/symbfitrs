//! Anderson-acceleration A/B: identical cases under the exact build and under
//! `--features andrsn` (symbfitrs `anderson`). Reports median ms, status,
//! loss, steps (LM steps), nfev (includes Anderson extrapolation evals and
//! VarPro restore evals after rejects), Anderson attempts/accepts/rejects
//! (counter deltas in the andrsn build; 0 otherwise), max|dtheta| vs truth
//! (best-permutation pair error for mixtures), and the gate-target verdict
//! (loss <= 1e-16 AND best-perm param err <= 1e-4).
//! `ANDBENCH_ONLY=<substring>` runs only cases whose name contains it.
//! Lib prototype knobs are env-tunable in the andrsn build only
//! (ANDERSON_K, ANDERSON_MIN_STEPS, ANDERSON_EVERY, ANDERSON_COOLDOWN,
//! ANDERSON_RANK_RTOL, ANDERSON_MAX_ALPHA, ANDERSON_MAX_JUMP,
//! ANDERSON_LAMBDA=rho|reset|keep).
//! Usage: cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin andbench [--features andrsn]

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
    expr: String,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    theta_true: Vec<f64>,
    // Mixture terms are unordered (a_i, b_i) pairs: component-order error is
    // label-sensitive, so gate param error uses a greedy pair matching.
    pairs: bool,
    // Sin mixtures only: (a, b) and (-a, -b) are the same term, so the pair
    // distance also tries the flipped representation (exact fits otherwise
    // report a spurious O(1) param error; exp mixtures must not do this).
    sign_flip: bool,
}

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
        name: format!("sinmix p={p} {}", if near { "near" } else { "far" }),
        expr,
        x,
        y,
        p0,
        theta_true,
        pairs: true,
        sign_flip: true,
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
        name: format!("expmix p={p} {} (control)", if near { "near" } else { "far" }),
        expr,
        x,
        y,
        p0,
        theta_true,
        pairs: true,
        sign_flip: false,
    }
}

fn simple(name: &str, expr: &str, x: Vec<f64>, y: Vec<f64>, p0: Vec<f64>, tt: Vec<f64>) -> Case {
    Case { name: name.into(), expr: expr.into(), x, y, p0, theta_true: tt, pairs: false, sign_flip: false }
}

fn pair_err(params: &[f64], truth: &[f64], sign_flip: bool) -> f64 {
    // Component error of (a, b) against truth pair j, allowing the sin
    // sign-flip equivalence when `sign_flip` holds.
    let comp = |a: f64, b: f64, j: usize| -> f64 {
        let direct = (a - truth[2 * j]).abs().max((b - truth[2 * j + 1]).abs());
        if sign_flip {
            let flipped = (a + truth[2 * j]).abs().max((b + truth[2 * j + 1]).abs());
            direct.min(flipped)
        } else {
            direct
        }
    };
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
            let d = comp(a, b, j);
            if best.is_none_or(|(_, bd)| d < bd) {
                best = Some((j, d));
            }
        }
        let (j, d) = best.expect("unmatched pair");
        used[j] = true;
        worst = worst.max(d);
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

#[cfg(feature = "andrsn")]
fn anderson_snapshot() -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering;
    (
        symbfitrs::solvers::core::ANDERSON_ATTEMPTS.load(Ordering::Relaxed),
        symbfitrs::solvers::core::ANDERSON_ACCEPTS.load(Ordering::Relaxed),
        symbfitrs::solvers::core::ANDERSON_REJECTS.load(Ordering::Relaxed),
        symbfitrs::solvers::core::ANDERSON_SKIPS.load(Ordering::Relaxed),
    )
}

fn run_case(c: &Case) {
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
    let opts = FitOptions { budget_ms: 120_000.0, ..Default::default() };
    let probe = model.fit(data(), &opts).unwrap();
    let reps = if probe.time_ms > 100.0 {
        5
    } else if probe.time_ms > 20.0 {
        7
    } else {
        15
    };
    #[cfg(feature = "andrsn")]
    let (a0, c0, rj0, s0) = anderson_snapshot();
    let mut times = Vec::new();
    let mut last = probe.clone();
    for _ in 0..reps {
        let t0 = Instant::now();
        last = model.fit(data(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    #[cfg(feature = "andrsn")]
    let (a1, c1, rj1, s1) = anderson_snapshot();
    let med = median(times);
    let theta_err = if c.pairs {
        pair_err(&last.params, &c.theta_true, c.sign_flip)
    } else {
        last.params
            .iter()
            .zip(&c.theta_true)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    };
    let gate = last.loss <= 1e-16 && theta_err <= 1e-4;
    #[cfg(feature = "andrsn")]
    let (att, acc, rej, skip) = (
        (a1 - a0) as f64 / reps as f64,
        (c1 - c0) as f64 / reps as f64,
        (rj1 - rj0) as f64 / reps as f64,
        (s1 - s0) as f64 / reps as f64,
    );
    #[cfg(not(feature = "andrsn"))]
    let (att, acc, rej, skip) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    println!(
        "{:<38} {:<7} med {:9.3} ms  {:<10} loss {:12.5e} steps {:>5} nfev {:>5} att {:7.1} acc {:6.1} rej {:6.1} skip {:6.1} max|dth| {:.2e} gate {}",
        c.name, route, med, last.status, last.loss, last.steps, last.nfev, att, acc, rej, skip, theta_err, if gate { "PASS" } else { "fail" }
    );
}

fn main() {
    let mode = if cfg!(feature = "andrsn") { "anderson" } else { "exact" };
    println!("== andbench mode: {mode} (att/acc/rej/skip counters in andrsn build; 0 in exact) ==");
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
            simple("damped osc m5000", "exp(-a*x)*sin(b*x)+c", x, y, vec![0.5, 1.5, 0.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3, 0.4];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
            simple("damped osc m5000 far", "exp(-a*x)*sin(b*x)+c", x, y, vec![0.35, 1.1, -0.6], tt)
        },
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = vec![1.0, 8.0, 19.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[1] * t + tt[2] * t * t + tt[3]).sin()).collect();
            simple("chirp m5000", "a*sin(b*x+c*x^2+d)", x, y, vec![1.05, 8.3, 19.5, 0.35], tt)
        },
        {
            let x = linspace(5000, 0.0, 5.0);
            let tt = vec![1.2, 0.9, 3.0, 0.5];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t).sin() * (tt[2] * t).cos() + tt[3] * t).collect();
            simple("sincos m5000 far", "a*sin(b*x)*cos(c*x)+d*x", x, y, vec![0.8, 0.55, 2.2, 0.35], tt)
        },
        {
            // Pure Full route: every parameter sits inside a transcendental.
            let x = linspace(5000, 0.0, 4.0);
            let tt = vec![2.0, 0.5, 3.0, -0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t + tt[1]).sin() + (tt[2] * t + tt[3]).cos()).collect();
            simple("fulltrig m5000", "sin(a*x+b)+cos(c*x+d)", x, y, vec![1.7, 0.1, 2.6, 0.2], tt)
        },
        {
            let x = linspace(500, 0.0, 4.0);
            let tt = vec![2.0, 0.5, 3.0, -0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t + tt[1]).sin() + (tt[2] * t + tt[3]).cos()).collect();
            simple("fulltrig m500", "sin(a*x+b)+cos(c*x+d)", x, y, vec![1.7, 0.1, 2.6, 0.2], tt)
        },
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = vec![1.2, 0.9, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (-tt[1] * t).exp() + tt[2]).collect();
            simple("exp m5000 far", "a*exp(-b*x)+c", x, y, vec![0.7, 0.25, 0.0], tt)
        },
        {
            let x = linspace(2000, 0.05, 3.0);
            let tt = vec![1.3, 0.7, 0.4, 0.2];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * t.powf(tt[1]) + tt[2] * t + tt[3]).collect();
            simple("pow m2000", "a*x^b+c*x+d", x, y, vec![1.0, 1.2, 0.0, 0.0], tt)
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.5, 1.2, 1.0, 0.3, 0.1];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * libm::erf(tt[1] * t - tt[2]) + tt[3] * t + tt[4]).collect();
            simple("erf m2000", "a*erf(b*x-c)+d*x+e", x, y, vec![1.0, 1.0, 0.5, 0.0, 0.0], tt)
        },
        {
            // Pure Full, heavier fj tape (8 params, 4 sin terms), large m.
            let x = linspace(5000, 0.0, 4.0);
            let tt = vec![2.0, 0.5, 3.0, -0.3, 5.0, 1.1, 7.5, 0.2];
            let y: Vec<f64> = x
                .iter()
                .map(|&t| (tt[0] * t + tt[1]).sin() + (tt[2] * t + tt[3]).sin() + (tt[4] * t + tt[5]).sin() + (tt[6] * t + tt[7]).sin())
                .collect();
            simple("fulltrig8 m5000", "sin(a*x+b)+sin(c*x+d)+sin(e*x+f)+sin(g*x+h)", x, y, vec![1.8, 0.3, 2.7, -0.1, 4.6, 0.9, 7.0, 0.0], tt)
        },
        {
            let x = linspace(20000, 0.0, 4.0);
            let tt = vec![2.0, 0.5, 3.0, -0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t + tt[1]).sin() + (tt[2] * t + tt[3]).cos()).collect();
            simple("fulltrig m20000", "sin(a*x+b)+cos(c*x+d)", x, y, vec![1.7, 0.1, 2.6, 0.2], tt)
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.2, 0.8, 0.7, 2.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t).tanh() + tt[2] * (tt[3] * t).tanh() + tt[4]).collect();
            simple("tanh m2000", "a*tanh(b*x)+c*tanh(d*x)+e", x, y, vec![1.0, 0.6, 0.5, 1.5, 0.0], tt)
        },
    ];
    let only = std::env::var("ANDBENCH_ONLY").unwrap_or_default();
    for c in &cases {
        if only.is_empty() || c.name.contains(&only) {
            run_case(c);
        }
    }
}
