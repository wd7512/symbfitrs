//! A seconds-long solver benchmark over the synthetic families used by `bench/configs/quick.toml`.
//!
//!   cargo run --release --example quickbench -- [--reps 25] [--case exp8] [--binding]
//!
//! Compiling and binding are done once per case; `--binding` re-binds the problem for every
//! repetition too. The report is CSV on stdout: name, median/min ms, nfev, steps, loss, status.

use std::time::Instant;

use symbfitrs::expr::compile;
use symbfitrs::fit::fit_with;
use symbfitrs::problem::Problem;
use symbfitrs::solvers::core::Opts;
use symbfitrs::tracker::Tracker;

struct Case {
    name: String,
    expr: String,
    theta: Vec<f64>,
    start: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
}

fn mixture(kind: &str, p: usize) -> Case {
    let k = p / 2;
    let odd = p % 2 == 1;
    let mut theta = Vec::with_capacity(p);
    let mut terms = Vec::with_capacity(k);
    for i in 0..k {
        // amplitudes and well-separated rates/frequencies, like the Python fixtures
        let a = if i % 2 == 0 { 1.0 } else { -0.85 };
        let a = a / (1.0 + 0.15 * i as f64);
        theta.push(a);
        let b = if kind == "exp" {
            0.4 + 0.55 * i as f64
        } else {
            1.0 + 2.1 * i as f64
        };
        theta.push(b);
        terms.push(if kind == "exp" {
            format!("a{i}*exp(-b{i}*x)")
        } else {
            format!("a{i}*sin(b{i}*x)")
        });
    }
    if odd {
        theta.push(0.2);
        terms.push("0.2".into());
    }
    let expr = terms.join(" + ");
    let x: Vec<f64> = (0..(4 * p).max(64)).map(|i| i as f64 / ((4 * p).max(64) - 1) as f64).collect();
    let y = eval(&expr, &x, &theta);
    let start = theta.iter().enumerate().map(|(i, &t)| t + if i % 3 == 0 { 0.18 } else { -0.12 }).collect();
    Case {
        name: format!("{kind}{p}"),
        expr,
        theta,
        start,
        x,
        y,
    }
}

fn tanh_case(p: usize) -> Case {
    let mut theta = Vec::with_capacity(p);
    let mut terms = Vec::with_capacity(p);
    for i in 0..p {
        let t = if i % 2 == 0 { 1.0 } else { -0.8 } / (1.0 + 0.2 * i as f64);
        theta.push(t);
        let c = i as f64 * std::f64::consts::PI;
        terms.push(if i == 0 { format!("t{i}") } else { format!("t{i}*cos({c:.17}*x)") });
    }
    let expr = format!("tanh(({}) / {:.17})", terms.join(" + "), (p as f64).sqrt());
    let x: Vec<f64> = (0..(4 * p).max(64)).map(|i| i as f64 / ((4 * p).max(64) - 1) as f64).collect();
    let y = eval(&expr, &x, &theta);
    let start = theta.iter().map(|&t| t + 0.3).collect();
    Case {
        name: format!("tanh{p}"),
        expr,
        theta,
        start,
        x,
        y,
    }
}

/// Evaluate a case's expression directly with the library (the case is its own ground truth).
fn eval(expr: &str, x: &[f64], theta: &[f64]) -> Vec<f64> {
    let c = compile(expr, &["x".to_string()], None).unwrap();
    symbfitrs::driver::predict(&c, &[x.to_vec()], theta).unwrap()
}

fn main() {
    let mut reps = 25usize;
    let mut only: Option<String> = None;
    let mut binding = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--reps" => reps = args.next().unwrap().parse().unwrap(),
            "--case" => only = args.next(),
            "--binding" => binding = true,
            "--help" | "-h" => {
                println!("usage: quickbench [--reps N] [--case NAME] [--binding]");
                return;
            }
            _ => panic!("unknown argument {a}"),
        }
    }

    let mut cases = vec![
        mixture("exp", 2),
        mixture("exp", 4),
        mixture("exp", 8),
        mixture("sin", 8),
        mixture("exp", 16),
        mixture("exp", 32),
        mixture("sin", 32),
        tanh_case(8),
        tanh_case(32),
    ];
    if let Some(name) = &only {
        cases.retain(|c| &c.name == name);
        assert!(!cases.is_empty(), "no case {name}");
    }

    println!("case,median_ms,min_ms,nfev,steps,loss,status");
    for case in &cases {
        let c = compile(&case.expr, &["x".to_string()], None).unwrap();
        let data = || (vec![case.x.clone()], case.y.clone());
        let bound = || {
            let (x, y) = data();
            Problem::new(&c, &x, y, None).unwrap()
        };
        // warm up once, then keep one bound problem unless binding is measured
        let mut prob = bound();
        for _ in 0..2 {
            let mut tr = Tracker::new(1_000.0, &[], prob.inv_scale);
            fit_with(&mut prob, &case.start, &mut tr, &Opts::default());
        }
        let mut times = Vec::with_capacity(reps);
        let (mut nfev, mut steps, mut loss, mut status) = (0, 0, 0.0, String::new());
        for _ in 0..reps {
            let t0 = Instant::now();
            let mut tr = Tracker::new(10_000.0, &[], prob.inv_scale);
            if binding {
                let (x, y) = data();
                let mut p = Problem::new(&c, &x, y, None).unwrap();
                let (s, _) = fit_with(&mut p, &case.start, &mut tr, &Opts::default());
                status = format!("{:?}", s);
                nfev = tr.nfev;
                steps = tr.steps;
                loss = tr.best_loss;
            } else {
                let (s, _) = fit_with(&mut prob, &case.start, &mut tr, &Opts::default());
                status = format!("{:?}", s);
                nfev = tr.nfev;
                steps = tr.steps;
                loss = tr.best_loss;
            }
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = times[times.len() / 2];
        let min = times[0];
        println!(
            "{},{median:.4},{min:.4},{nfev},{steps},{loss:.3e},{status}",
            case.name
        );
    }
}
