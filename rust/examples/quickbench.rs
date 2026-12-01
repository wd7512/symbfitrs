//! A seconds-long solver benchmark over the synthetic families used by `bench/configs/quick.toml`.
//!
//!   cargo run --profile quick --example quickbench -- [--reps 25] [--case exp8] [--binding]
//!                                                    [--budget-ms 25] [--json]
//!
//! Compiling and binding are done once per case; `--binding` re-binds the problem for every
//! repetition too. The report is CSV on stdout by default, or JSON with `--json`: name,
//! median/min ms, nfev, steps, loss, status.

use std::time::Instant;

use serde_json::json;
use symbfitrs::expr::compile;
use symbfitrs::fit::fit_with;
use symbfitrs::problem::Problem;
use symbfitrs::solvers::core::Opts;
use symbfitrs::tracker::Tracker;

struct Case {
    name: String,
    expr: String,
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
    let x: Vec<f64> = (0..(4 * p).max(64))
        .map(|i| i as f64 / ((4 * p).max(64) - 1) as f64)
        .collect();
    let y = eval(&expr, &x, &theta);
    let start = theta
        .iter()
        .enumerate()
        .map(|(i, &t)| t + if i % 3 == 0 { 0.18 } else { -0.12 })
        .collect();
    Case {
        name: format!("{kind}{p}"),
        expr,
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
        terms.push(if i == 0 {
            format!("t{i}")
        } else {
            format!("t{i}*cos({c:.17}*x)")
        });
    }
    let expr = format!("tanh(({}) / {:.17})", terms.join(" + "), (p as f64).sqrt());
    let x: Vec<f64> = (0..(4 * p).max(64))
        .map(|i| i as f64 / ((4 * p).max(64) - 1) as f64)
        .collect();
    let y = eval(&expr, &x, &theta);
    let start = theta.iter().map(|&t| t + 0.3).collect();
    Case {
        name: format!("tanh{p}"),
        expr,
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

struct Args {
    reps: usize,
    only: Option<String>,
    binding: bool,
    budget_ms: f64,
    json: bool,
}

fn parse_args() -> Args {
    let mut args = Args {
        reps: 25,
        only: None,
        binding: false,
        budget_ms: 10_000.0,
        json: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--reps" => {
                args.reps = it
                    .next()
                    .expect("--reps needs a value")
                    .parse()
                    .expect("--reps")
            }
            "--case" => args.only = it.next(),
            "--binding" => args.binding = true,
            "--budget-ms" => {
                args.budget_ms = it
                    .next()
                    .expect("--budget-ms needs a value")
                    .parse()
                    .expect("--budget-ms")
            }
            "--json" => args.json = true,
            "--help" | "-h" => {
                println!("usage: quickbench [--reps N] [--case NAME] [--binding] [--budget-ms MS] [--json]");
                std::process::exit(0);
            }
            _ => panic!("unknown argument {a}"),
        }
    }
    args
}

fn main() {
    let args = parse_args();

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
    if let Some(name) = &args.only {
        cases.retain(|c| &c.name == name);
        assert!(!cases.is_empty(), "no case {name}");
    }

    if !args.json {
        println!("case,median_ms,min_ms,nfev,steps,loss,status");
    }
    let mut out = Vec::with_capacity(cases.len());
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
        let mut times = Vec::with_capacity(args.reps);
        let (mut nfev, mut steps, mut loss, mut status) = (0, 0, 0.0, String::new());
        for _ in 0..args.reps {
            let t0 = Instant::now();
            let mut tr = Tracker::new(args.budget_ms, &[], prob.inv_scale);
            if args.binding {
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
        if args.json {
            out.push(json!({
                "name": case.name,
                "median_ms": median,
                "min_ms": min,
                "nfev": nfev,
                "steps": steps,
                "loss": loss,
                "status": status,
            }));
        } else {
            println!(
                "{},{median:.4},{min:.4},{nfev},{steps},{loss:.3e},{status}",
                case.name
            );
        }
    }
    if args.json {
        let doc = json!({
            "suite": "quick-micro",
            "reps": args.reps,
            "budget_ms": args.budget_ms,
            "binding": args.binding,
            "cases": out,
        });
        println!("{}", serde_json::to_string_pretty(&doc).unwrap());
    }
}
