//! Fused SinCos A/B: raw tape timings (m=5000) + fit-level spot checks.
//! Same binary under both builds; compare exact vs `--features fusedsincos`:
//!   cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin sincosbench
//!   cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --features fusedsincos --bin sincosbench

use std::hint::black_box;
use std::time::Instant;

use symbfitrs::tape::Bound;
use symbfitrs::{compile, Data, FitOptions};

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn timeit(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..9 {
        let t0 = Instant::now();
        for _ in 0..reps {
            f();
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / reps as f64);
    }
    best
}

fn tape_row(label: &str, expr: &str, x: &[f64], theta: &[f64], fj: bool, reps: usize) {
    let c = compile(expr, &["x".to_string()], None).unwrap();
    let prog = if fj { c.fj.clone() } else { c.f.clone() };
    let mut b = Bound::new(prog, std::slice::from_ref(&x.to_vec()), x.len(), theta.len()).unwrap();
    let mut out = vec![0.0f64; x.len()];
    let t = timeit(reps, || {
        b.eval(theta);
        b.output_into(0, &mut out);
        black_box(out[0]);
    });
    println!(
        "{label:<38} ops={:<4} eval {:9.0} ns  {:6.2} ns/elem",
        b.n_dynamic_ops(),
        t,
        t / x.len() as f64
    );
}

fn fit_spot(label: &str, expr: &str, x: Vec<f64>, y: Vec<f64>, p0: Vec<f64>) {
    let model = compile(expr, &["x".to_string()], None).unwrap();
    let make = || Data { x: vec![x.clone()], y: y.clone(), w: None, p0: Some(p0.clone()) };
    let opts = FitOptions { ..Default::default() };
    let probe = model.fit(make(), &opts).unwrap();
    let reps = if probe.time_ms > 100.0 { 7 } else { 15 };
    let mut times = Vec::new();
    let mut last = probe.clone();
    for _ in 0..reps {
        let t0 = Instant::now();
        last = model.fit(make(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "fit {label:<32} med {:9.3} ms  loss {:12.5e} steps {:>4} nfev {:>5} status {:?}",
        times[times.len() / 2],
        last.loss,
        last.steps,
        last.nfev,
        last.status
    );
}

fn main() {
    let mode = if cfg!(feature = "fusedsincos") { "fused-sincos" } else { "exact" };
    println!("== sincosbench mode: {mode} ==");
    let x = linspace(5000, 0.0, 10.0);
    tape_row("damped f", "exp(-a*x)*sin(b*x)+c", &x, &[0.8, 2.3, 0.4], false, 200);
    tape_row("damped fj", "exp(-a*x)*sin(b*x)+c", &x, &[0.8, 2.3, 0.4], true, 200);
    tape_row("a*sin(b*x)+c fj", "a*sin(b*x)+c", &x, &[1.2, 2.3, 0.4], true, 200);
    tape_row("sin(b*x) fj (control, pairs)", "sin(b*x)", &x, &[2.3], true, 200);
    tape_row("sin(b*x)+cos(b*x) f (control)", "sin(b*x)+cos(b*x)", &x, &[2.3], false, 200);
    // sinmix p=50 fj tape at m=5000 (25 sin terms)
    let mut expr = String::new();
    for i in 0..25 {
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*sin(b{i}*x)"));
    }
    let x1 = linspace(5000, 0.0, 1.0);
    let th: Vec<f64> = (0..50).map(|j| if j % 2 == 0 { 1.0 } else { 1.0 + j as f64 }).collect();
    tape_row("sinmix p50 fj", &expr, &x1, &th, true, 20);
    let th8: Vec<f64> = (0..16).map(|j| if j % 2 == 0 { 1.0 } else { 1.0 + j as f64 }).collect();
    let mut expr8 = String::new();
    for i in 0..8 {
        if i > 0 {
            expr8.push('+');
        }
        expr8.push_str(&format!("a{i}*sin(b{i}*x)"));
    }
    tape_row("sinmix p16 fj", &expr8, &x1, &th8, true, 50);

    // Fit spot checks.
    let xf = linspace(5000, 0.0, 10.0);
    let tt = [0.8, 2.3, 0.4];
    let y: Vec<f64> = xf.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
    fit_spot("damped osc m5000", "exp(-a*x)*sin(b*x)+c", xf, y, vec![0.5, 1.5, 0.0]);
    // sinmix p=8, near start (deterministic stratified truth + fixed offsets)
    let k = 4usize;
    let xs = linspace(64, 0.0, 1.0);
    let mut truth = Vec::new();
    let mut expr = String::new();
    for i in 0..k {
        let a = if i % 2 == 0 { 1.0 } else { -1.0 } * (0.7 + 0.13 * i as f64);
        let b = 1.0 + (4.0 * std::f64::consts::PI - 1.0) * (i as f64 + 0.37) / k as f64;
        truth.push(a);
        truth.push(b);
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*sin(b{i}*x)"));
    }
    let y: Vec<f64> = xs
        .iter()
        .map(|&xi| (0..k).map(|i| truth[2 * i] * (truth[2 * i + 1] * xi).sin()).sum())
        .collect();
    let p0: Vec<f64> = truth
        .iter()
        .enumerate()
        .map(|(j, &t)| {
            let w = if j % 2 == 0 { 3.0 } else { 4.0 * std::f64::consts::PI - 1.0 };
            t + 0.05 * w * ((j as f64) * 1.7).sin()
        })
        .collect();
    fit_spot("sinmix p8 near (m64)", &expr, xs, y, p0);
}
