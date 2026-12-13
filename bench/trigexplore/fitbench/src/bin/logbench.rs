//! Fast-log tape + fit-level A/B (round 3): single-op `log(a*x)` /
//! `log(1+a*x)` tapes at m=5000, then log-heavy fits via the public
//! `Model::fit`. Run the exact build and the `fastlog` build and compare.
//! Usage: cargo run --release [--features fastlog] --bin logbench
//!        --manifest-path bench/trigexplore/fitbench/Cargo.toml

use std::hint::black_box;
use std::time::Instant;

use symbfitrs::tape::Bound;
use symbfitrs::{compile, Data, FitOptions};

fn timeit(mut f: impl FnMut()) -> f64 {
    for _ in 0..200 {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..9 {
        let t0 = Instant::now();
        for _ in 0..200 {
            f();
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / 200.0);
    }
    best
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn tape_case(label: &str, expr: &str, theta: &[f64], x: &[f64], expected: impl Fn(f64) -> f64) {
    let c = compile(expr, &["x".to_string()], None).unwrap();
    let xv = x.to_vec();
    let mut b = Bound::new(c.f.clone(), std::slice::from_ref(&xv), x.len(), theta.len()).unwrap();
    let mut out = vec![0.0f64; x.len()];
    b.eval(theta);
    b.output_into(0, &mut out);
    let max_err = out.iter().zip(x.iter()).map(|(&o, &xi)| (o - expected(xi)).abs()).fold(0.0, f64::max);
    let t = timeit(|| {
        b.eval(theta);
        b.output_into(0, &mut out);
        black_box(out[0]);
    });
    println!(
        "{label:<28} m=5000 eval {t:.0} ns ({:.2} ns/elem) dyn_ops={} max|err vs libm| {:.3e}",
        t / x.len() as f64,
        b.n_dynamic_ops(),
        max_err,
    );
}

fn fit_case(name: &str, expr: &str, x: Vec<f64>, y: Vec<f64>, p0: Vec<f64>, tt: &[f64]) {
    let model = compile(expr, &["x".to_string()], None).unwrap();
    let opts = FitOptions { budget_ms: 60_000.0, ..Default::default() };
    let data = || Data { x: vec![x.clone()], y: y.clone(), w: None, p0: Some(p0.clone()) };
    let probe = model.fit(data(), &opts).unwrap();
    let mut times = Vec::new();
    let mut last = probe.clone();
    for _ in 0..15 {
        let t0 = Instant::now();
        last = model.fit(data(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let theta_err = last.params.iter().zip(tt).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    println!(
        "{name:<36} med {:8.3} ms  {:<10} loss {:12.5e} steps {:>3} nfev {:>4} max|dtheta| {:.2e}",
        median(times), last.status, last.loss, last.steps, last.nfev, theta_err
    );
    let _ = &probe;
}

fn main() {
    let mode = if cfg!(feature = "fastlog") { "fast-log" } else { "exact" };
    println!("== logbench mode: {mode} ==");
    // Single-op tapes, m=5000 sorted x (tapebench shape).
    let x1 = linspace(5000, 0.05, 3.0);
    tape_case("log(a*x)", "log(a*x)", &[1.3], &x1, |xi| (1.3 * xi).ln());
    let x2 = linspace(5000, 0.0, 3.0);
    tape_case("log(1+a*x)", "log(1+a*x)", &[0.7], &x2, |xi| (1.0 + 0.7 * xi).ln());
    // F/J tapes of the fit models below (fj carries no Log for these shapes).
    for (label, expr, theta) in [
        ("a*log(1+b*x)+c", "a*log(1+b*x)+c", vec![1.2, 0.7, 0.3]),
        ("a*log(b*x)+c", "a*log(b*x)+c", vec![1.4, 0.9, -0.2]),
    ] {
        let x = if expr.contains("1+") { linspace(5000, 0.0, 3.0) } else { linspace(5000, 0.05, 3.0) };
        let c = compile(expr, &["x".to_string()], None).unwrap();
        for (which, prog) in [("f", c.f.clone()), ("fj", c.fj.clone())] {
            let mut b = Bound::new(prog, std::slice::from_ref(&x), x.len(), theta.len()).unwrap();
            let n_out = b.n_outputs();
            let mut out = vec![0.0f64; x.len()];
            let t = timeit(|| {
                b.eval(&theta);
                for k in 0..n_out {
                    b.output_into(k, &mut out);
                }
                black_box(out[0]);
            });
            println!(
                "{label} {which:<3} m=5000 eval {t:.0} ns ({:.2} ns/elem) dyn_ops={}",
                t / x.len() as f64,
                b.n_dynamic_ops(),
            );
        }
    }
    // Fit-level A/B on log-heavy models, m=5000 noiseless data.
    let x = linspace(5000, 0.0, 3.0);
    let tt = [1.2, 0.7, 0.3];
    let y: Vec<f64> = x.iter().map(|&t| tt[0] * (0.7 * t).ln_1p() + tt[2]).collect();
    fit_case("a*log(1+b*x)+c", "a*log(1+b*x)+c", x, y, vec![1.0, 0.5, 0.0], &tt);
    let x = linspace(5000, 0.05, 3.0);
    let tt = [1.4, 0.9, -0.2];
    let y: Vec<f64> = x.iter().map(|&t| tt[0] * (0.9 * t).ln() + tt[2]).collect();
    fit_case("a*log(b*x)+c", "a*log(b*x)+c", x, y, vec![1.0, 0.7, 0.0], &tt);
}
