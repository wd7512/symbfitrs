//! Raw tape-eval and Problem-call timings (same binary, feature-selected policy).
//! Usage: cargo run --release [--features approx|cheap|bhaskara] --bin tapebench

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use symbfitrs::tape::Bound;
use symbfitrs::{compile, trig};

fn timeit(mut f: impl FnMut()) -> f64 {
    f();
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

fn main() {
    let mode = if cfg!(feature = "bhaskara") {
        "bhaskara"
    } else if cfg!(feature = "cheap") {
        "cheap"
    } else if cfg!(feature = "approx") {
        "approx"
    } else if cfg!(feature = "mixedprec") {
        "mixedprec"
    } else if cfg!(feature = "fastall") {
        "fastall"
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
    println!("== tapebench mode: {mode} ==");
    // damped osc, m=5000, Full route tapes f / fj
    let x: Vec<f64> = (0..5000).map(|i| i as f64 * 10.0 / 4999.0).collect();
    let c = compile("exp(-a*x)*sin(b*x)+c", &["x".to_string()], None).unwrap();
    let theta = [0.8, 2.3, 0.4];
    let mut bf = Bound::new(c.f.clone(), std::slice::from_ref(&x), x.len(), 3).unwrap();
    let mut bfj = Bound::new(c.fj.clone(), std::slice::from_ref(&x), x.len(), 3).unwrap();
    let mut out = vec![0.0f64; x.len()];
    let tf = timeit(|| {
        bf.eval(&theta);
        bf.output_into(0, &mut out);
        black_box(out[0]);
    });
    let tfj = timeit(|| {
        bfj.eval(&theta);
        bfj.output_into(0, &mut out);
        black_box(out[0]);
    });
    println!(
        "damped m=5000: f eval {tf:.0} ns ({:.2} ns/elem), fj eval {tfj:.0} ns ({:.2} ns/elem)",
        tf / 5000.0,
        tfj / 5000.0
    );
    // sin_mixture p=50 sep + fj tapes, m=200
    let mut expr = String::new();
    for i in 0..25 {
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*sin(b{i}*x)"));
    }
    let x2: Vec<f64> = (0..200).map(|i| i as f64 / 199.0).collect();
    let c2 = compile(&expr, &["x".to_string()], None).unwrap();
    let th2: Vec<f64> = (0..50).map(|j| if j % 2 == 0 { 1.0 } else { 1.0 + j as f64 }).collect();
    let sep = c2.sep.clone().expect("sep tape");
    let mut bs = Bound::new(sep, std::slice::from_ref(&x2), x2.len(), 50).unwrap();
    let mut bfj2 = Bound::new(c2.fj.clone(), std::slice::from_ref(&x2), x2.len(), 50).unwrap();
    let mut out2 = vec![0.0f64; x2.len()];
    let ts = timeit(|| {
        bs.eval(&th2);
        bs.output_into(0, &mut out2);
        black_box(out2[0]);
    });
    let tfj2 = timeit(|| {
        bfj2.eval(&th2);
        bfj2.output_into(0, &mut out2);
        black_box(out2[0]);
    });
    println!(
        "sinmix p=50 m=200: sep eval {ts:.0} ns ({:.2} ns/elem), fj eval {tfj2:.0} ns ({:.2} ns/elem), fj ops={}",
        ts / 200.0,
        tfj2 / 200.0,
        bfj2.n_dynamic_ops()
    );
    // single sin/cos over m=5000 via tiny programs: sin(a*x), cos(a*x)
    for (label, e) in [("sin(a*x)", "sin(a*x)"), ("cos(a*x)", "cos(a*x)")] {
        let cc = compile(e, &["x".to_string()], None).unwrap();
        let mut b = Bound::new(cc.f.clone(), std::slice::from_ref(&x), x.len(), 1).unwrap();
        let mut out3 = vec![0.0f64; x.len()];
        let t = timeit(|| {
            b.eval(&[2.3]);
            b.output_into(0, &mut out3);
            black_box(out3[0]);
        });
        println!("{label} m=5000: eval {t:.0} ns ({:.2} ns/elem)", t / 5000.0);
        let _ = Arc::new(());
    }
    // single-op tapes m=5000: exp / pow / erf / tanh (sorted x per-op ranges)
    for (label, e, theta, lo, hi) in [
        ("exp(a*x)", "exp(a*x)", vec![-1.5], 0.0, 10.0),
        ("pow(x,b)", "pow(x,b)", vec![1.7], 0.05, 10.0),
        ("erf(a*x)", "erf(a*x)", vec![1.1], -2.0, 2.0),
        ("tanh(a*x)", "tanh(a*x)", vec![1.3], -3.0, 3.0),
    ] {
        let xo: Vec<f64> = (0..5000).map(|i| lo + (hi - lo) * i as f64 / 4999.0).collect();
        let cc = compile(e, &["x".to_string()], None).unwrap();
        let mut b = Bound::new(cc.f.clone(), std::slice::from_ref(&xo), xo.len(), theta.len()).unwrap();
        let mut out3 = vec![0.0f64; xo.len()];
        let t = timeit(|| {
            b.eval(&theta);
            b.output_into(0, &mut out3);
            black_box(out3[0]);
        });
        println!("{label} m=5000: eval {t:.0} ns ({:.2} ns/elem)", t / 5000.0);
    }
    trig::stats_reset();
    let _ = trig::stats_snapshot();
}
