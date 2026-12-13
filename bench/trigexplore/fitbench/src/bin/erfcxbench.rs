//! erfcx / expwerfc op timings, current (continued fraction) vs `erfcxfast`.
//! Usage: cargo run --release --offline [--features erfcxfast] --bin erfcxbench
//!        --manifest-path bench/trigexplore/fitbench/Cargo.toml
//! Panel relevance (audit): erf/erfc appear in <0.5% of the 1065 timed panel
//! cases (TRIG_APPROX_EXPLORATION.md round 3) and the only expwerfc user in
//! the FitBenchmarking corpus is BackToBackExponential (≤5 problems,
//! BENCHMARK_GAPS.md). Even a 2x speedup on all 5 would move a panel
//! geometric mean by 2^(5/1065) - 1 = 0.33%.

use std::hint::black_box;
use std::time::Instant;

use symbfitrs::special::{erfcx, expwerfc};
use symbfitrs::tape::Bound;
use symbfitrs::{compile, Data, FitOptions};

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
        .collect()
}

fn best_ns(n: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..10 {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..20 {
            f();
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / (20.0 * n as f64));
    }
    best
}

fn timeit(mut f: impl FnMut()) -> f64 {
    // Tape-shape timing (m = 5000), ns per whole eval.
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

// Reference continued fraction (same algorithm as the default build), for
// the accuracy column in both modes.
fn erfcx_cf(x: f64) -> f64 {
    const SQRT_PI: f64 = 1.772_453_850_905_516;
    if x < 2.0 {
        return (x * x).exp() * libm::erfc(x);
    }
    let mut k = x;
    let terms = if x >= 8.0 { 12 } else { 80 };
    for n in (1..=terms).rev() {
        k = x + (n as f64 * 0.5) / k;
    }
    1.0 / (SQRT_PI * k)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let mode = if cfg!(feature = "erfcxfast") {
        "erfcx-fast"
    } else {
        "exact (continued fraction)"
    };
    println!("== erfcxbench mode: {mode} ==");
    println!("panel ceiling: <=5/1065 cases use expwerfc; 2x on all 5 bounds a panel geomean gain at {:.3}%",
        (2f64.powf(5.0 / 1065.0) - 1.0) * 100.0);

    // Direct slice maps (tape shape), sorted arguments.
    let n = 100_000;
    for (lo, hi) in [(2.0, 4.0), (4.0, 8.0), (8.0, 26.0), (26.0, 100.0)] {
        let xs = linspace(n, lo, hi);
        let mut out = vec![0.0f64; n];
        let max_rel = xs
            .iter()
            .map(|&x| ((erfcx(x) - erfcx_cf(x)) / erfcx_cf(x)).abs())
            .fold(0.0, f64::max);
        let t_erfcx = best_ns(n, || {
            for (o, &x) in out.iter_mut().zip(&xs) {
                *o = erfcx(x);
            }
            black_box(&out);
        });
        // a = x² - 1.3 keeps exp(a - x²) = exp(-1.3) in the normal range,
        // as in BackToBackExponential's peak region.
        let aa: Vec<f64> = xs.iter().map(|x| x * x - 1.3).collect();
        let t_expw = best_ns(n, || {
            for (o, (&a, &x)) in out.iter_mut().zip(aa.iter().zip(&xs)) {
                *o = expwerfc(a, x);
            }
            black_box(&out);
        });
        println!(
            "x in [{lo:>4}, {hi:>4}]: erfcx {t_erfcx:7.2} ns/elem, expwerfc {t_expw:7.2} ns/elem, max rel vs CF {max_rel:.2e}"
        );
    }

    // Single-op tapes, m = 5000. `expwerfc(a*x*x, b*x)` with a = b² makes
    // the exp argument identically 0. `erfc(a*x)` is a control: the
    // erfcx-fast feature does not touch libm erfc.
    for (label, lo, hi) in [
        ("[2,4]", 2.0, 4.0),
        ("[4,8]", 4.0, 8.0),
        ("[8,26]", 8.0, 26.0),
        ("[26,100]", 26.0, 100.0),
    ] {
        let xs = linspace(5000, lo / hi, 1.0);
        let c = compile("expwerfc(a*x*x,b*x)", &["x".to_string()], None).unwrap();
        let theta = [hi * hi, hi];
        let mut b = Bound::new(c.f.clone(), std::slice::from_ref(&xs), xs.len(), 2).unwrap();
        let mut out = vec![0.0f64; xs.len()];
        let t = timeit(|| {
            b.eval(&theta);
            b.output_into(0, &mut out);
            black_box(out[0]);
        });
        println!(
            "tape expwerfc {label:<9} m=5000: {:.2} ns/elem",
            t / xs.len() as f64
        );
    }
    {
        let xs = linspace(5000, 0.0, 3.0);
        let c = compile("erfc(a*x)", &["x".to_string()], None).unwrap();
        let mut b = Bound::new(c.f.clone(), std::slice::from_ref(&xs), xs.len(), 1).unwrap();
        let mut out = vec![0.0f64; xs.len()];
        let t = timeit(|| {
            b.eval(&[1.1]);
            b.output_into(0, &mut out);
            black_box(out[0]);
        });
        println!(
            "tape erfc(a*x) control m=5000: {:.2} ns/elem",
            t / xs.len() as f64
        );
    }

    // BackToBackExponential (Mantid/FitBenchmarking): the one expwerfc-heavy
    // model class. Tape f/fj timings, then fit-level A/B on synthetic data.
    let expr = "I*A*B/(2*(A+B))*(expwerfc(A/2*(A*S**2+2*(x-X0)),(A*S**2+(x-X0))/(sqrt(2)*S)) \
                + expwerfc(B/2*(B*S**2-2*(x-X0)),(B*S**2-(x-X0))/(sqrt(2)*S)))";
    let tt = [10.0, 1.5, 0.8, 3.0, 0.7];
    let x = linspace(5000, -2.0, 8.0);
    let c = compile(expr, &["x".to_string()], None).unwrap();
    for (which, prog) in [("f", c.f.clone()), ("fj", c.fj.clone())] {
        let mut b = Bound::new(prog, std::slice::from_ref(&x), x.len(), tt.len()).unwrap();
        let n_out = b.n_outputs();
        let mut out = vec![0.0f64; x.len()];
        b.eval(&tt);
        let t = timeit(|| {
            b.eval(&tt);
            for k in 0..n_out {
                b.output_into(k, &mut out);
            }
            black_box(out[0]);
        });
        println!(
            "BtB {which:<3} m=5000: {:.2} ns/elem dyn_ops={}",
            t / x.len() as f64,
            b.n_dynamic_ops()
        );
    }
    let mut b = Bound::new(c.f.clone(), std::slice::from_ref(&x), x.len(), tt.len()).unwrap();
    b.eval(&tt);
    let mut y = vec![0.0f64; x.len()];
    b.output_into(0, &mut y);
    let p0 = vec![8.0, 1.0, 1.0, 2.5, 0.5];
    let opts = FitOptions {
        budget_ms: 60_000.0,
        ..Default::default()
    };
    let model = compile(expr, &["x".to_string()], None).unwrap();
    let data = || Data {
        x: vec![x.clone()],
        y: y.clone(),
        w: None,
        p0: Some(p0.clone()),
    };
    let probe = model.fit(data(), &opts).unwrap();
    let mut times = Vec::new();
    let mut last = probe.clone();
    for _ in 0..15 {
        let t0 = Instant::now();
        last = model.fit(data(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let theta_err = last
        .params
        .iter()
        .zip(&tt)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!(
        "BtB fit med {:8.3} ms  {:<10} loss {:12.5e} steps {:>3} nfev {:>4} max|dtheta| {:.2e}",
        median(times),
        last.status,
        last.loss,
        last.steps,
        last.nfev,
        theta_err
    );
}
