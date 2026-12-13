//! Row-sketch screening A/B: Full-route cases at large m (see
//! docs/plans/TRIG_APPROX_EXPLORATION.md, Round 3 follow-up). The stock
//! fit-bench large-m cases are all VarPro-routed, where v1 sketching is
//! disabled by design; these variants drop the purely-linear term so the
//! fit takes the Full route. One VarPro control and one below-threshold
//! control are included to show the screening counters stay at zero there.
//!
//! Env: SKETCH_VERIFY=1 enables verification mode (every sketch reject is
//! also fully evaluated, unrecorded, to count false rejects; timings in
//! that mode are meaningless). SKETCH_TAPE=1 additionally times
//! Problem::new / full residual / sketch SSE per case.

use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions};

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

fn simple(name: &str, expr: &str, x: Vec<f64>, y: Vec<f64>, p0: Vec<f64>, tt: Vec<f64>) -> Case {
    Case { name: name.into(), expr: expr.into(), x, y, p0, theta_true: tt }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn snap() -> (u64, u64, u64) {
    #[cfg(feature = "sketch")]
    {
        use std::sync::atomic::Ordering;
        (
            symbfitrs::problem::SKETCH_EVALS.load(Ordering::Relaxed),
            symbfitrs::problem::SKETCH_REJECTS.load(Ordering::Relaxed),
            symbfitrs::problem::SKETCH_FALSE_REJECTS.load(Ordering::Relaxed),
        )
    }
    #[cfg(not(feature = "sketch"))]
    {
        (0, 0, 0)
    }
}

fn run_case(c: &Case) {
    let model = compile(&c.expr, &["x".to_string()], None).unwrap();
    let data = || Data {
        x: vec![c.x.clone()],
        y: c.y.clone(),
        w: None,
        p0: Some(c.p0.clone()),
    };
    let opts = FitOptions { budget_ms: 120_000.0, ..Default::default() };
    let (e0, r0, f0) = snap();
    let probe = model.fit(data(), &opts).unwrap();
    let reps = if probe.time_ms > 100.0 { 7 } else { 15 };
    let mut times = Vec::new();
    let mut last = probe;
    for _ in 0..reps {
        let t0 = Instant::now();
        last = model.fit(data(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let (e1, r1, f1) = snap();
    let theta_err = last
        .params
        .iter()
        .zip(&c.theta_true)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!(
        "{:<34} m={:<6} med {:9.3} ms  {:<10} loss {:12.5e} steps {:>4} nfev {:>5} max|dth| {:.2e} sketch_evals {} rejects {} false_rejects {}",
        c.name,
        c.x.len(),
        median(times),
        last.status,
        last.loss,
        last.steps,
        last.nfev,
        theta_err,
        e1 - e0,
        r1 - r0,
        f1 - f0
    );
}

#[cfg(feature = "sketch")]
fn tape_timing(c: &Case) {
    use symbfitrs::problem::Problem;
    let compiled = compile(&c.expr, &["x".to_string()], None).unwrap();
    let reps = 200;
    let t0 = Instant::now();
    for _ in 0..reps {
        let _ = Problem::new(&compiled, vec![c.x.clone()], c.y.clone(), None).unwrap();
    }
    let new_us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
    let mut prob = Problem::new(&compiled, vec![c.x.clone()], c.y.clone(), None).unwrap();
    let mut out = vec![0.0; prob.m];
    let n = 2000;
    let t0 = Instant::now();
    for _ in 0..n {
        std::hint::black_box(prob.residual(&c.p0, &mut out));
    }
    let full_ns = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
    let t0 = Instant::now();
    for _ in 0..n {
        std::hint::black_box(prob.sketch_sse(&c.p0));
    }
    let sub = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
    let m_sub = prob.sketch_sse(&c.p0).map(|(_, k)| k).unwrap_or(0);
    println!(
        "    tape[{:<28}] Problem::new {:8.1} us   full residual {:8.0} ns/elem-row {:7.0} ns/eval | sketch m_sub {:<6} {:7.0} ns/eval (ratio {:.2})",
        c.name,
        new_us,
        full_ns / prob.m as f64,
        full_ns,
        m_sub,
        sub,
        if sub > 0.0 && m_sub > 0 { full_ns / sub } else { 0.0 }
    );
}

#[cfg(not(feature = "sketch"))]
fn tape_timing(_c: &Case) {}

fn main() {
    #[cfg(feature = "sketch")]
    if std::env::var("SKETCH_VERIFY").is_ok() {
        use std::sync::atomic::Ordering;
        symbfitrs::problem::SKETCH_VERIFY_REJECTS.store(true, Ordering::Relaxed);
        println!("== sketchbench: VERIFY mode (false-reject counting; timings meaningless) ==");
    }
    println!(
        "== sketchbench mode: {} ==",
        if cfg!(feature = "sketch") { "sketch-trial" } else { "exact" }
    );
    let verify = std::env::var("SKETCH_VERIFY").is_ok();
    let tape = std::env::var("SKETCH_TAPE").is_ok();
    let cases = vec![
        {
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin()).collect();
            simple("damped-full", "exp(-a*x)*sin(b*x)", x, y, vec![0.5, 1.5], tt)
        },
        {
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin()).collect();
            simple("damped-full-far", "exp(-a*x)*sin(b*x)", x, y, vec![0.1, 6.0], tt)
        },
        {
            let x = linspace(20000, 0.0, 10.0);
            let tt = vec![0.8, 2.3];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin()).collect();
            simple("damped-full m=20000", "exp(-a*x)*sin(b*x)", x, y, vec![0.5, 1.5], tt)
        },
        {
            let x = linspace(500, 0.0, 10.0);
            let tt = vec![0.8, 2.3];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin()).collect();
            simple("damped-full m=500 (below thr)", "exp(-a*x)*sin(b*x)", x, y, vec![0.5, 1.5], tt)
        },
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = vec![8.0, 19.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t + tt[1] * t * t + tt[2]).sin()).collect();
            simple("chirp-full", "sin(b*x+c*x^2+d)", x, y, vec![8.3, 19.5, 0.35], tt)
        },
        {
            let x = linspace(2000, 0.05, 3.0);
            let tt = vec![0.7, 1.3];
            let y: Vec<f64> = x.iter().map(|&t| t.powf(tt[0]) + (tt[1] * t).sin()).collect();
            simple("pow-full", "pow(x,a)+sin(b*x)", x, y, vec![1.2, 1.8], tt)
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.2, 1.0];
            let y: Vec<f64> = x.iter().map(|&t| libm::erf(tt[0] * t - tt[1])).collect();
            simple("erf-full", "erf(a*x-b)", x, y, vec![1.0, 0.5], tt)
        },
        {
            // No amplitude parameters: a*tanh(b*x) would be VarPro-routed
            // (a is linear given b), so this stays on the Full route.
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![0.8, 2.0];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t).tanh() + (tt[1] * t).tanh()).collect();
            simple("tanh-full", "tanh(a*x)+tanh(b*x)", x, y, vec![0.6, 1.5], tt)
        },
        {
            let x = linspace(5000, 0.0, 5.0);
            let tt = vec![0.9, 3.0];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t).sin() * (tt[1] * t).cos()).collect();
            simple("sincos-full", "sin(a*x)*cos(b*x)", x, y, vec![1.2, 2.5], tt)
        },
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = vec![8.0, 19.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t + tt[1] * t * t + tt[2]).sin()).collect();
            simple("chirp-full-far", "sin(b*x+c*x^2+d)", x, y, vec![4.0, 30.0, 2.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin()).collect();
            simple("damped-full-far2", "exp(-a*x)*sin(b*x)", x, y, vec![3.0, 9.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 5.0);
            let tt = vec![0.9, 3.0];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t).sin() * (tt[1] * t).cos()).collect();
            simple("sincos-full-far", "sin(a*x)*cos(b*x)", x, y, vec![4.0, 8.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 20.0);
            let tt = vec![3.0, 7.0];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t).sin() + (tt[1] * t).sin()).collect();
            simple("sinfreq-full-far", "sin(a*x)+sin(b*x)", x, y, vec![1.0, 15.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 5.0);
            let tt = vec![1.5, -1.0];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t).exp() + (tt[1] * t).exp()).collect();
            simple("exp-full-far", "exp(a*x)+exp(b*x)", x, y, vec![-2.0, 2.0], tt)
        },
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = vec![1.5, -1.0];
            let y: Vec<f64> = x.iter().map(|&t| (tt[0] * t).exp() + (tt[1] * t).exp()).collect();
            simple("exp-overflow-far", "exp(a*x)+exp(b*x)", x, y, vec![-3.0, 4.0], tt)
        },
        {
            let x = linspace(5000, -2.0, 2.0);
            let tt = vec![1.0, -0.5, 2.0, 0.8];
            let y: Vec<f64> = x
                .iter()
                .map(|&t| (-tt[0] * (t - tt[1]).powi(2)).exp() + (-tt[2] * (t - tt[3]).powi(2)).exp())
                .collect();
            simple("gauss-full-far", "exp(-a*(x-b)^2)+exp(-c*(x-d)^2)", x, y, vec![5.0, 1.5, 0.2, -1.5], tt)
        },
        {
            // VarPro control: identical to fit-bench's damped osc (linear c).
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3, 0.4];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
            simple("damped-varpro (control)", "exp(-a*x)*sin(b*x)+c", x, y, vec![0.5, 1.5, 0.0], tt)
        },
    ];
    for c in &cases {
        run_case(c);
        if tape && !verify {
            tape_timing(c);
        }
    }
}
