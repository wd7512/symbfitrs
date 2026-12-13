//! Tiled trivial-op fusion: tape-eval and fit-level A/B.
//! Same binary in both builds; the feature selects the tape evaluator:
//!   cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin fusebench
//!   cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --features fuse --bin fusebench
//! Tape timings are Bound-level (eval + output_into(0), like tapebench);
//! printed output hashes/params are for cross-build bit-identity checks.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use symbfitrs::tape::{Bin, Bound, Op, Program};
use symbfitrs::{compile, Data, FitOptions};

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    if n == 1 {
        return vec![lo];
    }
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn hash_out(out: &[f64]) -> String {
    let mut h: u64 = 0;
    for &v in out {
        h = h.wrapping_add(v.to_bits().rotate_left(5));
    }
    format!("{h:016x}")
}

/// Best-of-5 calibrated ns per eval (eval + copy output 0).
fn time_bound(b: &mut Bound, theta: &[f64], m: usize, out: &mut [f64]) -> f64 {
    for _ in 0..3 {
        b.eval(theta);
        b.output_into(0, out);
    }
    let mut reps = 1usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..reps {
            b.eval(theta);
            b.output_into(0, out);
            black_box(out[0] + out[m - 1]);
        }
        if t0.elapsed().as_secs_f64() >= 0.030 || reps >= (1 << 22) {
            break;
        }
        reps *= 2;
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..reps {
            b.eval(theta);
            b.output_into(0, out);
            black_box(out[0] + out[m - 1]);
        }
        best = best.min(t0.elapsed().as_secs_f64());
    }
    best * 1e9 / reps as f64
}

fn tape_case(label: &str, prog: Arc<Program>, x: &[f64], theta: &[f64]) {
    let m = x.len();
    let xv = x.to_vec();
    let mut b = Bound::new(prog, std::slice::from_ref(&xv), m, theta.len()).unwrap();
    let mut out = vec![0.0f64; m];
    let ns = time_bound(&mut b, theta, m, &mut out);
    b.eval(theta);
    b.output_into(0, &mut out);
    println!(
        "{label:<28} m={m:<5} dyn={:<3} ns/eval={ns:10.1} ns/elem={:8.3} hash={} out0={:.17e} outMid={:.17e} outLast={:.17e}",
        b.n_dynamic_ops(),
        ns / m as f64,
        hash_out(&out),
        out[0],
        out[m / 2],
        out[m - 1],
    );
}

/// Synthetic 20-op arithmetic chain (fusion.rs shape C), params hoisted
/// to the front so the chain is one consecutive trivial run.
fn chain20_prog() -> (Arc<Program>, Vec<f64>) {
    let mut ops = vec![Op::Var(0)];
    let mut theta = Vec::new();
    let mut preg = Vec::new();
    for k in 0..20 {
        let v = if k % 2 == 0 {
            0.98 + 0.005 * (k / 2) as f64
        } else {
            -0.04 + 0.01 * (k / 2) as f64
        };
        theta.push(v);
        preg.push(ops.len() as u32);
        ops.push(Op::Param(k as u32));
    }
    let mut prev = 0u32;
    for (k, &pr) in preg.iter().enumerate() {
        let b = if k % 2 == 0 { Bin::Mul } else { Bin::Add };
        ops.push(Op::Bin(b, prev, pr));
        prev = (ops.len() - 1) as u32;
    }
    (Arc::new(Program { ops, outputs: vec![vec![prev]] }), theta)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct FitCase {
    name: String,
    expr: String,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
}

fn run_fit(c: &FitCase) {
    let model = compile(&c.expr, &["x".to_string()], None).unwrap();
    let data = || Data {
        x: vec![c.x.clone()],
        y: c.y.clone(),
        w: None,
        p0: Some(c.p0.clone()),
    };
    let opts = FitOptions { budget_ms: 30_000.0, ..Default::default() };
    let probe = model.fit(data(), &opts).unwrap();
    let reps = if probe.time_ms > 100.0 { 7 } else { 15 };
    let mut times = Vec::new();
    let mut last = probe;
    for _ in 0..reps {
        let t0 = Instant::now();
        last = model.fit(data(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let params: Vec<String> = last.params.iter().map(|v| format!("{v:.17e}")).collect();
    println!(
        "{:<34} med {:9.3} ms  {:<10} loss {:.17e} steps {:>3} nfev {:>5} params=[{}]",
        c.name,
        median(times),
        last.status,
        last.loss,
        last.steps,
        last.nfev,
        params.join(", "),
    );
}

fn main() {
    let mode = if cfg!(feature = "fuse") { "fuse-trivial" } else { "exact" };
    println!("== fusebench mode: {mode} ==");
    println!("tape-eval includes eval + output_into(0) copy; hashes/params for cross-build bit checks");
    println!();

    // ---------------- tape-level shapes ----------------
    let ms = [128usize, 512, 2000];
    // compiled tapes: (label, expr, theta, xlo, xhi)
    let compiled: [(&str, &str, &[f64], f64, f64); 5] = [
        ("rational f", "a/(1+b*x^2)+c*x+d", &[1.3, 0.7, 0.4, 0.2], 0.0, 3.0),
        ("rational fj", "a/(1+b*x^2)+c*x+d", &[1.3, 0.7, 0.4, 0.2], 0.0, 3.0),
        ("rational2 f", "a/(1+b*x^2)^2+c*x+d", &[1.3, 0.7, 0.4, 0.2], 0.0, 3.0),
        ("poly6 f", "a*x^6+b*x^5+c*x^4+d*x^3+e*x^2+f*x+g", &[0.3, -0.2, 0.5, 0.8, -0.4, 1.1, 0.2], 0.0, 2.0),
        ("poly4-sep f", "a*x^4+b*x^3+c*x^2+d*x+e", &[0.5, -0.3, 0.8, 1.2, 0.5], 0.0, 2.0),
    ];
    for (label, expr, theta, lo, hi) in compiled {
        let c = compile(expr, &["x".to_string()], None).unwrap();
        let prog = if label.ends_with("fj") { c.fj.clone() } else { c.f.clone() };
        for &m in &ms {
            let x = linspace(m, lo, hi);
            tape_case(label, prog.clone(), &x, theta);
        }
    }
    // rational2 fj + poly6 fj (extra shapes, same x/theta)
    for (label, expr, theta, lo, hi) in [
        ("rational2 fj", "a/(1+b*x^2)^2+c*x+d", &[1.3, 0.7, 0.4, 0.2][..], 0.0, 3.0),
        ("poly6 fj", "a*x^6+b*x^5+c*x^4+d*x^3+e*x^2+f*x+g", &[0.3, -0.2, 0.5, 0.8, -0.4, 1.1, 0.2][..], 0.0, 2.0),
        ("mixed-exp f", "a*exp(-b*x)+c*x+d*x^2+e*x^3", &[1.3, 0.7, 0.4, 0.2, 0.1][..], 0.0, 3.0),
    ] {
        let c = compile(expr, &["x".to_string()], None).unwrap();
        let prog = if label.ends_with("fj") { c.fj.clone() } else { c.f.clone() };
        for &m in &ms {
            let x = linspace(m, lo, hi);
            tape_case(label, prog.clone(), &x, theta);
        }
    }
    // synthetic chain
    let (chain_prog, chain_theta) = chain20_prog();
    for &m in &ms {
        let x = linspace(m, 0.0, 10.0);
        tape_case("chain20 (synthetic)", chain_prog.clone(), &x, &chain_theta);
    }
    println!();

    // ---------------- fit-level cases ----------------
    let mut cases: Vec<FitCase> = Vec::new();
    {
        let tt = [1.5, 0.8, 0.4, 0.2];
        let x = linspace(2000, 0.0, 3.0);
        let y: Vec<f64> = x.iter().map(|&t| tt[0] / (1.0 + tt[1] * t * t) + tt[2] * t + tt[3]).collect();
        cases.push(FitCase {
            name: "rational a/(1+b x^2)+cx+d m=2000".into(),
            expr: "a/(1+b*x^2)+c*x+d".into(),
            x, y,
            p0: vec![1.0, 0.3, 0.0, 0.0],
        });
    }
    {
        let tt = [1.5, 0.8, 0.4, 0.2];
        let x = linspace(2000, 0.0, 3.0);
        let y: Vec<f64> = x.iter().map(|&t| {
            let d = 1.0 + tt[1] * t * t;
            tt[0] / (d * d) + tt[2] * t + tt[3]
        }).collect();
        cases.push(FitCase {
            name: "rational2 a/(1+b x^2)^2+cx+d m=2000".into(),
            expr: "a/(1+b*x^2)^2+c*x+d".into(),
            x, y,
            p0: vec![1.0, 0.3, 0.0, 0.0],
        });
    }
    {
        let tt = [0.5, -0.3, 0.8, 1.2, 0.5];
        let x = linspace(2000, -1.5, 1.5);
        let y: Vec<f64> = x.iter().map(|&t| (((tt[0] * t + tt[1]) * t + tt[2]) * t + tt[3]) * t + tt[4]).collect();
        cases.push(FitCase {
            name: "poly4 separable control m=2000".into(),
            expr: "a*x^4+b*x^3+c*x^2+d*x+e".into(),
            x, y,
            p0: vec![0.1, 0.1, 0.1, 0.1, 0.1],
        });
    }
    {
        let tt = [0.5, 0.8, 0.4, 0.2];
        let x = linspace(2000, 0.0, 2.0);
        let y: Vec<f64> = x.iter().map(|&t| {
            let u = tt[0] + tt[1] * t;
            u * u * u * u + tt[2] * t + tt[3]
        }).collect();
        cases.push(FitCase {
            name: "poly-nonlin (a+bx)^4+cx+d m=2000".into(),
            expr: "(a+b*x)^4+c*x+d".into(),
            x, y,
            p0: vec![0.2, 0.5, 0.0, 0.0],
        });
    }
    for c in &cases {
        run_fit(c);
    }
}
