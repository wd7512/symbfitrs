//! Reparameterisation probe (new file; fitbench main.rs generators copied).
//! Same models/data/starts, different solver-visible coordinates:
//!   raw vs (a) log-frequency/rate  a*sin(exp(c)*x) / a*exp(-exp(c)*x)
//!        vs (c) ordered-gap freqs  b0=exp(c0), bk=b(k-1)+exp(ck)  (K=5)
//!        vs (b) log-amplitude (+phase)  exp(a)*sin(b*x+c) [+ decay variant]
//!        vs (d) sqrt/log exponent  x^(q*q) / x^exp(q)  for pow model.
//! Starts and (for sqrt/log) truths are mapped analytically; fitted params are
//! inverted back to ORIGINAL coordinates for error vs known truth. Mixtures
//! (K=5) use best-permutation matching over 5! = 120 permutations.
//! Also prints compiled.linear (src/expr.rs greedy linear detection) per form:
//! does exp(c) on the frequency break amplitude separability / VarPro routing?
//! Usage: cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin reparam

use std::time::Instant;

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

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// Copied from fitbench main.rs (even p only used here: p=10, K=5 pairs).
fn sin_mixture(p: usize, near: bool, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    assert_eq!(p % 2, 0);
    let k = p / 2;
    let m = 64.max(4 * p);
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let mut theta_true = Vec::new();
    for i in 0..k {
        let a = if rng.next() < 0.5 { -1.0 } else { 1.0 } * rng.range(0.5, 1.5);
        let b = 1.0 + (4.0 * std::f64::consts::PI - 1.0) * (i as f64 + rng.next()) / k as f64;
        theta_true.push(a);
        theta_true.push(b);
    }
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            (0..k).map(|i| theta_true[2 * i] * (theta_true[2 * i + 1] * xi).sin()).sum()
        })
        .collect();
    let p0: Vec<f64> = if near {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                let width = if j % 2 == 0 { 3.0 } else { 4.0 * std::f64::consts::PI - 1.0 };
                t + 0.05 * width * rng.normal()
            })
            .collect()
    } else {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, _)| if j % 2 == 0 { rng.range(-1.5, 1.5) } else { rng.range(1.0, 4.0 * std::f64::consts::PI) })
            .collect()
    };
    (x, y, theta_true, p0)
}

/// Copied from fitbench main.rs (p=10, K=5).
fn exp_mixture(p: usize, near: bool, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let k = p / 2;
    let m = 64.max(4 * p);
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let mut theta_true = Vec::new();
    for i in 0..k {
        let a = rng.range(0.5, 1.5);
        let b = (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + rng.next()) / k as f64).exp();
        theta_true.push(a);
        theta_true.push(b);
    }
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| (0..k).map(|i| theta_true[2 * i] * (-theta_true[2 * i + 1] * xi).exp()).sum())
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
    (x, y, theta_true, p0)
}

// ---- transforms on interleaved (a,b) component pairs -----------------------

fn pairs(theta: &[f64]) -> Vec<(f64, f64)> {
    theta.chunks_exact(2).map(|c| (c[0], c[1])).collect()
}
fn interleaved(ps: &[(f64, f64)]) -> Vec<f64> {
    ps.iter().flat_map(|&(a, b)| [a, b]).collect()
}
/// (a): c = ln|b|; for sin, a*sin(bx) = (sign(b)*a)*sin(|b|x) preserves model at start.
fn logfreq_start(theta: &[f64], sign_flip: bool) -> Vec<f64> {
    interleaved(
        &pairs(theta)
            .iter()
            .map(|&(a, b)| {
                let a2 = if sign_flip && b < 0.0 { -a } else { a };
                (a2, b.abs().max(1e-12).ln())
            })
            .collect::<Vec<_>>(),
    )
}
fn logfreq_invert(theta: &[f64]) -> Vec<f64> {
    interleaved(&pairs(theta).iter().map(|&(a, c)| (a, c.exp())).collect::<Vec<_>>())
}
/// (c): sort component pairs by b (sum is commutative, model at start preserved),
/// then gaps g0=b_(0), gk=b_(k)-b_(k-1), ck=ln(gk).
fn ordered_start(theta: &[f64]) -> Vec<f64> {
    let mut ps = pairs(theta);
    ps.sort_by(|u, v| u.1.partial_cmp(&v.1).unwrap());
    let mut out = Vec::new();
    let mut prev = 0.0f64;
    for (i, &(a, b)) in ps.iter().enumerate() {
        let b_eff = if i == 0 { b.max(1e-9) } else { b.max(prev + 1e-9) };
        if b_eff != b {
            eprintln!("  [ordered_start clamp: b {b} -> {b_eff} at component {i}]");
        }
        let gap = if i == 0 { b_eff } else { b_eff - prev };
        out.push(a);
        out.push(gap.ln());
        prev = b_eff;
    }
    out
}
fn ordered_invert(theta: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    let mut b = 0.0f64;
    for &(a, c) in &pairs(theta) {
        b += c.exp();
        out.push(a);
        out.push(b);
    }
    out
}
fn identity_invert(theta: &[f64]) -> Vec<f64> {
    theta.to_vec()
}
fn pow_sqrt_invert(theta: &[f64]) -> Vec<f64> {
    vec![theta[0], theta[1] * theta[1], theta[2], theta[3]]
}
fn pow_log_invert(theta: &[f64]) -> Vec<f64> {
    vec![theta[0], theta[1].exp(), theta[2], theta[3]]
}

fn sin_expr(k: usize, mode: &str) -> String {
    (0..k).map(|i| match mode {
        "log" => format!("a{i}*sin(exp(c{i})*x)"),
        "ordered" => {
            let gaps: Vec<String> = (0..=i).map(|j| format!("exp(c{j})")).collect();
            format!("a{i}*sin(({})*x)", gaps.join("+"))
        }
        _ => format!("a{i}*sin(b{i}*x)"),
    }).collect::<Vec<_>>().join("+")
}
fn exp_expr(k: usize, mode: &str) -> String {
    (0..k).map(|i| match mode {
        "log" => format!("a{i}*exp(-exp(c{i})*x)"),
        "ordered" => {
            let gaps: Vec<String> = (0..=i).map(|j| format!("exp(c{j})")).collect();
            format!("a{i}*exp(-({})*x)", gaps.join("+"))
        }
        _ => format!("a{i}*exp(-b{i}*x)"),
    }).collect::<Vec<_>>().join("+")
}

// ---- best-permutation parameter error for mixtures -------------------------

fn perm_rec(pos: usize, perm: &mut Vec<usize>, fit: &[(f64, f64)], truth: &[(f64, f64)], best: &mut f64) {
    if pos == perm.len() {
        let mut e = 0.0f64;
        for i in 0..perm.len() {
            e = e.max((fit[i].0 - truth[perm[i]].0).abs());
            e = e.max((fit[i].1 - truth[perm[i]].1).abs());
        }
        if e < *best {
            *best = e;
        }
        return;
    }
    for i in pos..perm.len() {
        perm.swap(pos, i);
        perm_rec(pos + 1, perm, fit, truth, best);
        perm.swap(pos, i);
    }
}
fn mixture_err(fit_orig: &[f64], truth: &[f64]) -> f64 {
    let fit = pairs(fit_orig);
    let tru = pairs(truth);
    let mut perm: Vec<usize> = (0..fit.len()).collect();
    let mut best = f64::INFINITY;
    perm_rec(0, &mut perm, &fit, &tru, &mut best);
    best
}

// ---- harness ----------------------------------------------------------------

struct Bench {
    case: String,
    form: String,
    expr: String,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    theta_true: Vec<f64>,
    invert: Box<dyn Fn(&[f64]) -> Vec<f64>>,
    mix_k: Option<usize>,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn run(b: &Bench) {
    let model = compile(&b.expr, &["x".to_string()], None)
        .unwrap_or_else(|e| panic!("compile {} / {}: {e}", b.case, b.form));
    let lin_names: Vec<String> = model.linear.iter().map(|&i| model.params[i].clone()).collect();
    let data = || Data {
        x: vec![b.x.clone()],
        y: b.y.clone(),
        w: None,
        p0: Some(b.p0.clone()),
    };
    let opts = FitOptions { budget_ms: 20_000.0, ..Default::default() };
    let probe = model.fit(data(), &opts).unwrap();
    let mut times = Vec::new();
    let mut last = probe;
    for _ in 0..15 {
        let t0 = Instant::now();
        last = model.fit(data(), &opts).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let med = median(times);
    let orig = (b.invert)(&last.params);
    let err = if b.mix_k.is_some() {
        mixture_err(&orig, &b.theta_true)
    } else {
        orig.iter().zip(&b.theta_true).map(|(a, t)| (a - t).abs()).fold(0.0f64, f64::max)
    };
    println!(
        "{:<26} {:<30} med {:9.3} ms  {:<10} loss {:12.5e} steps {:>6} nfev {:>6} max|dtheta_orig| {:10.3e}  lin=[{}] sep={}",
        b.case, b.form, med, last.status, last.loss, last.steps, last.nfev, err,
        lin_names.join(","), model.sep.is_some()
    );
    println!("    expr: {}", b.expr);
    println!("    orig_params: [{}]", orig.iter().map(|v| format!("{v:.6e}")).collect::<Vec<_>>().join(", "));
}

fn main() {
    println!("== reparam bench: median of 15 reps; err in ORIGINAL coords (mixtures: best of 5! perms) ==");
    let mut benches: Vec<Bench> = Vec::new();
    let mut push = |case: &str, form: &str, expr: String, x: Vec<f64>, y: Vec<f64>, p0: Vec<f64>,
                    tt: Vec<f64>, invert: Box<dyn Fn(&[f64]) -> Vec<f64>>, mix_k: Option<usize>| {
        benches.push(Bench { case: case.into(), form: form.into(), expr, x, y, p0, theta_true: tt, invert, mix_k });
    };

    // --- sin mixtures p=10 (K=5): raw / (a) log-freq / (c) ordered-gap ---
    for (near, seed) in [(true, 11u64), (false, 12u64)] {
        let (x, y, tt, p0) = sin_mixture(10, near, seed);
        let label = format!("sinmix p=10 {}", if near { "near" } else { "far" });
        let k = 5;
        push(&label, "raw a*sin(bx)", sin_expr(k, "raw"), x.clone(), y.clone(), p0.clone(), tt.clone(),
             Box::new(identity_invert), Some(k));
        push(&label, "(a) logfreq a*sin(exp(c)x)", sin_expr(k, "log"), x.clone(), y.clone(),
             logfreq_start(&p0, true), tt.clone(), Box::new(logfreq_invert), Some(k));
        push(&label, "(c) ordered-gap freqs", sin_expr(k, "ordered"), x.clone(), y.clone(),
             ordered_start(&p0), tt.clone(), Box::new(ordered_invert), Some(k));
    }

    // --- exp mixture p=10 near (K=5): raw / log-rate / ordered-gap ---
    {
        let (x, y, tt, p0) = exp_mixture(10, true, 16);
        let k = 5;
        push("expmix p=10 near", "raw a*exp(-bx)", exp_expr(k, "raw"), x.clone(), y.clone(), p0.clone(), tt.clone(),
             Box::new(identity_invert), Some(k));
        push("expmix p=10 near", "(a) lograte a*exp(-exp(c)x)", exp_expr(k, "log"), x.clone(), y.clone(),
             logfreq_start(&p0, false), tt.clone(), Box::new(logfreq_invert), Some(k));
        push("expmix p=10 near", "(c) ordered-gap rates", exp_expr(k, "ordered"), x.clone(), y.clone(),
             ordered_start(&p0), tt.clone(), Box::new(ordered_invert), Some(k));
    }

    // --- damped osc (fitbench): raw vs (a) log-decay-rate ---
    {
        let x = linspace(5000, 0.0, 10.0);
        let tt = vec![0.8, 2.3, 0.4];
        let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
        push("damped osc", "raw exp(-ax)sin(bx)+c", "exp(-a*x)*sin(b*x)+c".into(), x.clone(), y.clone(),
             vec![0.5, 1.5, 0.0], tt.clone(), Box::new(identity_invert), None);
        push("damped osc", "(a) logdecay exp(-exp(a)x)sin(bx)+c", "exp(-exp(a)*x)*sin(b*x)+c".into(), x.clone(), y.clone(),
             vec![0.5f64.ln(), 1.5, 0.0], tt.clone(),
             Box::new(|p: &[f64]| vec![p[0].exp(), p[1], p[2]]), None);
    }

    // --- (b) log-amplitude+phase, damped generalised: a*exp(-bx)sin(cx+d)+e ---
    {
        let x = linspace(5000, 0.0, 10.0);
        let tt = vec![1.2, 0.8, 2.3, 0.4, 0.4]; // amp, decay, freq, phase, off
        let y: Vec<f64> = x.iter().map(|&t| tt[0] * (-tt[1] * t).exp() * (tt[2] * t + tt[3]).sin() + tt[4]).collect();
        push("damped amp+phase", "raw a*exp(-bx)sin(cx+d)+e", "a*exp(-b*x)*sin(c*x+d)+e".into(), x.clone(), y.clone(),
             vec![0.7, 0.5, 1.5, 0.2, 0.0], tt.clone(), Box::new(identity_invert), None);
        push("damped amp+phase", "(b) exp(a)*exp(-bx)sin(cx+d)+e", "exp(a)*exp(-b*x)*sin(c*x+d)+e".into(), x.clone(), y.clone(),
             vec![0.7f64.ln(), 0.5, 1.5, 0.2, 0.0], tt.clone(),
             Box::new(|p: &[f64]| vec![p[0].exp(), p[1], p[2], p[3], p[4]]), None);
    }

    // --- (b) canonical single oscillator: a*sin(bx+c)+d vs exp(a)*sin(bx+c)+d ---
    {
        let x = linspace(2000, 0.0, 5.0);
        let tt = vec![1.3, 2.3, 0.4, 0.2];
        let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t + tt[2]).sin() + tt[3]).collect();
        push("single osc amp+phase", "raw a*sin(bx+c)+d", "a*sin(b*x+c)+d".into(), x.clone(), y.clone(),
             vec![0.9, 1.5, 0.0, 0.0], tt.clone(), Box::new(identity_invert), None);
        push("single osc amp+phase", "(b) exp(a)*sin(bx+c)+d", "exp(a)*sin(b*x+c)+d".into(), x.clone(), y.clone(),
             vec![0.9f64.ln(), 1.5, 0.0, 0.0], tt.clone(),
             Box::new(|p: &[f64]| vec![p[0].exp(), p[1], p[2], p[3]]), None);
    }

    // --- (d) pow exponent: raw vs sqrt (b=q*q) vs log (b=exp(q)) ---
    {
        let x = linspace(2000, 0.05, 3.0);
        let tt = vec![1.3, 0.7, 0.4, 0.2];
        let y: Vec<f64> = x.iter().map(|&t| tt[0] * t.powf(tt[1]) + tt[2] * t + tt[3]).collect();
        push("pow a*x^b+cx+d", "raw", "a*x^b+c*x+d".into(), x.clone(), y.clone(),
             vec![1.0, 1.2, 0.0, 0.0], tt.clone(), Box::new(identity_invert), None);
        push("pow a*x^b+cx+d", "(d) sqrt-exp a*x^(q*q)", "a*x^(q*q)+c*x+d".into(), x.clone(), y.clone(),
             vec![1.0, 1.2f64.sqrt(), 0.0, 0.0], tt.clone(), Box::new(pow_sqrt_invert), None);
        push("pow a*x^b+cx+d", "(d) log-exp a*x^exp(q)", "a*x^exp(q)+c*x+d".into(), x.clone(), y.clone(),
             vec![1.0, 1.2f64.ln(), 0.0, 0.0], tt.clone(), Box::new(pow_log_invert), None);
    }

    // --- HURT case 1: log-freq when true b near 0 ---
    {
        let x = linspace(1000, 0.0, 10.0);
        let tt = vec![1.5, 0.08, 0.2];
        let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t).sin() + tt[2]).collect();
        push("HURT small-b", "raw a*sin(bx)+c (b=0.08)", "a*sin(b*x)+c".into(), x.clone(), y.clone(),
             vec![1.0, 0.02, 0.0], tt.clone(), Box::new(identity_invert), None);
        push("HURT small-b", "(a) logfreq a*sin(exp(lb)x)+c", "a*sin(exp(lb)*x)+c".into(), x.clone(), y.clone(),
             vec![1.0, 0.02f64.ln(), 0.0], tt.clone(),
             Box::new(|p: &[f64]| vec![p[0], p[1].exp(), p[2]]), None);
    }

    // --- HURT case 2: sqrt/log exponent when true exponent near 0 ---
    {
        let x = linspace(2000, 0.05, 3.0);
        let tt = vec![1.3, 0.03, 0.4, 0.2];
        let y: Vec<f64> = x.iter().map(|&t| tt[0] * t.powf(tt[1]) + tt[2] * t + tt[3]).collect();
        push("HURT small-exp", "raw (b=0.03)", "a*x^b+c*x+d".into(), x.clone(), y.clone(),
             vec![1.0, 0.9, 0.0, 0.0], tt.clone(), Box::new(identity_invert), None);
        push("HURT small-exp", "(d) sqrt-exp (q=sqrt(b))", "a*x^(q*q)+c*x+d".into(), x.clone(), y.clone(),
             vec![1.0, 0.9f64.sqrt(), 0.0, 0.0], tt.clone(), Box::new(pow_sqrt_invert), None);
        push("HURT small-exp", "(d) log-exp (q=ln b)", "a*x^exp(q)+c*x+d".into(), x.clone(), y.clone(),
             vec![1.0, 0.9f64.ln(), 0.0, 0.0], tt.clone(), Box::new(pow_log_invert), None);
    }

    for b in &benches {
        run(b);
    }
}
