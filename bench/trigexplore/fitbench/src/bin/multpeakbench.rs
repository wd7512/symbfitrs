//! Multi-peak structural-init A/B through the driver path (Model::fit),
//! swept over problem size m.
//!
//! Two builds, same protocol (mirrors structinitbench.rs):
//!   base:       cargo run --release --offline \
//!                 --manifest-path bench/trigexplore/fitbench/Cargo.toml \
//!                 --bin multpeakbench
//!   structinit: same command with `--features structinit` added
//!
//! Cases are noise-free synthetic sums of 2-3 gaussian/lorentzian terms
//! (well-separated and overlapping, plus a Stringer-like free
//! double-gaussian pair: the stringer2019 double_gaussian shape rewritten
//! with free centres/widths and antipodal centres, s~0.5), each generated
//! at m in MULTPEAK_MS (default 128,512,2000,5000) from the same far
//! starts. The suite's verbatim wrapped form (`stringer_exact_wrap` in
//! the m=128-only predecessor of this bin) is outside the detector class
//! by design and is not part of this sweep.
//!
//! Solved per rep = status converged/stalled AND loss <= 1e-16 AND
//! max_i |est-truth|/max(|truth|,1) <= 1e-4 (gate shapes definition).
//! Each case: 1 warmup fit + MULTPEAK_REPS (default 11) timed reps at
//! MULTPEAK_BUDGET_MS (default 100 ms); median wall/steps/nfev/loss
//! reported. Estimator time is inside the fit wall in the structinit arm.
//! The estimator subsamples to <=256 points for its pattern search, so
//! its cost should be ~flat in m; the LM polish cost grows ~linearly in m.
//!
//! Raw median wall compares fail-fast base fits (which stall at wrong
//! minima in a few cheap steps) against struct-init fits that actually
//! solve. Also report "wall per solved case" = median_wall * reps/solved
//! (infinite when solved==0) when comparing arms offline.
//!
//! 2x CRITERION (class = the six detectable multi-peak cases at
//! m >= 2000, far starts): PASS if class-total median wall
//! (base/struct) >= 2.0 at both m=2000 and m=5000 AND struct solved
//! count >= base solved count at those m. The crossover m is where the
//! struct class-total first beats the base class-total.

use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions, Model};

const PI: f64 = std::f64::consts::PI;
const TAU: f64 = std::f64::consts::TAU;

struct Case {
    name: &'static str,
    expr: String,
    x: Vec<f64>,
    truth: Vec<f64>,
    p0: Vec<f64>,
    y: Vec<f64>,
}

fn linspace_unit(m: usize) -> Vec<f64> {
    let denom = (m - 1).max(1) as f64;
    (0..m).map(|i| 0.01 + 0.99 * i as f64 / denom).collect()
}

fn gauss2(x: &[f64], t: &[f64]) -> Vec<f64> {
    // t = [a,b,c, d,e,f, g]
    x.iter()
        .map(|&xi| {
            t[0] * (-0.5 * ((xi - t[1]) / t[2]).powi(2)).exp()
                + t[3] * (-0.5 * ((xi - t[4]) / t[5]).powi(2)).exp()
                + t[6]
        })
        .collect()
}

fn cases_for_m(m: usize) -> Vec<Case> {
    let xu = linspace_unit(m);
    let xc: Vec<f64> = (0..m).map(|i| i as f64 * TAU / m as f64).collect();
    let mut v: Vec<Case> = Vec::new();

    let truth = vec![1.6, 0.28, 0.07, 1.1, 0.68, 0.09, 0.15];
    v.push(Case {
        name: "gauss2_wellsep",
        expr: "a*exp(-0.5*((x-b)/c)**2) + d*exp(-0.5*((x-e)/f)**2) + g".into(),
        y: gauss2(&xu, &truth),
        x: xu.clone(),
        truth,
        p0: vec![0.7, 0.55, 0.18, 2.2, 0.35, 0.04, 0.0],
    });

    let truth = vec![1.5, 0.30, 0.07, 1.2, 0.68, 0.08, 0.15];
    let y = xu
        .iter()
        .map(|&xi| {
            truth[0] * (-((xi - truth[1]) / truth[2]).powi(2)).exp()
                + truth[3] / (1.0 + ((xi - truth[4]) / truth[5]).powi(2))
                + truth[6]
        })
        .collect();
    v.push(Case {
        name: "gauss_lorentz_wellsep",
        expr: "a*exp(-((x-b)/c)**2) + d/(1+((x-e)/f)**2) + g".into(),
        y,
        x: xu.clone(),
        truth,
        p0: vec![0.6, 0.62, 0.15, 0.8, 0.32, 0.17, 0.0],
    });

    let truth = vec![1.4, 0.22, 0.06, 1.0, 0.50, 0.07, 0.8, 0.78, 0.08, 0.10];
    let y = xu
        .iter()
        .map(|&xi| {
            truth[0] * (-((xi - truth[1]) / truth[2]).powi(2)).exp()
                + truth[3] / (1.0 + ((xi - truth[4]) / truth[5]).powi(2))
                + truth[6] * (-0.5 * ((xi - truth[7]) / truth[8]).powi(2)).exp()
                + truth[9]
        })
        .collect();
    v.push(Case {
        name: "gauss3_wellsep",
        expr: "a*exp(-((x-b)/c)**2) + d/(1+((x-e)/f)**2) + g*exp(-0.5*((x-h)/i)**2) + j".into(),
        y,
        x: xu.clone(),
        truth,
        p0: vec![0.7, 0.45, 0.14, 1.8, 0.75, 0.05, 1.6, 0.30, 0.16, 0.0],
    });

    let truth = vec![1.5, 0.40, 0.09, 1.2, 0.60, 0.09, 0.10];
    v.push(Case {
        name: "gauss2_overlap",
        expr: "a*exp(-0.5*((x-b)/c)**2) + d*exp(-0.5*((x-e)/f)**2) + g".into(),
        y: gauss2(&xu, &truth),
        x: xu.clone(),
        truth,
        p0: vec![0.8, 0.65, 0.20, 2.0, 0.30, 0.05, 0.0],
    });

    let truth = vec![1.4, 0.42, 0.07, 1.1, 0.60, 0.07, 0.10];
    let y = xu
        .iter()
        .map(|&xi| {
            truth[0] / (1.0 + ((xi - truth[1]) / truth[2]).powi(2))
                + truth[3] / (1.0 + ((xi - truth[4]) / truth[5]).powi(2))
                + truth[6]
        })
        .collect();
    v.push(Case {
        name: "lorentz2_overlap",
        expr: "a/(1+((x-b)/c)**2) + d/(1+((x-e)/f)**2) + g".into(),
        y,
        x: xu.clone(),
        truth,
        p0: vec![0.7, 0.30, 0.16, 2.0, 0.70, 0.04, 0.0],
    });

    // Stringer-like free double gaussian. Params appear as
    // b, a1, m1, s1, a2, m2, s2.
    let truth = vec![0.2, 2.0, 1.0, 0.5, 1.2, 1.0 + PI, 0.45];
    let y = xc
        .iter()
        .map(|&xi| {
            truth[0]
                + truth[1] * (-0.5 * ((xi - truth[2]) / truth[3]).powi(2)).exp()
                + truth[4] * (-0.5 * ((xi - truth[5]) / truth[6]).powi(2)).exp()
        })
        .collect();
    v.push(Case {
        name: "stringer_like_free",
        expr: "b + a1*exp(-0.5*((x-m1)/s1)**2) + a2*exp(-0.5*((x-m2)/s2)**2)".into(),
        y,
        x: xc.clone(),
        truth,
        p0: vec![0.0, 0.8, 2.6, 1.1, 2.4, 2.2, 0.25],
    });

    v
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn rel_err(est: &[f64], truth: &[f64]) -> f64 {
    est.iter()
        .zip(truth)
        .map(|(e, t)| (e - t).abs() / t.abs().max(1.0))
        .fold(0.0f64, f64::max)
}

fn parse_ms() -> Vec<usize> {
    let raw = std::env::var("MULTPEAK_MS").unwrap_or_else(|_| "128,512,2000,5000".to_string());
    let mut v: Vec<usize> = raw
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|&m| m >= 8)
        .collect();
    if v.is_empty() {
        v.push(128);
    }
    v
}

fn main() {
    let arm = if cfg!(feature = "structinit") {
        "structinit"
    } else {
        "base"
    };
    let reps: usize = std::env::var("MULTPEAK_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(11)
        .max(1);
    let budget_ms: f64 = std::env::var("MULTPEAK_BUDGET_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100.0);
    let ms = parse_ms();
    let opts = FitOptions {
        budget_ms,
        ..FitOptions::default()
    };
    println!("arm={arm} reps={reps} budget_ms={budget_ms} ms_list={ms:?}");
    println!("m\tcase\tmedian_ms\tmedian_steps\tmedian_nfev\tmedian_loss\tsolved\tlast_status\tlast_relerr");
    for &m in &ms {
        let mut class_ms = 0.0f64;
        let mut class_solved = 0usize;
        for case in cases_for_m(m) {
            let model: Model = compile(&case.expr, &["x".to_string()], None)
                .unwrap_or_else(|e| panic!("compile {}: {e}", case.name));
            let data = || Data {
                x: vec![case.x.clone()],
                y: case.y.clone(),
                w: None,
                p0: Some(case.p0.clone()),
            };
            // Warmup (code paths / allocator), untimed.
            let t_w = Instant::now();
            let _ = model.fit(data(), &opts).expect("warmup fit");
            let _ = t_w.elapsed();
            let mut times = Vec::new();
            let mut steps = Vec::new();
            let mut nfevs = Vec::new();
            let mut losses = Vec::new();
            let mut solved = 0usize;
            let mut last_status = String::new();
            let mut last_relerr = f64::NAN;
            for _ in 0..reps {
                let r = model.fit(data(), &opts).expect("fit");
                times.push(r.time_ms);
                steps.push(r.steps as f64);
                nfevs.push(r.nfev as f64);
                losses.push(r.loss);
                let re = rel_err(&r.params, &case.truth);
                last_relerr = re;
                if (r.status == "converged" || r.status == "stalled") && r.loss <= 1e-16 && re <= 1e-4
                {
                    solved += 1;
                }
                last_status = r.status.to_string();
            }
            let med_ms = median(times);
            class_ms += med_ms;
            class_solved += solved;
            println!(
                "{}\t{}\t{:.3}\t{:.1}\t{:.1}\t{:.3e}\t{}/{}\t{}\t{:.3e}",
                m,
                case.name,
                med_ms,
                median(steps),
                median(nfevs),
                median(losses),
                solved,
                reps,
                last_status,
                last_relerr
            );
        }
        println!(
            "TOTAL\tm={m}\tarm={arm}\tclass_median_ms={class_ms:.3}\tclass_solved={class_solved}"
        );
    }
}
