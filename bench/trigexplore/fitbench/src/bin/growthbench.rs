//! Growth-model structural-init A/B through the driver path (Model::fit).
//!
//! Two builds, same protocol (mirrors structinitbench.rs/multpeakbench.rs):
//!   base:       cargo run --release --offline \
//!                 --manifest-path bench/trigexplore/fitbench/Cargo.toml \
//!                 --bin growthbench -- [growth|panel|all]
//!   structinit: same command with `--features structinit` added
//!
//! Default mode `growth`:
//! * panel-gompertz: the 20 `shapes/gompertz/*` cases (10 near + 10 far)
//!   from the exact compact gate workload TSV
//!   (`bench/trigexplore/fitbench/panel_shapes_cases.tsv`, regenerated in the
//!   structinitbench header), y regenerated through the tape at the truth;
//! * synthetic far-start cases (deterministic, noise-free unless noted):
//!   shapes gompertz `a*exp(-b*exp(-c*x))+d` at m=128 and m=2000, generic
//!   logistic `a/(1+exp(-b*(x-c)))+d` (the gate synthetic sigmoid form) at
//!   m=128 and m=2000, and the ecoli_growth forms
//!   `b + a/(1 + exp(-exp(s)*(x-c)))` / `b + a*exp(-exp(-exp(s)*(x-c)))`
//!   at m=161 with the suite's displaced start — the bench fixture
//!   `bench/fixtures/ecoli_growth.npz` is NOT present in this tree, so no
//!   measured E. coli curves are fit here (synthetic curves only, plus a
//!   small deterministic-noise section reported for loss/steps only).
//!
//! Mode `panel`: all 164 shapes panel cases from the same TSV (regression
//! check: S must be unchanged between arms). Mode `all`: both.
//!
//! Solved = status converged/stalled AND loss <= target_loss AND gate
//! relative parameter error max_i |est-truth|/max(|truth|,1) <= 1e-4.
//! Synthetic targets use the shapes formula target = 1e-16 * mean(y^2)
//! (slack on a zero reference). Each case: 1 untimed warmup per model
//! expression + 3 timed reps at the 25 ms workload budget; the median-wall
//! rep is reported. Estimator time is inside the fit wall in the
//! structinit arm.
//!
//! 2x CRITERION (defined here, judged offline across the two builds):
//! class = growth-model fits from far/displaced starts at 25 ms (panel
//! gompertz far x10 + the noise-free synthetic far cases; near starts and
//! the noisy diagnostic section excluded). PASS if the class-total
//! median-wall ratio (base/struct) >= 2.0 AND struct solves >= base
//! solves in the class; rescues (struct-only solves) and the per-case
//! median wall ratio are reported alongside.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, Model};

const PARAM_TOL: f64 = 1e-4;
const BUDGET_MS: f64 = 25.0;
const REPS: usize = 3;

#[derive(Clone)]
struct Case {
    section: &'static str,
    id: String,
    // "far" (2x class), "near", or "noisy" (diagnostic only)
    class: &'static str,
    expr: String,
    vars: Vec<String>,
    xcols: Vec<Vec<f64>>,
    y: Vec<f64>,
    truth: Vec<f64>,
    p0: Vec<f64>,
    target: f64,
}

struct Rec {
    id: String,
    section: &'static str,
    class: &'static str,
    wall_ms: f64,
    steps: usize,
    loss: f64,
    gerr: f64,
    status: String,
    solved: bool,
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn gate_rel_err(est: &[f64], truth: &[f64]) -> f64 {
    if est.len() != truth.len() || est.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    est.iter()
        .zip(truth)
        .map(|(a, t)| (a - t).abs() / t.abs().max(1.0))
        .fold(0.0f64, f64::max)
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1).max(1) as f64)
        .collect()
}

fn synth_target(y: &[f64]) -> f64 {
    let denom = (y.iter().map(|v| v * v).sum::<f64>() / y.len().max(1) as f64).max(1e-12);
    1e-16 * denom
}

/// Tiny deterministic xorshift64* for the noisy diagnostic cases.
struct Lcg(u64);
impl Lcg {
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545F4914F6CDD1D);
        (v >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gaussian(&mut self) -> f64 {
        // Sum of 12 uniforms minus 6: unit variance, approx normal.
        (0..12).map(|_| self.next_f64()).sum::<f64>() - 6.0
    }
}

fn gompertz_shapes_y(x: &[f64], t: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&xi| t[0] * (-t[1] * (-t[2] * xi).exp()).exp() + t[3])
        .collect()
}

fn logistic_y(x: &[f64], t: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&xi| t[0] / (1.0 + (-t[1] * (xi - t[2])).exp()) + t[3])
        .collect()
}

/// t in first-appearance order of the ecoli expressions: [b, a, s, c].
fn ecoli_logistic_y(x: &[f64], t: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&xi| t[0] + t[1] / (1.0 + (-t[2].exp() * (xi - t[3])).exp()))
        .collect()
}

fn ecoli_gompertz_y(x: &[f64], t: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&xi| t[0] + t[1] * (-((-t[2].exp()) * (xi - t[3])).exp()).exp())
        .collect()
}

fn synth_case(
    section: &'static str,
    id: &str,
    class: &'static str,
    expr: &str,
    x: Vec<f64>,
    y: Vec<f64>,
    truth: Vec<f64>,
    p0: Vec<f64>,
) -> Case {
    let target = synth_target(&y);
    Case {
        section,
        id: id.to_string(),
        class,
        expr: expr.to_string(),
        vars: vec!["x".to_string()],
        xcols: vec![x],
        y,
        truth,
        p0,
        target,
    }
}

fn synthetic_cases() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    // --- shapes gompertz, m=128, far starts ---
    let gx = linspace(128, 0.01, 1.0);
    for (i, (truth, p0)) in [
        (vec![2.0, 5.0, 4.0, 0.1], vec![0.9, 8.0, 1.5, 0.0]),
        (vec![1.5, 3.0, 2.5, 0.05], vec![0.7, 4.8, 1.0, 0.0]),
        (vec![2.5, 8.0, 6.0, 0.2], vec![1.1, 3.0, 2.4, 0.05]),
        (vec![1.2, 2.0, 3.0, 0.02], vec![2.4, 3.2, 1.2, 0.3]),
        (vec![2.2, 4.0, 5.0, 0.15], vec![1.0, 1.6, 8.0, 0.0]),
        (vec![1.8, 6.0, 3.5, 0.08], vec![3.6, 9.6, 1.4, 0.4]),
    ]
    .into_iter()
    .enumerate()
    {
        let y = gompertz_shapes_y(&gx, &truth);
        v.push(synth_case(
            "synth-gompertz",
            &format!("synth/gompertz128/{i}/far"),
            "far",
            "a*exp(-b*exp(-c*x))+d",
            gx.clone(),
            y,
            truth,
            p0,
        ));
    }
    // --- shapes gompertz, m=2000, far starts ---
    let gx2 = linspace(2000, 0.01, 1.0);
    for (i, (truth, p0)) in [
        (vec![2.0, 5.0, 4.0, 0.1], vec![0.9, 8.0, 1.5, 0.0]),
        (vec![1.8, 6.0, 3.0, 0.15], vec![0.8, 2.4, 1.2, 0.0]),
    ]
    .into_iter()
    .enumerate()
    {
        let y = gompertz_shapes_y(&gx2, &truth);
        v.push(synth_case(
            "synth-gompertz",
            &format!("synth/gompertz2000/{i}/far"),
            "far",
            "a*exp(-b*exp(-c*x))+d",
            gx2.clone(),
            y,
            truth,
            p0,
        ));
    }
    let gx5 = linspace(5000, 0.01, 1.0);
    for (i, (truth, p0)) in [
        (vec![2.0, 5.0, 4.0, 0.1], vec![0.9, 8.0, 1.5, 0.0]),
        (vec![1.8, 6.0, 3.0, 0.15], vec![0.8, 2.4, 1.2, 0.0]),
    ]
    .into_iter()
    .enumerate()
    {
        let y = gompertz_shapes_y(&gx5, &truth);
        v.push(synth_case(
            "synth-gompertz",
            &format!("synth/gompertz5000/{i}/far"),
            "far",
            "a*exp(-b*exp(-c*x))+d",
            gx5.clone(),
            y,
            truth,
            p0,
        ));
    }
    // --- generic logistic (gate sigmoid), m=128, m=2000 and m=5000, far starts ---
    let lx = linspace(128, 0.05, 2.0);
    for (i, (truth, p0)) in [
        (vec![1.6, 1.3, 0.9, 0.15], vec![0.8, 0.5, 0.3, 0.0]),
        (vec![2.0, 0.8, 0.5, 0.1], vec![0.9, 1.3, 1.1, 0.4]),
        (vec![0.9, 2.2, 1.2, 0.05], vec![1.8, 0.9, 0.5, 0.0]),
        (vec![1.2, 1.0, 1.0, 0.0], vec![0.5, 0.4, 0.4, 0.3]),
    ]
    .into_iter()
    .enumerate()
    {
        let y = logistic_y(&lx, &truth);
        v.push(synth_case(
            "synth-logistic",
            &format!("synth/logistic128/{i}/far"),
            "far",
            "a/(1+exp(-b*(x-c))) + d",
            lx.clone(),
            y,
            truth,
            p0,
        ));
    }
    let lx2 = linspace(2000, 0.05, 2.0);
    for (i, (truth, p0)) in [
        (vec![1.6, 1.3, 0.9, 0.15], vec![0.8, 0.5, 0.3, 0.0]),
        (vec![0.9, 2.2, 1.2, 0.05], vec![1.8, 0.9, 0.5, 0.0]),
    ]
    .into_iter()
    .enumerate()
    {
        let y = logistic_y(&lx2, &truth);
        v.push(synth_case(
            "synth-logistic",
            &format!("synth/logistic2000/{i}/far"),
            "far",
            "a/(1+exp(-b*(x-c))) + d",
            lx2.clone(),
            y,
            truth,
            p0,
        ));
    }
    let lx5 = linspace(5000, 0.05, 2.0);
    for (i, (truth, p0)) in [
        (vec![1.6, 1.3, 0.9, 0.15], vec![0.8, 0.5, 0.3, 0.0]),
        (vec![0.9, 2.2, 1.2, 0.05], vec![1.8, 0.9, 0.5, 0.0]),
    ]
    .into_iter()
    .enumerate()
    {
        let y = logistic_y(&lx5, &truth);
        v.push(synth_case(
            "synth-logistic",
            &format!("synth/logistic5000/{i}/far"),
            "far",
            "a/(1+exp(-b*(x-c))) + d",
            lx5.clone(),
            y,
            truth,
            p0,
        ));
    }
    // --- ecoli forms, m=161 over 0..12 h, suite displaced starts ---
    // Truth/p0 vectors are in first-appearance order [b, a, s, c].
    let ex = linspace(161, 0.0, 12.0);
    let span = 12.0f64;
    for (i, (k, c, a, b)) in [(0.8f64, 5.0, 0.9, 0.06), (1.2f64, 3.0, 1.1, 0.03)]
        .into_iter()
        .enumerate()
    {
        let truth = vec![b, a, k.ln(), c];
        let p0 = vec![b, 0.5 * a, k.ln() - 1.0, c + span / 4.0];
        let y = ecoli_logistic_y(&ex, &truth);
        v.push(synth_case(
            "synth-ecoli",
            &format!("synth/ecoli-logistic/{i}/displaced"),
            "far",
            "b + a/(1 + exp(-exp(s)*(x-c)))",
            ex.clone(),
            y,
            truth,
            p0,
        ));
    }
    for (i, (k, c, a, b)) in [(0.55f64, 4.2, 0.85, 0.08), (0.35f64, 6.0, 0.7, 0.1)]
        .into_iter()
        .enumerate()
    {
        let truth = vec![b, a, k.ln(), c];
        let p0 = vec![b, 0.5 * a, k.ln() - 1.0, c + span / 4.0];
        let y = ecoli_gompertz_y(&ex, &truth);
        v.push(synth_case(
            "synth-ecoli",
            &format!("synth/ecoli-gompertz/{i}/displaced"),
            "far",
            "b + a*exp(-exp(-exp(s)*(x-c)))",
            ex.clone(),
            y,
            truth,
            p0,
        ));
    }
    // --- noisy diagnostic (NOT in the 2x class; solved will be false at
    // the noiseless target, loss/steps are the informative columns) ---
    let mut rng = Lcg(0x853c49e6748fea9b);
    let truth = vec![0.06, 0.9, 0.8f64.ln(), 5.0];
    let p0 = vec![0.06, 0.45, 0.8f64.ln() - 1.0, 8.0];
    let mut y = ecoli_logistic_y(&ex, &truth);
    for v in y.iter_mut() {
        *v += 0.005 * rng.gaussian();
    }
    v.push(synth_case(
        "synth-noisy",
        "synth/ecoli-logistic/noisy/displaced",
        "noisy",
        "b + a/(1 + exp(-exp(s)*(x-c)))",
        ex.clone(),
        y,
        truth,
        p0,
    ));
    let truth = vec![0.08, 0.85, 0.55f64.ln(), 4.2];
    let p0 = vec![0.08, 0.425, 0.55f64.ln() - 1.0, 7.2];
    let mut y = ecoli_gompertz_y(&ex, &truth);
    for v in y.iter_mut() {
        *v += 0.005 * rng.gaussian();
    }
    v.push(synth_case(
        "synth-noisy",
        "synth/ecoli-gompertz/noisy/displaced",
        "noisy",
        "b + a*exp(-exp(-exp(s)*(x-c)))",
        ex.clone(),
        y,
        truth,
        p0,
    ));
    v
}

fn parse_csv_f64s(s: &str) -> Vec<f64> {
    s.split(',')
        .filter(|t| !t.is_empty())
        .map(|t| t.trim().parse::<f64>().unwrap())
        .collect()
}

fn panel_tsv_path() -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("GROWTHBENCH_PANEL_TSV") {
        candidates.push(std::path::PathBuf::from(p));
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(std::path::PathBuf::from(m).join("panel_shapes_cases.tsv"));
    }
    candidates.push(std::path::PathBuf::from(
        "bench/trigexplore/fitbench/panel_shapes_cases.tsv",
    ));
    candidates.push(std::path::PathBuf::from("panel_shapes_cases.tsv"));
    candidates.into_iter().find(|p| p.exists())
}

fn y_at_truth(model: &Model, xcols: &[Vec<f64>], truth: &[f64]) -> Vec<f64> {
    let m = xcols[0].len();
    let mut prob = Problem::new(model, xcols.to_vec(), vec![0.0; m], None).unwrap();
    let mut y = vec![0.0; m];
    prob.residual(truth, &mut y);
    y
}

/// Panel TSV cases. `gompertz_only` keeps the 20 shapes/gompertz cases.
fn panel_cases(gompertz_only: bool) -> Option<Vec<Case>> {
    let path = panel_tsv_path()?;
    let text = std::fs::read_to_string(&path).unwrap();
    let mut models: HashMap<String, Model> = HashMap::new();
    let mut out: Vec<Case> = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert!(f.len() >= 7, "bad TSV line for {}", f[0]);
        let id = f[0];
        if gompertz_only && !id.starts_with("shapes/gompertz/") {
            continue;
        }
        let expr = f[1];
        let vars: Vec<String> = f[2]
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
        let target: f64 = f[3].parse().unwrap();
        let truth = parse_csv_f64s(f[4]);
        let p0 = parse_csv_f64s(f[5]);
        let xcols: Vec<Vec<f64>> = f[6..].iter().map(|c| parse_csv_f64s(c)).collect();
        let key = format!("{expr}|{}", vars.join(","));
        let model = models
            .entry(key.clone())
            .or_insert_with(|| compile(expr, &vars, None).unwrap())
            .clone();
        let y = y_at_truth(&model, &xcols, &truth);
        let class = if id.ends_with("/far") { "far" } else { "near" };
        out.push(Case {
            section: if gompertz_only {
                "panel-gompertz"
            } else {
                "panel-all"
            },
            id: id.to_string(),
            class,
            expr: expr.to_string(),
            vars,
            xcols,
            y,
            truth,
            p0,
            target,
        });
    }
    Some(out)
}

fn run_case(
    case: &Case,
    models: &mut HashMap<String, Model>,
    warmed: &mut HashSet<String>,
) -> Rec {
    let key = format!("{}|{}", case.expr, case.vars.join(","));
    let model = models
        .entry(key.clone())
        .or_insert_with(|| compile(&case.expr, &case.vars, None).unwrap())
        .clone();
    let opts = FitOptions {
        budget_ms: BUDGET_MS,
        ..Default::default()
    };
    let mk_data = || Data {
        x: case.xcols.clone(),
        y: case.y.clone(),
        w: None,
        p0: Some(case.p0.clone()),
    };
    if warmed.insert(key) {
        let _ = model.fit(mk_data(), &opts);
    }
    let mut timed: Vec<(f64, symbfitrs::FitResult)> = Vec::new();
    for _ in 0..REPS {
        let t0 = Instant::now();
        let r = model.fit(mk_data(), &opts).expect("fit");
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    // Median-wall rep (middle index after sorting by wall).
    let mut idx: Vec<usize> = (0..timed.len()).collect();
    idx.sort_by(|&a, &b| {
        timed[a]
            .0
            .partial_cmp(&timed[b].0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mid = idx[idx.len() / 2];
    let (wall, r) = &timed[mid];
    let gerr = gate_rel_err(&r.params, &case.truth);
    let solved = (r.status == "converged" || r.status == "stalled")
        && r.loss.is_finite()
        && r.loss <= case.target
        && gerr <= PARAM_TOL;
    Rec {
        id: case.id.clone(),
        section: case.section,
        class: case.class,
        wall_ms: *wall,
        steps: r.steps,
        loss: r.loss,
        gerr,
        status: r.status.to_string(),
        solved,
    }
}

fn summarize(label: &str, recs: &[Rec]) {
    if recs.is_empty() {
        return;
    }
    let solved = recs.iter().filter(|r| r.solved).count();
    let walls: Vec<f64> = recs.iter().map(|r| r.wall_ms).collect();
    let steps: Vec<f64> = recs.iter().map(|r| r.steps as f64).collect();
    println!(
        "SUMMARY {label} S={solved}/{} median_wall={:.3}ms total_wall={:.3}ms median_steps={:.1}",
        recs.len(),
        median(&walls),
        walls.iter().sum::<f64>(),
        median(&steps)
    );
    let unsolved: Vec<&str> = recs
        .iter()
        .filter(|r| !r.solved)
        .map(|r| r.id.as_str())
        .collect();
    if !unsolved.is_empty() {
        println!("SUMMARY {label} unsolved: [{}]", unsolved.join(", "));
    }
}

fn run_cases(label: &str, cases: &[Case]) -> Vec<Rec> {
    let mut models: HashMap<String, Model> = HashMap::new();
    let mut warmed: HashSet<String> = HashSet::new();
    let mut recs: Vec<Rec> = Vec::new();
    for case in cases {
        let rec = run_case(case, &mut models, &mut warmed);
        println!(
            "CASE {} solved={} wall={:.3} steps={} loss={:.3e} gerr={:.3e} status={} [{}:{}]",
            rec.id,
            if rec.solved { "Y" } else { "-" },
            rec.wall_ms,
            rec.steps,
            rec.loss,
            rec.gerr,
            rec.status,
            rec.section,
            rec.class
        );
        recs.push(rec);
    }
    summarize(label, &recs);
    recs
}

fn main() {
    let arm = if cfg!(feature = "structinit") {
        "structinit"
    } else {
        "base"
    };
    let mode = std::env::args().nth(1).unwrap_or_else(|| "growth".to_string());
    println!(
        "growthbench arm={arm} mode={mode} budget_ms={BUDGET_MS} reps={REPS} (structinit feature in this build: {})",
        cfg!(feature = "structinit")
    );
    println!("ecoli fixture bench/fixtures/ecoli_growth.npz present: {}", std::path::Path::new("bench/fixtures/ecoli_growth.npz").exists());
    let mut all_recs: Vec<Rec> = Vec::new();
    if mode == "growth" || mode == "all" {
        match panel_cases(true) {
            Some(cases) => {
                println!("== panel gompertz ({} cases) ==", cases.len());
                all_recs.extend(run_cases("panel-gompertz(all20)", &cases));
                let far: Vec<Case> = cases
                    .into_iter()
                    .filter(|c| c.class == "far")
                    .collect();
                // far subset summary is recomputed from recs below via class tag.
                let _ = far;
            }
            None => println!("PANEL-GOMPERTZ skipped: panel_shapes_cases.tsv not found"),
        }
        let cases = synthetic_cases();
        println!("== synthetic growth ({} cases) ==", cases.len());
        all_recs.extend(run_cases("synthetic(all)", &cases));
    }
    if mode == "panel" || mode == "all" {
        match panel_cases(false) {
            Some(cases) => {
                println!("== panel all shapes ({} cases) ==", cases.len());
                let recs = run_cases("panel-all(164)", &cases);
                all_recs.extend(recs);
            }
            None => println!("PANEL skipped: panel_shapes_cases.tsv not found"),
        }
    }
    // 2x-class summary: growth far/start cases only.
    let class_recs: Vec<Rec> = all_recs
        .into_iter()
        .filter(|r| r.class == "far" && r.section != "panel-all")
        .collect();
    summarize("2xCLASS growth-far", &class_recs);
}
