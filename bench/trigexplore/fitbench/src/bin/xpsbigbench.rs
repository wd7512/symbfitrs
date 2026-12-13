//! XPS MultiPeak k>3 A/B: driver-path base vs struct-init on peak counts
//! {4,6,8}, plus an optional k<=3 regression pass over the shipped TSV.
//!
//! The A/B is across builds (the feature cannot be toggled per fit):
//!
//!   base:        cargo run --release --offline \
//!                  --manifest-path bench/trigexplore/fitbench/Cargo.toml \
//!                  --bin xpsbigbench -- [all|big|small] > /tmp/xpsbig-base.txt
//!   struct-init: same command with `--features structinit` added
//!                  --bin xpsbigbench -- [all|big|small] > /tmp/xpsbig-struct.txt
//!
//! Case file: TSV in the `xpsbench` format (pid, family, k, expr, params,
//! estimate start, perturbed start, x, y), selected by `XPSBIGBENCH_TSV`,
//! with `xps_big_cases.tsv` beside this manifest as the default-named file
//! and the shipped `xps_cases.tsv` as fallback. The big file is generated
//! with the suite builder itself (seed 42, 4 region-stratified spectra,
//! `bench/suites/xps_spectra.py`: `_sample_ids`, `equation`,
//! `initial_params`, `_perturbed`) for peak counts {4,6,8} x families
//! {gaussian, lorentzian, pseudo_voigt} = 36 cases x 2 starts; generate it
//! into the bench dir (or point the env var at the generated file) with:
//!
//!   .venv/bin/python gen_xps_big.py bench/trigexplore/fitbench/xps_big_cases.tsv
//!
//! (the generator mirrors `build()` verbatim; see its docstring). The
//! `small` filter runs the shipped k<=3 cases from `xps_cases.tsv` for the
//! unchanged-numbers regression check.
//!
//! Each run prints one `RESULT` TSV line per (case, start): median wall
//! over reps (default 3, `XPSBIGBENCH_REPS`), and the loss/steps/status of
//! the median-wall rep, plus per-group summaries (`family_k`, pooled `k4`,
//! `k6`, `k8`, class `big`/`small`, and family). Cross-arm quantities
//! (strict-target success at relative 1e-6 with the suite's 1e-12 floor,
//! wall ratios) are computed from the two output files by joining on
//! (pid, start) and taking R = cross-arm best loss per pair.
//!
//! Budget default 25 ms per fit (`XPSBIGBENCH_BUDGET_MS`), matching the
//! k<=3 xpsbench A/B (strict success 25 -> 61 of 72).

use std::collections::HashMap;
use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions, Model};

struct Case {
    pid: String,
    family: String,
    k: String,
    expr: String,
    params: Vec<String>,
    starts: Vec<(String, Vec<f64>)>,
    x: Vec<f64>,
    y: Vec<f64>,
}

fn parse_csv(s: &str) -> Vec<f64> {
    s.split(',')
        .filter(|t| !t.is_empty())
        .map(|t| t.trim().parse::<f64>().unwrap())
        .collect()
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn is_big(k: &str) -> bool {
    matches!(k, "4" | "6" | "8")
}

fn find_tsv() -> std::path::PathBuf {
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("XPSBIGBENCH_TSV") {
        cands.push(p.into());
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        cands.push(std::path::PathBuf::from(m.clone()).join("xps_big_cases.tsv"));
        cands.push(std::path::PathBuf::from(m).join("xps_cases.tsv"));
    }
    cands.push(std::path::PathBuf::from("bench/trigexplore/fitbench/xps_big_cases.tsv"));
    cands.push(std::path::PathBuf::from("bench/trigexplore/fitbench/xps_cases.tsv"));
    cands.push("xps_big_cases.tsv".into());
    cands.push("xps_cases.tsv".into());
    cands
        .into_iter()
        .find(|p| p.exists())
        .unwrap_or_else(|| panic!("no XPS TSV found (see bin header for generation)"))
}

fn load_cases(filter: &str) -> Vec<Case> {
    let path = find_tsv();
    eprintln!("# xpsbigbench tsv={}", path.display());
    let text = std::fs::read_to_string(&path).unwrap();
    let mut cases = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert!(f.len() >= 9, "bad TSV line: {}", f[0]);
        let keep = match filter {
            "all" => true,
            "big" => is_big(f[2]),
            "small" => !is_big(f[2]),
            other => panic!("filter must be all|big|small, got {other}"),
        };
        if keep {
            cases.push(Case {
                pid: f[0].to_string(),
                family: f[1].to_string(),
                k: f[2].to_string(),
                expr: f[3].to_string(),
                params: f[4].split(',').map(|s| s.to_string()).collect(),
                starts: vec![
                    ("estimate".to_string(), parse_csv(f[5])),
                    ("perturbed".to_string(), parse_csv(f[6])),
                ],
                x: parse_csv(f[7]),
                y: parse_csv(f[8]),
            });
        }
    }
    cases
}

struct Rec {
    wall_ms: f64,
    loss: f64,
    steps: usize,
    status: String,
}

fn run_fit_med(
    model: &Model,
    x: &[f64],
    y: &[f64],
    p0: &[f64],
    budget_ms: f64,
    reps: usize,
) -> Rec {
    let opts = FitOptions {
        budget_ms,
        ..Default::default()
    };
    let mut timed = Vec::new();
    for _ in 0..reps {
        let data = Data {
            x: vec![x.to_vec()],
            y: y.to_vec(),
            w: None,
            p0: Some(p0.to_vec()),
        };
        let t0 = Instant::now();
        let r = model.fit(data, &opts);
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    let walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
    let med = median(&walls);
    let idx = timed
        .iter()
        .position(|t| (t.0 - med).abs() < 1e-12)
        .unwrap_or(0);
    match &timed[idx].1 {
        Ok(r) => Rec {
            wall_ms: med,
            loss: r.loss,
            steps: r.steps,
            status: r.status.to_string(),
        },
        Err(_) => Rec {
            wall_ms: med,
            loss: f64::INFINITY,
            steps: 0,
            status: "failure".to_string(),
        },
    }
}

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    assert!(
        matches!(filter.as_str(), "all" | "big" | "small"),
        "filter must be all|big|small"
    );
    let budget_ms: f64 = std::env::var("XPSBIGBENCH_BUDGET_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(25.0);
    let reps: usize = std::env::var("XPSBIGBENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let arm = if cfg!(feature = "structinit") {
        "struct"
    } else {
        "base"
    };
    println!(
        "# xpsbigbench filter={filter} arm={arm} budget_ms={budget_ms} reps={reps} (structinit feature in this build: {})",
        cfg!(feature = "structinit")
    );
    let cases = load_cases(&filter);
    println!("# {} cases", cases.len());
    let mut models: HashMap<String, Model> = HashMap::new();
    let mut warmed: std::collections::HashSet<String> = std::collections::HashSet::new();
    // group -> (walls, steps, losses, deadlines)
    let mut summaries: HashMap<String, (Vec<f64>, Vec<usize>, Vec<f64>, usize)> = HashMap::new();
    for case in &cases {
        let key = format!("{}|{}", case.expr, case.params.join(","));
        let model = models
            .entry(key.clone())
            .or_insert_with(|| {
                compile(&case.expr, &["x".to_string()], Some(&case.params)).unwrap()
            })
            .clone();
        for (start_name, p0) in &case.starts {
            if warmed.insert(format!("{key}|{start_name}")) {
                let _ = run_fit_med(&model, &case.x, &case.y, p0, budget_ms, 1);
            }
            let rec = run_fit_med(&model, &case.x, &case.y, p0, budget_ms, reps);
            println!(
                "RESULT\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6e}\t{}\t{}",
                "xpsbig", arm, case.pid, start_name, case.family, case.k, rec.wall_ms, rec.loss,
                rec.steps, rec.status
            );
            let class = if is_big(&case.k) { "big" } else { "small" };
            for gkey in [
                format!("{}_{}", case.family, case.k),
                format!("k{}", case.k),
                class.to_string(),
                case.family.clone(),
            ] {
                let e = summaries.entry(gkey).or_default();
                e.0.push(rec.wall_ms);
                e.1.push(rec.steps);
                e.2.push(rec.loss);
                if rec.status == "deadline" {
                    e.3 += 1;
                }
            }
        }
    }
    let mut groups: Vec<&String> = summaries.keys().collect();
    groups.sort();
    for g in groups {
        let (walls, steps, losses, dl) = &summaries[g];
        println!(
            "SUMMARY\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3e}\t{}",
            "xpsbig",
            arm,
            g,
            walls.len(),
            median(walls),
            median(&steps.iter().map(|&s| s as f64).collect::<Vec<_>>()),
            median(losses),
            dl
        );
    }
}
