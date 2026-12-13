//! XPS quality-budget A/B: does the struct-init rescue survive the
//! gate's 20x (500 ms) budget, or does the base arm catch up given time?
//!
//! Unified version of `xpsbench` (k<=3) and `xpsbigbench` (k in {4,6,8})
//! with a single explicit budget knob, so the 25 ms and 500 ms runs are
//! the same binary/config differing only in `--budget-ms`:
//!
//!   cargo run --release --offline \
//!     --manifest-path bench/trigexplore/fitbench/Cargo.toml \
//!     --bin xpsquality -- [small|big|all] [--budget-ms N] [--reps R]
//!       > /tmp/xpsq-{base,struct}-{25,500}.txt
//!   (struct arm: add `--features structinit` to cargo)
//!
//! Budget resolution order: `--budget-ms` CLI > bare numeric positional
//! > `XPSQUALITY_BUDGET_MS` > `XPSBENCH_BUDGET_MS` /
//! `XPSBIGBENCH_BUDGET_MS` (the predecessor bins' env knobs) > 25 ms.
//! Reps likewise (`--reps` > positional > `XPSQUALITY_REPS` >
//! `XPSBENCH_REPS`/`XPSBIGBENCH_REPS` > 3). The predecessor bins already
//! had env-only budget knobs; this bin keeps them working and adds the
//! CLI form so a run's budget is visible in its command line and header.
//!
//! Cases: `small` = k in {1,2,3} from the shipped `xps_cases.tsv`
//! (4 spectra x 3 families x 3 peak counts = 36 cases x 2 starts = 72
//! pairs). `big` = k in {4,6,8} from `xps_big_cases.tsv` beside this
//! manifest (same builder, 36 cases x 2 starts = 72 pairs; see
//! `xpsbigbench` header for generation), located via
//! `XPSQUALITY_BIG_TSV` / `XPSBIGBENCH_TSV` / manifest dir. If no big
//! TSV exists, falls back to the 9 big ceiling cases embedded in
//! `xps_cases.tsv` (1 spectrum; a warning is printed to stderr).
//! `all` merges both classes, deduplicated by pid.
//!
//! Output format matches the predecessor bins (`RESULT` TSV per
//! (case, start): median wall over reps plus loss/steps/status of the
//! median-wall rep, `SUMMARY` per group), so cross-arm analysis is
//! unchanged: strict-target success at relative 1e-6 with the suite's
//! 1e-12 floor (`bench/configs/xps_spectra.toml`) means
//! `L - R <= 1e-6 * max(R, 1e-12)` with `R` the cross-arm best loss
//! for that (pid, start) *at the same budget*.

use std::collections::{HashMap, HashSet};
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

fn is_small(k: &str) -> bool {
    matches!(k, "1" | "2" | "3")
}

fn manifest_dir() -> Option<std::path::PathBuf> {
    std::env::var("CARGO_MANIFEST_DIR").ok().map(Into::into)
}

fn small_tsv() -> std::path::PathBuf {
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    for key in ["XPSQUALITY_TSV", "XPSBENCH_TSV"] {
        if let Ok(p) = std::env::var(key) {
            cands.push(p.into());
        }
    }
    if let Some(m) = manifest_dir() {
        cands.push(m.join("xps_cases.tsv"));
    }
    cands.push(std::path::PathBuf::from(
        "bench/trigexplore/fitbench/xps_cases.tsv",
    ));
    cands.push("xps_cases.tsv".into());
    cands
        .into_iter()
        .find(|p| p.exists())
        .unwrap_or_else(|| panic!("xps_cases.tsv not found"))
}

/// Big TSV, plus whether it is the real 36-case file or the
/// `xps_cases.tsv` fallback (9 one-spectrum ceiling cases).
fn big_tsv() -> (std::path::PathBuf, bool) {
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    for key in ["XPSQUALITY_BIG_TSV", "XPSBIGBENCH_TSV"] {
        if let Ok(p) = std::env::var(key) {
            cands.push(p.into());
        }
    }
    if let Some(m) = manifest_dir() {
        cands.push(m.join("xps_big_cases.tsv"));
    }
    cands.push(std::path::PathBuf::from(
        "bench/trigexplore/fitbench/xps_big_cases.tsv",
    ));
    cands.push("xps_big_cases.tsv".into());
    if let Some(p) = cands.into_iter().find(|p| p.exists()) {
        return (p, false);
    }
    (small_tsv(), true)
}

fn load_tsv_into(
    path: &std::path::Path,
    keep_big: Option<bool>,
    seen: &mut HashSet<String>,
    out: &mut Vec<Case>,
) {
    let text = std::fs::read_to_string(path).unwrap();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert!(f.len() >= 9, "bad TSV line: {}", f[0]);
        let keep = match keep_big {
            None => true,
            Some(true) => is_big(f[2]),
            Some(false) => is_small(f[2]),
        };
        if keep && seen.insert(f[0].to_string()) {
            out.push(Case {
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
}

fn load_cases(filter: &str) -> Vec<Case> {
    let mut cases = Vec::new();
    let mut seen = HashSet::new();
    if filter == "small" || filter == "all" {
        let p = small_tsv();
        eprintln!("# xpsquality small tsv={}", p.display());
        load_tsv_into(&p, Some(false), &mut seen, &mut cases);
    }
    if filter == "big" || filter == "all" {
        let (p, fallback) = big_tsv();
        eprintln!("# xpsquality big tsv={} fallback={}", p.display(), fallback);
        if fallback {
            eprintln!("# WARNING: no xps_big_cases.tsv; using the 9 big ceiling cases in xps_cases.tsv (18 pairs, not 72)");
        }
        load_tsv_into(&p, Some(true), &mut seen, &mut cases);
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

fn env_f64(keys: &[&str]) -> Option<f64> {
    keys.iter()
        .filter_map(|k| std::env::var(k).ok())
        .filter_map(|s| s.parse().ok())
        .next()
}

fn env_usize(keys: &[&str]) -> Option<usize> {
    keys.iter()
        .filter_map(|k| std::env::var(k).ok())
        .filter_map(|s| s.parse().ok())
        .next()
}

fn parse_args() -> (String, f64, usize) {
    let mut filter = "all".to_string();
    let mut budget: Option<f64> = None;
    let mut reps: Option<usize> = None;
    let mut positional: Vec<String> = Vec::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--budget-ms" {
            i += 1;
            budget = Some(args[i].parse().expect("--budget-ms needs a number"));
        } else if let Some(v) = a.strip_prefix("--budget-ms=") {
            budget = Some(v.parse().expect("--budget-ms needs a number"));
        } else if a == "--reps" {
            i += 1;
            reps = Some(args[i].parse().expect("--reps needs a number"));
        } else if let Some(v) = a.strip_prefix("--reps=") {
            reps = Some(v.parse().expect("--reps needs a number"));
        } else if matches!(a.as_str(), "small" | "big" | "all") {
            filter = a.clone();
        } else {
            positional.push(a.clone());
        }
        i += 1;
    }
    // Bare numeric positionals: first is budget_ms, second is reps.
    if let Some(b) = positional.first() {
        if budget.is_none() {
            budget = Some(b.parse().expect("positional budget must be a number"));
        }
    }
    if let Some(r) = positional.get(1) {
        if reps.is_none() {
            reps = Some(r.parse().expect("positional reps must be a number"));
        }
    }
    let budget_ms = budget
        .or_else(|| env_f64(&["XPSQUALITY_BUDGET_MS", "XPSBENCH_BUDGET_MS", "XPSBIGBENCH_BUDGET_MS"]))
        .unwrap_or(25.0);
    let reps = reps
        .or_else(|| env_usize(&["XPSQUALITY_REPS", "XPSBENCH_REPS", "XPSBIGBENCH_REPS"]))
        .unwrap_or(3);
    (filter, budget_ms, reps)
}

fn main() {
    let (filter, budget_ms, reps) = parse_args();
    let arm = if cfg!(feature = "structinit") {
        "struct"
    } else {
        "base"
    };
    println!(
        "# xpsquality filter={filter} arm={arm} budget_ms={budget_ms} reps={reps} (structinit feature in this build: {}, doglegf feature in this build: {})",
        cfg!(feature = "structinit"),
        cfg!(feature = "doglegf")
    );
    let cases = load_cases(&filter);
    println!("# {} cases", cases.len());
    let mut models: HashMap<String, Model> = HashMap::new();
    let mut warmed: HashSet<String> = HashSet::new();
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
                "xpsq", arm, case.pid, start_name, case.family, case.k, rec.wall_ms, rec.loss,
                rec.steps, rec.status
            );
            let class = if is_big(&case.k) { "big" } else { "small" };
            for gkey in [
                format!("{}_{}", case.family, case.k),
                format!("k{}", case.k),
                class.to_string(),
                "all".to_string(),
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
            "xpsq",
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
