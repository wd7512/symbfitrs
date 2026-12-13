//! Shared-width / linked-centre structural starts: driver-path A/B on the
//! real XPS suite and on Stringer `double_gaussian` panel-style cases.
//!
//! The A/B is across builds (the feature cannot be toggled per fit):
//!
//!   base:        cargo run --release --offline \
//!                  --manifest-path bench/trigexplore/fitbench/Cargo.toml \
//!                  --bin xpsbench -- [xps|stringer] > /tmp/xps-base.txt
//!   struct-init: same command with `--features structinit` added
//!                  --bin xpsbench -- [xps|stringer] > /tmp/xps-struct.txt
//!
//! Each run prints one `RESULT` TSV line per (case, start): median wall
//! over reps (default 3, `XPSBENCH_REPS`), and the loss/steps/status of
//! the median-wall rep, plus per-group summaries. Cross-arm quantities
//! (wall ratio at matched loss, relative-target success) are computed
//! from the two output files: success at relative target `t` (suite
//! config `bench/configs/xps_spectra.toml`: targets [1e-2, 1e-6],
//! floor 1e-12) means `L - R <= t * max(R, 1e-12)` with `R` the
//! cross-arm best median loss for that (case, start).
//!
//! XPS cases (`xps_cases.tsv`, generated once): the suite builder
//! (`bench/suites/xps_spectra.py`: `load_curves`, `_sample_ids` with
//! seed 42, `equation`, `initial_params`, `_perturbed`) over the
//! measured corpus (`uv run --no-sync python -m bench.fetch_xps`;
//! note `bench.prepare` has no `xps` dataset in this checkout), for
//! 4 stratified spectra x peak counts {1,2,3} x families
//! {gaussian, lorentzian, pseudo_voigt} = 36 cases (both suite starts,
//! `estimate` and `perturbed`), plus 9 ceiling probes at peak counts
//! {4,6,8} on the first sampled spectrum (struct-init bails above
//! 3 peaks). Expressions/starts are the suite's own strings.
//!
//! Stringer cases (`stringer_dg_cases.tsv`, generated once): the 9
//! panel + subsequent frontier `double_gaussian` cells (26 total,
//! `bench/panel/panel-v2.json` order) from `bench/fixtures/stringer2019.npz`,
//! suite `estimate_peaks`/`initial_params` starts, Rust `wrap(x-m-pi)`
//! expression mirroring `bench/suites/stringer2019.py:49-52`.
//!
//! Budget default 25 ms per fit (`XPSBENCH_BUDGET_MS`).

use std::collections::HashMap;
use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions, Model};

struct Case {
    pid: String,
    group: String, // family_k for XPS, "double_gaussian" for Stringer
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

fn find_tsv(name: &str) -> std::path::PathBuf {
    let env_key = if name.contains("xps") {
        "XPSBENCH_TSV"
    } else {
        "STRINGERBENCH_TSV"
    };
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(p) = std::env::var(env_key) {
        cands.push(p.into());
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        cands.push(std::path::PathBuf::from(m).join(name));
    }
    cands.push(std::path::PathBuf::from("bench/trigexplore/fitbench").join(name));
    cands.push(name.into());
    cands
        .into_iter()
        .find(|p| p.exists())
        .unwrap_or_else(|| panic!("{name} not found (see bin header for generation)"))
}

fn load_cases(mode: &str) -> Vec<Case> {
    let path = find_tsv(match mode {
        "stringer" => "stringer_dg_cases.tsv",
        _ => "xps_cases.tsv",
    });
    let text = std::fs::read_to_string(&path).unwrap();
    let mut cases = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if mode == "stringer" {
            assert!(f.len() >= 6, "bad TSV line: {}", f[0]);
            cases.push(Case {
                pid: f[0].to_string(),
                group: "double_gaussian".to_string(),
                family: "double_gaussian".to_string(),
                k: "2".to_string(),
                expr: f[1].to_string(),
                params: f[2].split(',').map(|s| s.to_string()).collect(),
                starts: vec![("estimate".to_string(), parse_csv(f[3]))],
                x: parse_csv(f[4]),
                y: parse_csv(f[5]),
            });
        } else {
            assert!(f.len() >= 9, "bad TSV line: {}", f[0]);
            cases.push(Case {
                pid: f[0].to_string(),
                group: format!("{}_{}", f[1], f[2]),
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
    let mode = std::env::args().nth(1).unwrap_or_else(|| "xps".to_string());
    assert!(mode == "xps" || mode == "stringer", "mode must be xps|stringer");
    let budget_ms: f64 = std::env::var("XPSBENCH_BUDGET_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(25.0);
    let reps: usize = std::env::var("XPSBENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let arm = if cfg!(feature = "structinit") {
        "struct"
    } else {
        "base"
    };
    println!(
        "# xpsbench mode={mode} arm={arm} budget_ms={budget_ms} reps={reps} (structinit feature in this build: {})",
        cfg!(feature = "structinit")
    );
    let cases = load_cases(&mode);
    println!("# {} cases", cases.len());
    let mut models: HashMap<String, Model> = HashMap::new();
    let mut warmed: std::collections::HashSet<String> = std::collections::HashSet::new();
    // group -> (walls, steps, losses, deadlines) per arm
    let mut summaries: HashMap<String, (Vec<f64>, Vec<usize>, Vec<f64>, usize)> = HashMap::new();
    let mut fam_summaries: HashMap<String, (Vec<f64>, Vec<usize>, Vec<f64>, usize)> =
        HashMap::new();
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
                mode,
                arm,
                case.pid,
                start_name,
                case.family,
                case.k,
                rec.wall_ms,
                rec.loss,
                rec.steps,
                rec.status
            );
            for (map, gkey) in [
                (&mut summaries, case.group.clone()),
                (&mut fam_summaries, case.family.clone()),
            ] {
                let e = map.entry(gkey).or_default();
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
            mode,
            arm,
            g,
            walls.len(),
            median(walls),
            median(&steps.iter().map(|&s| s as f64).collect::<Vec<_>>()),
            median(losses),
            dl
        );
    }
    let mut fams: Vec<&String> = fam_summaries.keys().collect();
    fams.sort();
    for g in fams {
        let (walls, steps, losses, dl) = &fam_summaries[g];
        println!(
            "SUMMARY-FAMILY\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3e}\t{}",
            mode,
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
