//! Impedance structural-start A/B on the real impedance suite
//! (`bench/configs/impedance.toml`: 25 problems x 2 starts).
//!
//! The A/B is across builds (the feature cannot be toggled per fit):
//!
//!   base:        cargo run --release --offline \
//                  --manifest-path bench/trigexplore/fitbench/Cargo.toml \
//                  --bin impedanceinit > /tmp/imp-base.txt
//!   struct-init: same command with `--features structinit` added
//!                  --bin impedanceinit > /tmp/imp-struct.txt
//!
//! Each run prints one `RESULT` TSV line per (case, start): median wall
//! over reps (default 3, `IMPEDANCEBENCH_REPS`), and the loss/steps/status
//! of the median-wall rep, plus per-group summaries. Cross-arm quantities
//! (wall ratio at matched loss, relative-target success) are computed
//! from the two output files: success at relative target `t` (suite
//! config `bench/configs/impedance.toml`: targets [1e-2, 1e-6], floor
//! 1e-12) means `L - R <= t * max(R, 1e-12)` with `R` the cross-arm best
//! median loss for that (case, start) (for fixed-time problems the
//! suite's certified weighted-OLS reference is also in the TSV).
//!
//! Cases (`impedance_cases.tsv`, generated once): the suite builder
//! (`bench/suites/impedance.py: build` over the in-tree fixtures in
//! `bench/fixtures/impedance/` — `bench.prepare` has no impedance
//! dataset) with `np.random.default_rng(42)`, exported through
//! `bench.fitter.export.symbolic_form` (the same SymPy-printed
//! expression the native bench runner compiles), both suite starts
//! (`estimate`, `perturbed`), the three stacked data columns
//! (`x = omega/max(omega)`, selector columns `u`/`v`), targets and
//! modulus weights.
//!
//! Budget default 25 ms per fit (`IMPEDANCEBENCH_BUDGET_MS`).

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions, Model};

struct Case {
    pid: String,
    group: String, // model_name: fixed_rc{k} / free_rc{k} / parallel_rlc
    family: String, // fixed / free / circuit
    k: String,
    expr: String,
    params: Vec<String>,
    starts: Vec<(String, Vec<f64>)>,
    cols: Vec<Vec<f64>>,
    y: Vec<f64>,
    w: Vec<f64>,
    #[allow(dead_code)]
    ref_loss: Option<f64>,
}

fn parse_csv(s: &str) -> Vec<f64> {
    if s.is_empty() {
        return Vec::new();
    }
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

fn find_tsv() -> std::path::PathBuf {
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("IMPEDANCEBENCH_TSV") {
        cands.push(p.into());
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        cands.push(std::path::PathBuf::from(m).join("impedance_cases.tsv"));
    }
    cands.push(
        std::path::PathBuf::from("bench/trigexplore/fitbench").join("impedance_cases.tsv"),
    );
    cands.push("impedance_cases.tsv".into());
    cands
        .into_iter()
        .find(|p| p.exists())
        .unwrap_or_else(|| panic!("impedance_cases.tsv not found (see bin header for generation)"))
}

fn family_of(group: &str) -> String {
    if group.starts_with("fixed") {
        "fixed".to_string()
    } else if group.starts_with("free") {
        "free".to_string()
    } else {
        "circuit".to_string()
    }
}

fn load_cases() -> Vec<Case> {
    let path = find_tsv();
    let text = std::fs::read_to_string(&path).unwrap();
    let mut cases = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert!(f.len() >= 13, "bad TSV line: {}", f[0]);
        let group = f[1].to_string();
        cases.push(Case {
            family: family_of(&group),
            group,
            pid: f[0].to_string(),
            k: f[2].to_string(),
            expr: f[3].to_string(),
            params: f[4].split(',').map(|s| s.to_string()).collect(),
            starts: vec![
                ("estimate".to_string(), parse_csv(f[5])),
                ("perturbed".to_string(), parse_csv(f[6])),
            ],
            cols: vec![parse_csv(f[7]), parse_csv(f[8]), parse_csv(f[9])],
            y: parse_csv(f[10]),
            w: parse_csv(f[11]),
            ref_loss: if f[12].is_empty() {
                None
            } else {
                f[12].parse().ok()
            },
        });
    }
    cases
}

struct Rec {
    wall_ms: f64,
    loss: f64,
    steps: usize,
    status: String,
    est_ms: f64,
}

/// Structural candidate from the compiled model (Voigt pattern only;
/// `None` — the plain start — in the base build and for the fixed-time
/// and circuit models). The driver path itself consumes only
/// single-column patterns, so this bin applies the estimator by hand
/// and charges its median time to the fit wall.
#[cfg(feature = "structinit")]
fn voigt_candidate(model: &Model, case: &Case, p0: &[f64]) -> Option<Vec<f64>> {
    symbfitrs::structinit::estimate_voigt_compiled(model, p0, &case.cols, &case.y, Some(&case.w))
}

#[cfg(not(feature = "structinit"))]
fn voigt_candidate(_model: &Model, _case: &Case, _p0: &[f64]) -> Option<Vec<f64>> {
    None
}

fn est_median_ms(model: &Model, case: &Case, p0: &[f64], reps: usize) -> f64 {
    let mut walls = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let _ = voigt_candidate(model, case, p0);
        walls.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    median(&walls)
}

fn run_fit_med(
    model: &Model,
    cols: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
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
            x: cols.to_vec(),
            y: y.to_vec(),
            w: Some(w.to_vec()),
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
            est_ms: 0.0,
        },
        Err(_) => Rec {
            wall_ms: med,
            loss: f64::INFINITY,
            steps: 0,
            status: "failure".to_string(),
            est_ms: 0.0,
        },
    }
}

fn main() {
    let budget_ms: f64 = std::env::var("IMPEDANCEBENCH_BUDGET_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(25.0);
    let reps: usize = std::env::var("IMPEDANCEBENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let arm = if cfg!(feature = "structinit") {
        "struct"
    } else {
        "base"
    };
    println!(
        "# impedanceinit arm={arm} budget_ms={budget_ms} reps={reps} (structinit feature in this build: {})",
        cfg!(feature = "structinit")
    );
    let cases = load_cases();
    println!("# {} cases", cases.len());
    let mut models: HashMap<String, Model> = HashMap::new();
    let mut warmed: HashSet<String> = HashSet::new();
    // group -> (walls, steps, losses, deadlines)
    let mut summaries: HashMap<String, (Vec<f64>, Vec<usize>, Vec<f64>, usize)> = HashMap::new();
    let mut fam_summaries: HashMap<String, (Vec<f64>, Vec<usize>, Vec<f64>, usize)> =
        HashMap::new();
    for case in &cases {
        let key = format!(
            "{}|{}|x,u,v",
            case.expr,
            case.params.join(",")
        );
        let model = models
            .entry(key.clone())
            .or_insert_with(|| {
                compile(
                    &case.expr,
                    &["x".to_string(), "u".to_string(), "v".to_string()],
                    Some(&case.params),
                )
                .unwrap()
            })
            .clone();
        for (start_name, p0) in &case.starts {
            if warmed.insert(format!("{key}|{start_name}")) {
                let _ = run_fit_med(&model, &case.cols, &case.y, &case.w, p0, budget_ms, 1);
            }
            let cand = voigt_candidate(&model, case, p0);
            let est_ms = if cand.is_some() {
                est_median_ms(&model, case, p0, reps)
            } else {
                0.0
            };
            let fit_p0: &[f64] = cand.as_deref().unwrap_or(p0);
            let mut rec = run_fit_med(&model, &case.cols, &case.y, &case.w, fit_p0, budget_ms, reps);
            rec.wall_ms += est_ms;
            rec.est_ms = est_ms;
            println!(
                "RESULT\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6e}\t{}\t{}\t{:.6}",
                arm,
                case.pid,
                start_name,
                case.family,
                case.k,
                rec.wall_ms,
                rec.loss,
                rec.steps,
                rec.status,
                rec.est_ms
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
            "SUMMARY\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3e}\t{}",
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
            "SUMMARY-FAMILY\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3e}\t{}",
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
