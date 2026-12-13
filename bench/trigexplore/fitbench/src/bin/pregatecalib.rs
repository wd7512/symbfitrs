//! Pre-gate calibration: tabulate loss(p0)/scale for every bench case.
//!
//! For each (case, start) this prints one TSV line with the loss at the
//! caller's start (one residual eval through `Problem`), the data scales
//! mean(y_eff^2) and var(y_eff) (y_eff = w*y, or y unweighted), their
//! ratios, and m*p. Join with the xpsbench base/struct RESULT files to
//! label each pair already-solved (base strict-succeeds) vs rescued
//! (base fails, struct succeeds) vs both-fail, and pick the loss-ratio
//! threshold that separates rescued from already-solved.
//!
//! Modes:
//!   xps      bench/trigexplore/fitbench/xps_cases.tsv (45 cases x 2 starts)
//!   stringer bench/trigexplore/fitbench/stringer_dg_cases.tsv (26 cases)
//!   panel    bench/trigexplore/fitbench/panel_shapes_cases.tsv (164 cases;
//!            y regenerated at truth through the tape, as in structinitbench)
//!   shapes   $PREGATE_SHAPES_TSV (same column layout as panel; used for the
//!            36-case shapes FRONTIER set generated from the gate workload)

use std::collections::HashMap;

use symbfitrs::problem::Problem;
use symbfitrs::{compile, Model};

fn parse_csv(s: &str) -> Vec<f64> {
    s.split(',')
        .filter(|t| !t.is_empty())
        .map(|t| t.trim().parse::<f64>().unwrap())
        .collect()
}

fn find_tsv(name: &str) -> std::path::PathBuf {
    let env_key = match name {
        "xps_cases.tsv" => "XPSBENCH_TSV",
        "stringer_dg_cases.tsv" => "STRINGERBENCH_TSV",
        _ => "PREGATE_SHAPES_TSV",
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
        .unwrap_or_else(|| panic!("{name} not found"))
}

/// One calibration record; `start` is the start name ("" for shapes TSVs,
/// which carry a single start per case).
struct Rec {
    dataset: String,
    pid: String,
    start: String,
    group: String, // family_k for XPS, shape name for shapes, double_gaussian
    k: String,
    m: usize,
    p: usize,
    loss_p0: f64,
    scale_meany2: f64,
    scale_var: f64,
}

fn emit(r: &Rec) {
    let ratio_mean = if r.scale_meany2 > 0.0 {
        r.loss_p0 / r.scale_meany2
    } else {
        f64::INFINITY
    };
    let ratio_var = if r.scale_var > 0.0 {
        r.loss_p0 / r.scale_var
    } else {
        f64::INFINITY
    };
    println!(
        "CALIB\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{}",
        r.dataset,
        r.pid,
        r.start,
        r.group,
        r.k,
        r.m,
        r.p,
        r.loss_p0,
        r.scale_meany2,
        r.scale_var,
        ratio_mean,
        ratio_var,
        r.m * r.p
    );
}

fn scales(y: &[f64]) -> (f64, f64) {
    let m = y.len() as f64;
    let mean: f64 = y.iter().sum::<f64>() / m;
    let meany2: f64 = y.iter().map(|v| v * v).sum::<f64>() / m;
    let var: f64 = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / m;
    (meany2, var)
}

fn loss_at(
    model: &Model,
    xcols: &[Vec<f64>],
    y: &[f64],
    p0: &[f64],
) -> f64 {
    let mut prob = Problem::new(model, xcols.to_vec(), y.to_vec(), None).unwrap();
    let mut buf = vec![0.0; y.len()];
    let sse = prob.residual(p0, &mut buf);
    prob.loss(sse)
}

fn y_at_truth(model: &Model, xcols: &[Vec<f64>], truth: &[f64]) -> Vec<f64> {
    let m = xcols[0].len();
    let mut prob = Problem::new(model, xcols.to_vec(), vec![0.0; m], None).unwrap();
    let mut y = vec![0.0; m];
    prob.residual(truth, &mut y);
    y
}

fn run_xps_like(mode: &str) {
    let path = find_tsv(match mode {
        "stringer" => "stringer_dg_cases.tsv",
        _ => "xps_cases.tsv",
    });
    let text = std::fs::read_to_string(&path).unwrap();
    let mut models: HashMap<String, Model> = HashMap::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let (pid, group, k, expr, params, starts, x, y) = if mode == "stringer" {
            (
                f[0].to_string(),
                "double_gaussian".to_string(),
                "2".to_string(),
                f[1].to_string(),
                f[2].split(',').map(|s| s.to_string()).collect::<Vec<_>>(),
                vec![("estimate".to_string(), parse_csv(f[3]))],
                parse_csv(f[4]),
                parse_csv(f[5]),
            )
        } else {
            (
                f[0].to_string(),
                format!("{}_{}", f[1], f[2]),
                f[2].to_string(),
                f[3].to_string(),
                f[4].split(',').map(|s| s.to_string()).collect::<Vec<_>>(),
                vec![
                    ("estimate".to_string(), parse_csv(f[5])),
                    ("perturbed".to_string(), parse_csv(f[6])),
                ],
                parse_csv(f[7]),
                parse_csv(f[8]),
            )
        };
        let key = format!("{}|{}", expr, params.join(","));
        let model = models
            .entry(key)
            .or_insert_with(|| compile(&expr, &["x".to_string()], Some(&params)).unwrap())
            .clone();
        let (s_mean, s_var) = scales(&y);
        for (start_name, p0) in &starts {
            let loss = loss_at(&model, &[x.clone()], &y, p0);
            emit(&Rec {
                dataset: mode.to_string(),
                pid: pid.clone(),
                start: start_name.clone(),
                group: group.clone(),
                k: k.clone(),
                m: x.len(),
                p: p0.len(),
                loss_p0: loss,
                scale_meany2: s_mean,
                scale_var: s_var,
            });
        }
    }
}

fn run_shapes(mode: &str) {
    // Panel and frontier-shapes TSVs share the structinitbench layout:
    // id, expr, variables_csv, target_loss, truth_csv, p0_csv, xcol_csv...
    let name = if mode == "frontier" {
        std::env::var("PREGATE_SHAPES_TSV").unwrap_or_else(|_| "frontier_shapes_cases.tsv".into())
    } else {
        "panel_shapes_cases.tsv".to_string()
    };
    let path = find_tsv(&name);
    let text = std::fs::read_to_string(&path).unwrap();
    let mut models: HashMap<String, Model> = HashMap::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert!(f.len() >= 7, "bad TSV line for {}", f[0]);
        let id = f[0];
        let vars: Vec<String> = f[2]
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
        let truth = parse_csv(f[4]);
        let p0 = parse_csv(f[5]);
        let xcols: Vec<Vec<f64>> = f[6..].iter().map(|c| parse_csv(c)).collect();
        let key = format!("{}|{}", f[1], vars.join(","));
        let model = models
            .entry(key)
            .or_insert_with(|| compile(f[1], &vars, None).unwrap())
            .clone();
        let y = y_at_truth(&model, &xcols, &truth);
        let (s_mean, s_var) = scales(&y);
        let loss = loss_at(&model, &xcols, &y, &p0);
        let shape = id
            .strip_prefix("shapes/")
            .and_then(|r| r.split('/').next())
            .unwrap_or("")
            .to_string();
        let suffix = id.rsplit('/').next().unwrap_or("").to_string();
        emit(&Rec {
            dataset: mode.to_string(),
            pid: id.to_string(),
            start: suffix,
            group: shape,
            k: String::new(),
            m: y.len(),
            p: p0.len(),
            loss_p0: loss,
            scale_meany2: s_mean,
            scale_var: s_var,
        });
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "xps".to_string());
    assert!(
        ["xps", "stringer", "panel", "frontier"].contains(&mode.as_str()),
        "mode must be xps|stringer|panel|frontier"
    );
    println!("# pregatecalib mode={mode} cols: CALIB dataset pid start group k m p loss_p0 scale_meany2 scale_var ratio_meany2 ratio_var work");
    match mode.as_str() {
        "panel" | "frontier" => run_shapes(&mode),
        _ => run_xps_like(&mode),
    }
}
