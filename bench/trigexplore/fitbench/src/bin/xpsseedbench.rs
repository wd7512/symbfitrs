//! XPS estimator seed quality: run the struct-init estimator directly
//! (`structinit::estimate_compiled`, needs the `structinit` feature) and
//! score the candidate it returns, before any LM steps.
//!
//! Two sections, one binary; build twice (before/after an estimator
//! change) and diff the outputs case by case:
//!
//!   cargo run --release --offline \
//!     --manifest-path bench/trigexplore/fitbench/Cargo.toml \
//!     --bin xpsseedbench --features structinit > /tmp/xpsseed-{old,new}.txt
//!
//! TSV section: every case/start in the shipped `xps_cases.tsv` (same
//! discovery as `xpsquality`): candidate seed MSE vs start MSE (manual
//! XPS-form evaluation in this bin), estimator wall (median of 5),
//! candidate centres/HWHMs by parameter name.
//!
//! Synthetic section: 120 deterministic XPS-form cases (families cycle,
//! k = 1+trial%3, noise 0/2/5% of max height, overlap alternate trials,
//! m=401) with known truth: max centre error and max |log width ratio|
//! after sorting, per trial.

use std::collections::HashMap;
use std::time::Instant;

use symbfitrs::{compile, Model};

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

fn tsv_path() -> std::path::PathBuf {
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("XPSSEED_TSV") {
        cands.push(p.into());
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        cands.push(std::path::PathBuf::from(m).join("xps_cases.tsv"));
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

/// XPS-form prediction for a named parameter vector (suite equation).
fn predict(params: &[String], theta: &[f64], family: &str, k: usize, x: &[f64]) -> Vec<f64> {
    let at = |name: &str| -> f64 {
        match params.iter().position(|p| p == name) {
            Some(i) => theta[i],
            None => 0.0,
        }
    };
    let (b, slope) = (at("b"), at("slope"));
    x.iter()
        .map(|&xi| {
            let mut v = b + slope * xi;
            for j in 0..k {
                let (h, c, w) = (
                    at(&format!("h{j}")),
                    at(&format!("c{j}")),
                    at(&format!("w{j}")),
                );
                let z = (xi - c) / w.exp();
                let g = (-std::f64::consts::LN_2 * z * z).exp();
                let l = 1.0 / (1.0 + z * z);
                v += h * match family {
                    "gaussian" => g,
                    "lorentzian" => l,
                    _ => {
                        let r = at(&format!("r{j}"));
                        r * l + (1.0 - r) * g
                    }
                };
            }
            v
        })
        .collect()
}

fn mse(params: &[String], theta: &[f64], family: &str, k: usize, x: &[f64], y: &[f64]) -> f64 {
    let yh = predict(params, theta, family, k, x);
    yh.iter()
        .zip(y)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / y.len() as f64
}

fn centres_hwhms(params: &[String], theta: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut cs = Vec::new();
    let mut hs = Vec::new();
    for j in 0..k {
        let ci = params.iter().position(|p| p == &format!("c{j}")).unwrap();
        let wi = params.iter().position(|p| p == &format!("w{j}")).unwrap();
        cs.push(theta[ci]);
        hs.push(theta[wi].exp());
    }
    (cs, hs)
}

fn est_med(model: &Model, p0: &[f64], x: &[f64], y: &[f64]) -> (Option<Vec<f64>>, f64) {
    let mut times = Vec::new();
    let mut cand = None;
    for _ in 0..5 {
        let t0 = Instant::now();
        cand = symbfitrs::structinit::estimate_compiled(model, p0, x, y, None);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    (cand, median(&times))
}

fn fmtv(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.6}"))
        .collect::<Vec<_>>()
        .join(",")
}

// ---------- synthetic generator (deterministic LCG + Box-Muller) ----------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uni(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uni()
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uni().max(1e-300);
        let u2 = self.uni();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn xps_expr(k: usize, family: &str) -> (String, Vec<String>) {
    let mut names = vec!["b".to_string(), "slope".to_string()];
    let mut terms = vec!["b".to_string(), "slope*x".to_string()];
    for j in 0..k {
        let (h, c, w) = (format!("h{j}"), format!("c{j}"), format!("w{j}"));
        let z = format!("((x-{c})/exp({w}))");
        let gauss = format!("exp(-log(2)*{z}**2)");
        let lorentz = format!("1/(1+{z}**2)");
        match family {
            "gaussian" => {
                terms.push(format!("{h}*{gauss}"));
                names.extend([h, c, w]);
            }
            "lorentzian" => {
                terms.push(format!("{h}*{lorentz}"));
                names.extend([h, c, w]);
            }
            _ => {
                let r = format!("r{j}");
                terms.push(format!("{h}*({r}*{lorentz}+(1-{r})*{gauss})"));
                names.extend([h, c, w, r]);
            }
        }
    }
    (terms.join(" + "), names)
}

fn synth_section() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let m = 401usize;
    let x: Vec<f64> = (0..m)
        .map(|i| -1.0 + 2.0 * i as f64 / (m - 1) as f64)
        .collect();
    for trial in 0..120usize {
        let family = ["gaussian", "lorentzian", "pseudo_voigt"][trial % 3];
        let k = 1 + trial % 3;
        let noise = [0.0f64, 0.02, 0.05][(trial / 3) % 3];
        let overlap = (trial / 9) % 2 == 0;
        let mut centres: Vec<f64> = (0..k).map(|_| rng.range(-0.8, 0.8)).collect();
        if overlap && k >= 2 {
            centres = (0..k).map(|_| rng.range(-0.5, 0.5)).collect();
            centres[1] = centres[0] + rng.range(0.08, 0.2);
            if k > 2 {
                centres[2] = centres[1] - rng.range(0.05, 0.15);
            }
        }
        centres.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let hwhm: Vec<f64> = (0..k).map(|_| rng.range(0.03, 0.12)).collect();
        let heights: Vec<f64> = (0..k).map(|_| rng.range(5.0, 50.0)).collect();
        let (b_true, slope_true) = (rng.range(0.0, 10.0), rng.range(-5.0, 5.0));
        let hmax = heights.iter().cloned().fold(0.0f64, f64::max);
        let mut y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let mut v = b_true + slope_true * xi;
                for j in 0..k {
                    let z = (xi - centres[j]) / hwhm[j];
                    let g = (-std::f64::consts::LN_2 * z * z).exp();
                    let l = 1.0 / (1.0 + z * z);
                    v += heights[j]
                        * match family {
                            "gaussian" => g,
                            "lorentzian" => l,
                            _ => 0.4 * l + 0.6 * g,
                        };
                }
                v
            })
            .collect();
        if noise > 0.0 {
            for v in y.iter_mut() {
                let n = rng.normal();
                *v += noise * hmax * n;
            }
        }
        let (expr, params) = xps_expr(k, family);
        let model = compile(&expr, &["x".to_string()], Some(&params)).unwrap();
        // Estimator ignores theta0 for XPS forms (no offsets); use zeros.
        let p0 = vec![0.0; params.len()];
        let (cand, ms) = est_med(&model, &p0, &x, &y);
        match cand {
            None => println!(
                "SYNTH\t{trial}\t{family}\t{k}\t{noise}\t{}\tNONE\t{ms:.4}",
                overlap as u8
            ),
            Some(theta) => {
                let smse = mse(&params, &theta, family, k, &x, &y);
                let (mut cs, mut hs) = centres_hwhms(&params, &theta, k);
                let mut paired: Vec<(f64, f64)> = cs.drain(..).zip(hs.drain(..)).collect();
                paired.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let cerr = paired
                    .iter()
                    .zip(&centres)
                    .map(|((c, _), t)| (c - t).abs())
                    .fold(0.0f64, f64::max);
                let werr = paired
                    .iter()
                    .zip(&hwhm)
                    .map(|((_, h), t)| (h.ln() - t.ln()).abs())
                    .fold(0.0f64, f64::max);
                println!(
                    "SYNTH\t{trial}\t{family}\t{k}\t{noise}\t{}\t{cerr:.6}\t{werr:.6}\t{smse:.6e}\t{ms:.4}",
                    overlap as u8
                );
            }
        }
    }
}

fn main() {
    println!(
        "# xpsseedbench (structinit feature in this build: {})",
        cfg!(feature = "structinit")
    );
    let path = tsv_path();
    eprintln!("# xpsseedbench tsv={}", path.display());
    let text = std::fs::read_to_string(&path).unwrap();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert!(f.len() >= 9, "bad TSV line: {}", f[0]);
        let (pid, family, k) = (f[0], f[1], f[2].parse::<usize>().unwrap());
        let params: Vec<String> = f[4].split(',').map(|s| s.to_string()).collect();
        let starts = [
            ("estimate", parse_csv(f[5])),
            ("perturbed", parse_csv(f[6])),
        ];
        let x = parse_csv(f[7]);
        let y = parse_csv(f[8]);
        let model = compile(f[3], &["x".to_string()], Some(&params)).unwrap();
        for (sname, p0) in &starts {
            let p0mse = mse(&params, p0, family, k, &x, &y);
            let (cand, ms) = est_med(&model, p0, &x, &y);
            match cand {
                None => {
                    println!("RESULT\t{pid}\t{sname}\t{family}\t{k}\t{ms:.4}\tNONE\t{p0mse:.6e}")
                }
                Some(theta) => {
                    let smse = mse(&params, &theta, family, k, &x, &y);
                    let (cs, hs) = centres_hwhms(&params, &theta, k);
                    println!(
                        "RESULT\t{pid}\t{sname}\t{family}\t{k}\t{ms:.4}\t{smse:.6e}\t{p0mse:.6e}\t{}\t{}",
                        fmtv(&cs),
                        fmtv(&hs)
                    );
                }
            }
        }
    }
    synth_section();
    let _ = HashMap::<String, f64>::new();
}
