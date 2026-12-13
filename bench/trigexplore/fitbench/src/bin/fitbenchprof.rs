//! FitBenchmarking (Mantid LTC, 69 timed cases) profile + 2x-lever hunt.
//! See docs/plans/TRIG_APPROX_EXPLORATION.md Round 3 (gate) and Rounds 4-5
//! (confirmed levers: spectral starts, lin-init, square-normal, erfcx-fast).
//!
//! Model/data definitions copied from bench/suites/fitbenchmarking.py:
//! COMPONENTS expressions (LinearBackground, FlatBackground, Gaussian,
//! GausDecay, ExpDecayOsc, GausOsc, StretchExpMuon, BackToBackExponential
//! via expwerfc), UserFunction formulas, _split_args/_entries/_read_data
//! semantics, fit_ranges filtering, stable x-sort. Data:
//! data/external/fitbenchmarking/examples/benchmark_problems
//! (Neutron, Muon, simple_tests, Mantid_System_Test_Data) from the bundled
//! fixture bench/fixtures/fitbenchmarking.zip via
//! `uv run --no-sync python -m bench.prepare fitbenchmarking`, or
//! $FITBENCHPROF_DIR. Weights: config use_errors=false, so the error
//! column (if any) is ignored, exactly as build() does.
//!
//! Gate (bench/gate/workload.py _suite + bench/scoring.py): problems carry
//! ref_mode="best_found" and no ref_params/truth, so param_tol (1e-4 in
//! _suite) is vacuous here (workload.solved: truth None -> loss only) and
//! reference R is the best-found normalised loss. Two targets are printed:
//!   loose (workload _suite fallback): R = 0.8 * loss_at(given start)
//!     (ref_loss is None for this suite, `_suite` uses 0.8*L0),
//!     slack = 1e-8*max(|R|,1e-8), target = (R+slack)*denom, denom =
//!     max(mean(y^2),1e-12) (mean_square, bench/problem.py). In Rust
//!     mean-SSE units this is ~0.8 * loss(given start).
//!   tight (best_found, scoring.fill_reference): R = min normalised loss
//!     over {25 ms, 5 ms, long} fits in this bin, same slack formula.
//!     gate = loss <= target AND finite params (status printed separately;
//!     gate/quality.solved additionally requires converged|stalled, and
//!     workload.solved only excludes failure -- both readings visible from
//!     status + gate flags).
//!
//! Protocol: every problem x {given start} at 25 ms and 5 ms,
//! FITBENCHPROF_REPS reps (default 3), median wall (record = median-wall
//! rep), plus one FITBENCHPROF_LONG_MS (default 500) diagnostic rep used
//! for R_best/oracle/classification (500 ms = 20x25 quality deadline).
//! Classification @25 ms: comfortable = tight gate; crawl-deadline =
//! deadline@25 but tight@long; severe-crawl = deadline@long too;
//! wrong-basin = finished (converged/stalled) at long but not tight
//! (deadline@25 variant labelled). Worst 5 (tight-fails@25 desc, loose-
//! fails@25 desc, wall@25 desc) get levers at 25 ms,
//! FITBENCHPROF_LEVER_REPS reps (default 5):
//!   (a) lininit: FitOptions.linear_init (feature lininit).
//!   (b) erfcx-fast: build feature only (this bin does not switch it at
//!       runtime). The BackToBackExponential subset section prints its
//!       walls every run; compare the same bin built with/without
//!       --features erfcxfast for the BtB speedup (the one expwerfc user
//!       class; external A/B, run both builds).
//!   (c) spectral: ESPRIT copied from src/spectral.rs into this bin
//!       (driver spectral_init needs feature spectral-init, not in the
//!       mandated build), window widened to angular [0.05,120] and grid
//!       tolerance widened (Muon data file spacings are rounded), for
//!       models with *_Frequency params (ExpDecayOsc/GausOsc); raw-y and
//!       demeaned-y variants, angular est -> Frequency = w/(2*pi),
//!       sorted ascending onto the Frequency slots in order. Estimator
//!       time charged into the variant wall. Also A/B'd on _Frequency
//!       problems outside the worst-5.
//!   (d) sqnorm: note only (feature square-normal, not in mandated
//!       build): applies iff the LmFactor Jacobian is square (Full:
//!       m==p; Separable: m==#nonlin). Printed per problem.
//!   (e) start diagnostics: oracle = best-found params (long/profile
//!       argmin; no truth exists for this suite), oracle_x0.1 =
//!       componentwise x0.1 (0 -> 0.1). Separates bad starts from
//!       basin/conditioning structure.
//! No randomness anywhere (lin-init probes / ESPRIT are deterministic).
//!
//! Run:
//!   cargo run --release --offline --features "lininit erfcxfast" \
//!     --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin fitbenchprof
//! Cross-build erfcx-fast A/B on the BtB subset:
//!   cargo run --release --offline --features "lininit" \
//!     --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin fitbenchprof
//! Env: FITBENCHPROF_REPS, FITBENCHPROF_LEVER_REPS, FITBENCHPROF_LONG_MS,
//!      FITBENCHPROF_LONG_REPS, FITBENCHPROF_ONLY=name1,name2 (substring
//!      filter on name/set), FITBENCHPROF_DIR=<benchmark_problems root>,
//!      FITBENCHPROF_SKIP_LEVERS=1.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

const SETS: &[&str] = &["Neutron", "Muon", "simple_tests", "Mantid_System_Test_Data"];

// ------------------------------------------------------------ text helpers
// fitbenchmarking.py _entries/_unquote/_split_args, mirrored.

fn entries(text: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for line in text.split('\n') {
        if line.contains('=') && !line.trim_start().starts_with('#') {
            if let Some((k, v)) = line.split_once('=') {
                out.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
    }
    out
}

fn unquote(v: &str) -> String {
    let b = v.as_bytes();
    if b.len() >= 2 && (b[0] == b'\'' || b[0] == b'"') && b[b.len() - 1] == b[0] {
        let inner = &v[1..v.len() - 1];
        let mut s = String::with_capacity(inner.len());
        let mut chs = inner.chars().peekable();
        while let Some(c) = chs.next() {
            if c == '\\' {
                match chs.peek() {
                    Some(&n) if n == '\'' || n == '"' || n == '\\' => {
                        s.push(chs.next().unwrap());
                    }
                    _ => s.push(c),
                }
            } else {
                s.push(c);
            }
        }
        s
    } else {
        v.to_string()
    }
}

fn split_args(comp: &str) -> Vec<(String, String)> {
    let mut parts: Vec<String> = Vec::new();
    let mut depth: i32 = 0;
    let mut cur = String::new();
    for ch in comp.chars() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(ch);
    }
    parts.push(cur);
    let mut out = Vec::new();
    for p in &parts {
        if !p.trim().is_empty() {
            if let Some((k, v)) = p.split_once('=') {
                out.push((k.trim().to_string(), v.trim().to_string()));
            }
        }
    }
    out
}

/// Rename whole identifiers in a UserFunction formula: A1 -> f0_A1 etc.
fn rename_formula(formula: &str, map: &HashMap<String, String>) -> String {
    let mut out = String::with_capacity(formula.len());
    let mut chars = formula.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_alphabetic() || c == '_' {
            let mut id = String::new();
            id.push(c);
            while let Some(&n) = chars.peek() {
                if n.is_ascii_alphanumeric() || n == '_' {
                    id.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            match map.get(&id) {
                Some(r) => out.push_str(r),
                None => out.push_str(&id),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn scan_num(s: &[u8], mut i: usize) -> Option<(f64, usize)> {
    let start = i;
    if i < s.len() && (s[i] == b'-' || s[i] == b'+') {
        i += 1;
    }
    let mut digits = 0usize;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < s.len() && s[i] == b'.' {
        i += 1;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
        let mut j = i + 1;
        if j < s.len() && (s[j] == b'-' || s[j] == b'+') {
            j += 1;
        }
        let mut ed = 0usize;
        while j < s.len() && s[j].is_ascii_digit() {
            j += 1;
            ed += 1;
        }
        if ed > 0 {
            i = j;
        }
    }
    std::str::from_utf8(&s[start..i])
        .ok()
        .and_then(|t| t.parse::<f64>().ok())
        .map(|v| (v, i))
}

/// First two numbers inside the [...] after 'x' in a fit_ranges value
/// like {'x': [lo, hi]} (ast.literal_eval in Python).
fn parse_fit_range(v: &str) -> Option<(f64, f64)> {
    let xi = v.find('x')?;
    let lb = v[xi..].find('[')? + xi;
    let b = v[lb..].as_bytes();
    let (lo, n1) = scan_num(b, 1)?;
    let mut j = n1;
    while j < b.len() && (b[j] == b' ' || b[j] == b',') {
        j += 1;
    }
    let (hi, _) = scan_num(b, j)?;
    Some((lo, hi))
}

// ------------------------------------------------- component expressions
// fitbenchmarking.py COMPONENTS, verbatim formulas (pow via **).

fn comp_params(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "LinearBackground" => &["A0", "A1"],
        "FlatBackground" => &["A0"],
        "Gaussian" => &["Height", "PeakCentre", "Sigma"],
        "GausDecay" => &["A", "Sigma"],
        "ExpDecayOsc" => &["A", "Lambda", "Frequency", "Phi"],
        "GausOsc" => &["A", "Sigma", "Frequency", "Phi"],
        "StretchExpMuon" => &["A", "Lambda", "Beta"],
        "BackToBackExponential" => &["I", "A", "B", "X0", "S"],
        _ => return None,
    })
}

fn comp_expr(name: &str, p: &dyn Fn(&str) -> String) -> String {
    match name {
        "LinearBackground" => format!("{} + {}*x", p("A0"), p("A1")),
        "FlatBackground" => p("A0"),
        "Gaussian" => format!(
            "{}*exp(-((x-{})**2)/(2*{}**2))",
            p("Height"),
            p("PeakCentre"),
            p("Sigma")
        ),
        "GausDecay" => format!("{}*exp(-(({}*x)**2))", p("A"), p("Sigma")),
        "ExpDecayOsc" => format!(
            "{}*exp(-{}*x)*cos(2*pi*{}*x+{})",
            p("A"),
            p("Lambda"),
            p("Frequency"),
            p("Phi")
        ),
        "GausOsc" => format!(
            "{}*exp(-(({}*x)**2)/2)*cos(2*pi*{}*x+{})",
            p("A"),
            p("Sigma"),
            p("Frequency"),
            p("Phi")
        ),
        "StretchExpMuon" => {
            format!("{}*exp(-(({}*x)**{}))", p("A"), p("Lambda"), p("Beta"))
        }
        "BackToBackExponential" => {
            // _btb: u = x-X0; I*A*B/(2*(A+B)) * (expwerfc(A/2*(A*S^2+2u),
            // (A*S^2+u)/(sqrt(2)*S)) + expwerfc(B/2*(B*S^2-2u),
            // (B*S^2-u)/(sqrt(2)*S)))
            let (a, b, s, x0) = (p("A"), p("B"), p("S"), p("X0"));
            format!(
                "{i}*{a}*{b}/(2*({a}+{b}))*(expwerfc({a}/2*({a}*{s}**2+2*(x-{x0})),({a}*{s}**2+(x-{x0}))/(sqrt(2)*{s}))+expwerfc({b}/2*({b}*{s}**2-2*(x-{x0})),({b}*{s}**2-(x-{x0}))/(sqrt(2)*{s})))",
                i = p("I")
            )
        }
        _ => unreachable!("comp_expr({name})"),
    }
}

/// parse_function: returns (expr, param names, start, component names).
fn parse_function(func: &str) -> Result<(String, Vec<String>, Vec<f64>, Vec<String>), String> {
    let mut expr = String::from("0");
    let mut params: Vec<String> = Vec::new();
    let mut start: Vec<f64> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    for (i, comp) in func.split(';').filter(|c| !c.trim().is_empty()).enumerate() {
        let args = split_args(comp);
        let get = |k: &str| args.iter().rev().find(|(a, _)| a == k).map(|(_, v)| v.clone());
        let name = get("name").ok_or_else(|| "no name=".to_string())?;
        if args.iter().any(|(k, _)| k == "ties" || k == "constraints") {
            return Err("ties/constraints".to_string());
        }
        let prefix = format!("f{i}_");
        let p = |n: &str| format!("{prefix}{n}");
        let e: String;
        if name == "UserFunction" {
            let formula = get("Formula").ok_or_else(|| "UserFunction without Formula".to_string())?;
            let formula = formula.replace('^', "**");
            let mut map: HashMap<String, String> = HashMap::new();
            for (k, v) in &args {
                if k != "name" && k != "Formula" {
                    let fv: f64 = v
                        .parse()
                        .map_err(|_| format!("bad UserFunction value {k}={v}"))?;
                    map.insert(k.clone(), p(k));
                    params.push(p(k));
                    start.push(fv);
                }
            }
            e = rename_formula(&formula, &map);
        } else if let Some(pnames) = comp_params(&name) {
            let mut given: HashMap<String, f64> = HashMap::new();
            for (k, v) in &args {
                if k != "name" {
                    given.insert(
                        k.clone(),
                        v.parse()
                            .map_err(|_| format!("bad value {name} {k}={v}"))?,
                    );
                }
            }
            let extra: Vec<&String> = given.keys().filter(|k| !pnames.contains(&k.as_str())).collect();
            if !extra.is_empty() {
                return Err(format!("{name} attributes {extra:?}"));
            }
            for pn in pnames {
                params.push(p(pn));
                start.push(given.get(*pn).copied().unwrap_or(0.0));
            }
            e = comp_expr(&name, &p);
        } else {
            return Err(format!("function {name}"));
        }
        if expr == "0" && names.is_empty() {
            expr = e;
        } else {
            expr = format!("{expr} + {e}");
        }
        names.push(name);
    }
    Ok((expr, params, start, names))
}

/// _read_data: numeric rows only; a[:,0], a[:,1], a[:,2] if present.
fn read_data(path: &Path) -> Result<(Vec<f64>, Vec<f64>), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut x = Vec::new();
    let mut y = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let toks: Vec<&str> = s.split_whitespace().collect();
        let mut vals: Vec<f64> = Vec::with_capacity(toks.len());
        let mut ok = true;
        for t in &toks {
            match t.parse::<f64>() {
                Ok(v) => vals.push(v),
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && vals.len() >= 2 {
            x.push(vals[0]);
            y.push(vals[1]);
        }
    }
    if x.is_empty() {
        return Err(format!("no numeric rows in {}", path.display()));
    }
    Ok((x, y))
}

// ----------------------------------------------------------------- problem

struct Prob {
    name: String,
    set: String,
    file: String,
    comps: Vec<String>,
    tag: String, // sorted-unique components joined '+', as build() tags
    expr: String,
    params: Vec<String>,
    start: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    model: Model,
    lin: Vec<usize>,
    nonlin: Vec<usize>,
    m: usize,
    p: usize,
    denom: f64,
    loss0: f64, // Rust mean-SSE loss at given start
    loose_target: f64,
    tight_target: f64, // filled after long run
    best_loss: f64,    // min Rust loss over profile+long reps
    best_params: Vec<f64>,
}

fn route(p: &Prob) -> &'static str {
    if p.lin.is_empty() {
        "Full"
    } else if p.nonlin.is_empty() {
        "Linear"
    } else {
        "Separable"
    }
}

fn sqnorm_applies(p: &Prob) -> bool {
    match route(p) {
        "Full" => p.m == p.p,
        "Separable" => p.m == p.nonlin.len(),
        _ => false,
    }
}

fn is_btb(p: &Prob) -> bool {
    p.comps.iter().any(|c| c == "BackToBackExponential")
}

fn parse_problem(path: &Path, set_name: &str) -> Result<Prob, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let ent = entries(&text);
    let software = unquote(ent.get("software").map(|s| s.as_str()).unwrap_or(""));
    if !software.to_lowercase().contains("mantid") {
        return Err(format!("software {}", ent.get("software").cloned().unwrap_or_default()));
    }
    if ent.contains_key("n_fits")
        || ent.get("input_file").map(|s| s.starts_with('[')).unwrap_or(false)
    {
        return Err("multi-fit".to_string());
    }
    let func = unquote(ent.get("function").ok_or("no function=")?);
    let (expr, params, start, comps) = parse_function(&func)?;
    let input_file = unquote(ent.get("input_file").ok_or("no input_file=")?);
    let data_path = path
        .parent()
        .ok_or("no parent dir")?
        .join("data_files")
        .join(&input_file);
    let (mut x, mut y) = read_data(&data_path)?;
    if let Some(fr) = ent.get("fit_ranges") {
        let (lo, hi) = parse_fit_range(fr).ok_or_else(|| format!("bad fit_ranges {fr:?}"))?;
        let keep: Vec<usize> = (0..x.len()).filter(|&i| x[i] >= lo && x[i] <= hi).collect();
        x = keep.iter().map(|&i| x[i]).collect();
        y = keep.iter().map(|&i| y[i]).collect();
    }
    // stable sort by x
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal));
    let x: Vec<f64> = idx.iter().map(|&i| x[i]).collect();
    let y: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
    let name = ent
        .get("name")
        .map(|v| unquote(v))
        .unwrap_or_else(|| {
            path.file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default()
        });
    // compile + bind (linear detection from the Rust compiler; Python's
    // numeric detect_linear(center=start) agrees on these families)
    let model = compile(&expr, &["x".to_string()], Some(&params))
        .map_err(|e| format!("compile({name}): {e}"))?;
    let (lin, nonlin, loss0) = {
        let mut prob = Problem::new(&model, vec![x.clone()], y.clone(), None)
            .map_err(|e| format!("bind({name}): {e}"))?;
        let mut buf = vec![0.0; prob.m];
        let sse = prob.residual(&start, &mut buf);
        (prob.lin.clone(), prob.nonlin.clone(), prob.loss(sse))
    };
    let m = y.len();
    let denom = (y.iter().map(|v| v * v).sum::<f64>() / m as f64).max(1e-12);
    let l0_norm = loss0 / denom;
    let reference = 0.8 * l0_norm; // _suite fallback (ref_loss None / best_found)
    let slack = 1e-8 * reference.abs().max(1e-8);
    let loose_target = (reference + slack) * denom;
    let mut uniq = comps.clone();
    uniq.sort();
    uniq.dedup();
    Ok(Prob {
        tag: uniq.join("+"),
        name,
        set: set_name.to_string(),
        file: path.to_string_lossy().into_owned(),
        comps,
        expr,
        params: params.clone(),
        p: params.len(),
        start,
        x,
        y,
        model,
        lin,
        nonlin,
        m,
        denom,
        loss0,
        loose_target,
        tight_target: f64::INFINITY,
        best_loss: f64::INFINITY,
        best_params: Vec::new(),
    })
}

fn collect_txt(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut ents: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    ents.sort();
    for p in ents {
        if p.is_dir() {
            collect_txt(&p, out);
        } else if p.extension().map(|e| e == "txt").unwrap_or(false) {
            out.push(p);
        }
    }
}

fn load_all(root: &Path, only: &[String]) -> (Vec<Prob>, Vec<String>) {
    let mut probs = Vec::new();
    let mut skipped = Vec::new();
    for set in SETS {
        let set_dir = root.join(set);
        if !set_dir.exists() {
            eprintln!("fitbenchprof: missing set dir {}", set_dir.display());
            continue;
        }
        let mut files = Vec::new();
        collect_txt(&set_dir, &mut files);
        files.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
        for f in files {
            if f.components().any(|c| c.as_os_str() == "data_files") {
                continue;
            }
            let head = std::fs::read_to_string(&f)
                .map(|t| t.chars().take(200).collect::<String>())
                .unwrap_or_default();
            if !head.contains("FitBenchmark Problem") {
                continue;
            }
            let rel_set = f
                .parent()
                .and_then(|par| par.strip_prefix(root).ok())
                .map(|r| r.to_string_lossy().into_owned())
                .unwrap_or_else(|| set.to_string());
            match parse_problem(&f, &rel_set) {
                Ok(p) => {
                    if !only.is_empty()
                        && !only
                            .iter()
                            .any(|o| p.name.contains(o.as_str()) || p.set.contains(o.as_str()))
                    {
                        continue;
                    }
                    probs.push(p);
                }
                Err(e) => skipped.push(format!(
                    "{}: {e}",
                    f.strip_prefix(root).unwrap_or(&f).display()
                )),
            }
        }
    }
    (probs, skipped)
}

// -------------------------------------------------------------- fit timing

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

#[derive(Clone)]
struct Rec {
    wall: f64,
    status: String,
    steps: usize,
    nfev: usize,
    loss: f64,
    params: Vec<f64>,
    gate_loose: bool,
    gate_tight: bool,
}

fn gates(p: &Prob, r: &FitResult) -> (bool, bool) {
    let fin = r.params.iter().all(|v| v.is_finite()) && r.loss.is_finite();
    (
        fin && r.loss <= p.loose_target,
        fin && r.loss <= p.tight_target,
    )
}

fn opts_for(budget_ms: f64, linear_init: bool) -> FitOptions {
    #[cfg(feature = "lininit")]
    {
        FitOptions { budget_ms, linear_init, ..Default::default() }
    }
    #[cfg(not(feature = "lininit"))]
    {
        let _ = linear_init;
        FitOptions { budget_ms, ..Default::default() }
    }
}

fn run_med(p: &Prob, p0: &[f64], budget_ms: f64, reps: usize, linear_init: bool, extra_ms: f64) -> Rec {
    let opts = opts_for(budget_ms, linear_init);
    let mut timed: Vec<(f64, FitResult)> = Vec::with_capacity(reps);
    for _ in 0..reps {
        let data = Data {
            x: vec![p.x.clone()],
            y: p.y.clone(),
            w: None,
            p0: Some(p0.to_vec()),
        };
        let t0 = Instant::now();
        match p.model.fit(data, &opts) {
            Ok(r) => timed.push((t0.elapsed().as_secs_f64() * 1e3, r)),
            Err(e) => {
                return Rec {
                    wall: t0.elapsed().as_secs_f64() * 1e3 + extra_ms,
                    status: format!("error:{e}"),
                    steps: 0,
                    nfev: 0,
                    loss: f64::INFINITY,
                    params: p0.to_vec(),
                    gate_loose: false,
                    gate_tight: false,
                };
            }
        }
    }
    timed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let (_w, r) = &timed[timed.len() / 2];
    let (gl, gt) = gates(p, r);
    Rec {
        wall: median(&timed.iter().map(|t| t.t0_wall()).collect::<Vec<_>>()) + extra_ms,
        status: r.status.to_string(),
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        params: r.params.clone(),
        gate_loose: gl,
        gate_tight: gt,
    }
}

// tiny adapter so run_med reads clearly (timed stores wall in .0)
trait T0Wall {
    fn t0_wall(&self) -> f64;
}
impl T0Wall for (f64, FitResult) {
    fn t0_wall(&self) -> f64 {
        self.0
    }
}

fn same_trajectory(a: &Rec, b: &Rec) -> bool {
    a.steps == b.steps && a.nfev == b.nfev && a.params == b.params && a.status == b.status
}

fn fmt_rec(p: &Prob, r: &Rec) -> String {
    format!(
        "wall {:8.3}ms {:<10} steps {:>5} nfev {:>6} loss {:12.5e} loss/L0 {:>10.3e} loss/Rbest {:>10.3e} gateL {} gateT {}",
        r.wall,
        r.status,
        r.steps,
        r.nfev,
        r.loss,
        if p.loss0 > 0.0 { r.loss / p.loss0 } else { f64::NAN },
        if p.best_loss.is_finite() && p.best_loss > 0.0 {
            r.loss / p.best_loss
        } else {
            f64::NAN
        },
        if r.gate_loose { "Y" } else { "N" },
        if r.gate_tight { "Y" } else { "N" },
    )
}

fn classify(r25: &Rec, rlong: &Rec) -> &'static str {
    if r25.gate_tight {
        "comfortable"
    } else if rlong.gate_tight {
        if r25.status == "deadline" {
            "crawl-deadline"
        } else {
            "crawl-slow"
        }
    } else if rlong.status == "deadline" {
        "severe-crawl"
    } else if r25.status == "deadline" {
        "wrong-basin (deadline@25)"
    } else {
        "wrong-basin"
    }
}

// ------------------------------------------------- spectral (copied/adapted)
// ESPRIT core copied from src/spectral.rs (solve_ls, uniform_step, fill);
// tolerance + plausibility window widened for rounded real grids and
// high angular frequencies (Muon F up to ~5 cyc/unit -> w ~ 31).

fn solve_ls(a: &DMatrix<f64>, b: &[f64]) -> Vec<f64> {
    let n = a.ncols();
    let svd = a.clone().svd(true, true);
    let smax = svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
    let bv = DVector::from_vec(b.to_vec());
    match svd.solve(&bv, smax * 1e-13) {
        Ok(x) => x.iter().copied().collect(),
        Err(_) => vec![0.0; n],
    }
}

fn uniform_step_wide(x: &[f64], y: &[f64], k: usize) -> Option<f64> {
    if k == 0 || x.len() != y.len() || x.len() < 2 {
        return None;
    }
    if !x.iter().chain(y).all(|v| v.is_finite()) {
        return None;
    }
    let h = x[1] - x[0];
    if h <= 0.0 {
        return None;
    }
    for w in x.windows(2) {
        let d = w[1] - w[0];
        // Real data files round x to ~1e-6: allow 0.5% spacing jitter
        // (src tolerance is 1e-9 relative; this is a bin diagnostic).
        let tol = 5e-3 * h + 1e-9 * (1.0 + w[0].abs() + w[1].abs());
        if d <= 0.0 || (d - h).abs() > tol {
            return None;
        }
    }
    Some(h)
}

fn fill_grid_wide(have: &[f64], k: usize) -> Vec<f64> {
    let mut out = have.to_vec();
    let cand: Vec<f64> = (0..40).map(|i| 0.05 + (120.0 - 0.05) * i as f64 / 39.0).collect();
    while out.len() < k {
        let mut best_c = cand[0];
        let mut best_d = f64::NEG_INFINITY;
        for &cv in &cand {
            let d = out.iter().map(|&r| (cv - r).abs()).fold(f64::INFINITY, f64::min);
            if d > best_d {
                best_d = d;
                best_c = cv;
            }
        }
        out.push(best_c);
    }
    out
}

/// ESPRIT angular frequencies with plausibility window [0.05, 120].
fn esprit_wide(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let h = uniform_step_wide(x, y, k)?;
    let m = y.len();
    let ord = 2 * k;
    if m < ord + 2 {
        return None;
    }
    let l = m / 2;
    let cols = m - l + 1;
    if l <= ord || cols <= ord {
        return None;
    }
    let mut hank = DMatrix::<f64>::zeros(l, cols);
    for i in 0..l {
        for j in 0..cols {
            hank[(i, j)] = y[i + j];
        }
    }
    let svd = hank.svd(true, false);
    let u = svd.u.as_ref()?;
    let uk: DMatrix<f64> = u.view((0, 0), (l, ord)).clone_owned();
    let u1: DMatrix<f64> = uk.view((0, 0), (l - 1, ord)).clone_owned();
    let u2: DMatrix<f64> = uk.view((1, 0), (l - 1, ord)).clone_owned();
    let mut phi = DMatrix::<f64>::zeros(ord, ord);
    for j in 0..ord {
        let col: Vec<f64> = u2.column(j).iter().copied().collect();
        let sol = solve_ls(&u1, &col);
        for i in 0..ord {
            phi[(i, j)] = sol[i];
        }
    }
    let eig = phi.complex_eigenvalues();
    let mut freqs: Vec<f64> = Vec::new();
    let mut valid = 0usize;
    for i in 0..ord {
        let z = eig[i];
        let ang = z.im.atan2(z.re);
        let f = ang / h;
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && (0.05..120.0).contains(&f) {
            freqs.push(f);
            if (z.norm() - 1.0).abs() < 0.1 {
                valid += 1;
            }
        }
    }
    if 2 * valid <= k {
        return None;
    }
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if freqs.len() > k {
        freqs.truncate(k);
    }
    let mut freqs = fill_grid_wide(&freqs, k);
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(freqs)
}

/// Spectral p0 variants for models with *_Frequency params.
/// Returns (label, p0); empty = not applicable / estimator None.
fn spectral_variants(p: &Prob, start: &[f64]) -> Vec<(String, Vec<f64>)> {
    let idx: Vec<usize> = p
        .params
        .iter()
        .enumerate()
        .filter(|(_, n)| n.ends_with("_Frequency"))
        .map(|(i, _)| i)
        .collect();
    if idx.is_empty() {
        return Vec::new();
    }
    let k = idx.len();
    let mut out = Vec::new();
    let demeaned: Vec<f64> = {
        let mu = p.y.iter().sum::<f64>() / p.y.len() as f64;
        p.y.iter().map(|v| v - mu).collect()
    };
    for (label, yy) in [("spec-esprit-raw", &p.y), ("spec-esprit-demean", &demeaned)] {
        if let Some(ws) = esprit_wide(&p.x, yy, k) {
            let mut q = start.to_vec();
            for (&i, &w) in idx.iter().zip(ws.iter()) {
                q[i] = w / (2.0 * std::f64::consts::PI);
            }
            out.push((format!("{label} w={ws:?} F={:?}", ws.iter().map(|w| w / (2.0 * std::f64::consts::PI)).collect::<Vec<_>>()), q));
        }
    }
    out
}

fn timed_spectral(p: &Prob, start: &[f64]) -> (Vec<(String, Vec<f64>)>, f64) {
    let t0 = Instant::now();
    let v = spectral_variants(p, start);
    let e1 = t0.elapsed().as_secs_f64() * 1e3;
    let ms = if e1 < 1.0 && !v.is_empty() {
        let t1 = Instant::now();
        let mut last = v.len();
        for _ in 0..20 {
            last = spectral_variants(p, start).len();
        }
        std::hint::black_box(last);
        t1.elapsed().as_secs_f64() * 1e3 / 20.0
    } else {
        e1
    };
    let per = ms / (v.len().max(1) as f64);
    (v, per)
}

fn spectral_applies(p: &Prob) -> bool {
    p.params.iter().any(|n| n.ends_with("_Frequency"))
}

fn rescue(base: &Rec, r: &Rec) -> &'static str {
    if !base.gate_tight && r.gate_tight {
        " RESCUE-tight"
    } else if !base.gate_loose && r.gate_loose && base.gate_tight == r.gate_tight {
        " RESCUE-loose-only"
    } else if base.gate_tight && !r.gate_tight {
        " LOSES-tight"
    } else {
        ""
    }
}

// -------------------------------------------------------------------- main

struct ProfRec {
    idx: usize,
    r25: Rec,
    r5: Rec,
    rlong: Rec,
    class: &'static str,
}

fn find_root() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(d) = std::env::var("FITBENCHPROF_DIR") {
        cands.push(PathBuf::from(d));
    }
    cands.push(PathBuf::from("data/external/fitbenchmarking/examples/benchmark_problems"));
    cands.into_iter().find(|d| d.join("Neutron").exists())
}

fn main() {
    let reps: usize = std::env::var("FITBENCHPROF_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let lever_reps: usize = std::env::var("FITBENCHPROF_LEVER_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let long_ms: f64 = std::env::var("FITBENCHPROF_LONG_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(500.0);
    let long_reps: usize = std::env::var("FITBENCHPROF_LONG_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let only: Vec<String> = std::env::var("FITBENCHPROF_ONLY")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let skip_levers = std::env::var_os("FITBENCHPROF_SKIP_LEVERS").is_some();

    let mode_lin = cfg!(feature = "lininit");
    let mode_erfcx = cfg!(feature = "erfcxfast");
    let mode_sq = cfg!(feature = "sqnorm");
    println!("== fitbenchprof: FitBenchmarking Mantid profile (69 timed LTC cases) ==");
    println!(
        "build: lininit={mode_lin} erfcxfast={mode_erfcx} sqnorm={mode_sq} (spectral estimator copied into bin; driver spectral_init unused)"
    );
    println!("reps={reps} (profile), lever_reps={lever_reps}, long_diag={long_ms}ms x{long_reps}");
    println!("gateL = workload _suite loose target (0.8*L0); gateT = best_found tight target (R+slack)*denom. No truth -> param_tol vacuous.");

    let Some(root) = find_root() else {
        eprintln!(
            "fitbenchprof: BLOCKER: FitBenchmarking data not found. Restore with:\n\
             \x20 uv run --no-sync python -m bench.prepare fitbenchmarking\n\
             (unpacks bench/fixtures/fitbenchmarking.zip), or set \
             FITBENCHPROF_DIR=<.../benchmark_problems>."
        );
        std::process::exit(2);
    };
    let (mut probs, skipped) = load_all(&root, &only);
    println!("data root: {} ({} problems loaded, {} skipped)", root.display(), probs.len(), skipped.len());
    for s in &skipped {
        println!("  skipped: {s}");
    }
    if probs.is_empty() {
        println!("no problems matched FITBENCHPROF_ONLY filter");
        return;
    }

    // Warmup: one untimed fit per distinct expression.
    {
        let mut seen: HashMap<String, ()> = HashMap::new();
        for p in &probs {
            if seen.insert(p.expr.clone(), ()).is_some() {
                let _ = run_med(p, &p.start.clone(), 25.0, 1, false, 0.0);
            }
        }
    }

    // ---- profile table at 25 ms and 5 ms (+ long for R_best/class/oracle)
    println!("\n== PROFILE: gateL/gateT per record (status separate) ==");
    let mut prof: Vec<ProfRec> = Vec::new();
    for (idx, p) in probs.iter_mut().enumerate() {
        let r25 = run_med(p, &p.start.clone(), 25.0, reps, false, 0.0);
        let r5 = run_med(p, &p.start.clone(), 5.0, reps, false, 0.0);
        let rlong = run_med(p, &p.start.clone(), long_ms, long_reps, false, 0.0);
        // best-found reference (Rust units), then tight target + retro gates
        let mut best = f64::INFINITY;
        let mut best_params = p.start.clone();
        for r in [&r25, &r5, &rlong] {
            if r.loss.is_finite() && r.loss < best {
                best = r.loss;
                best_params = r.params.clone();
            }
        }
        if best.is_finite() {
            p.best_loss = best;
            p.best_params = best_params;
        }
        let r_norm = if p.denom > 0.0 { p.best_loss / p.denom } else { f64::INFINITY };
        let slack = 1e-8 * r_norm.abs().max(1e-8);
        p.tight_target = (r_norm + slack) * p.denom;
        let fix = |p: &Prob, r: &mut Rec| {
            let fin = r.params.iter().all(|v| v.is_finite()) && r.loss.is_finite();
            r.gate_loose = fin && r.loss <= p.loose_target;
            r.gate_tight = fin && r.loss <= p.tight_target;
        };
        let (mut r25, mut r5, mut rlong) = (r25, r5, rlong);
        fix(p, &mut r25);
        fix(p, &mut r5);
        fix(p, &mut rlong);
        let class = classify(&r25, &rlong);
        println!(
            "-- [{}] {} [{}] comps={} m={} p={} route={} lin={:?} nonlin={:?} denom={:.6e} L0={:.6e} looseT={:.6e} tightT={:.6e} Rbest={:.6e} sqnorm_square={}",
            idx + 1,
            p.set,
            p.name,
            p.tag,
            p.m,
            p.p,
            route(p),
            p.lin,
            p.nonlin,
            p.denom,
            p.loss0,
            p.loose_target,
            p.tight_target,
            p.best_loss,
            sqnorm_applies(p),
        );
        println!("   given 25ms: {}", fmt_rec(p, &r25));
        println!("   given  5ms: {}", fmt_rec(p, &r5));
        println!("   given {long_ms:.0}ms(long): {}", fmt_rec(p, &rlong));
        println!("   class: {class} | expr: {}", p.expr);
        prof.push(ProfRec { idx, r25, r5, rlong, class });
    }

    let n = prof.len();
    let gl25 = prof.iter().filter(|r| r.r25.gate_loose).count();
    let gt25 = prof.iter().filter(|r| r.r25.gate_tight).count();
    let gl5 = prof.iter().filter(|r| r.r5.gate_loose).count();
    let gt5 = prof.iter().filter(|r| r.r5.gate_tight).count();
    println!(
        "\nSUMMARY profile: gateL@25 {gl25}/{n} gateT@25 {gt25}/{n} gateL@5 {gl5}/{n} gateT@5 {gt5}/{n} deadline@25 {} deadline@5 {}",
        prof.iter().filter(|r| r.r25.status == "deadline").count(),
        prof.iter().filter(|r| r.r5.status == "deadline").count(),
    );
    // per-tag summary
    {
        let mut tags: Vec<String> = probs.iter().map(|p| p.tag.clone()).collect();
        tags.sort();
        tags.dedup();
        for t in &tags {
            let sel: Vec<&ProfRec> = prof.iter().filter(|r| probs[r.idx].tag == *t).collect();
            println!(
                "  tag {:<55} n={:<3} gateT@25 {}/{} gateL@25 {}/{} medwall25 {:.3}ms deadline@25 {}",
                t,
                sel.len(),
                sel.iter().filter(|r| r.r25.gate_tight).count(),
                sel.len(),
                sel.iter().filter(|r| r.r25.gate_loose).count(),
                sel.len(),
                median(&sel.iter().map(|r| r.r25.wall).collect::<Vec<_>>()),
                sel.iter().filter(|r| r.r25.status == "deadline").count(),
            );
        }
    }
    // classification counts
    for c in ["comfortable", "crawl-deadline", "crawl-slow", "severe-crawl", "wrong-basin (deadline@25)", "wrong-basin"] {
        let k = prof.iter().filter(|r| r.class == c).count();
        if k > 0 {
            println!("  class {c}: {k}");
            for r in prof.iter().filter(|r| r.class == c) {
                let p = &probs[r.idx];
                println!(
                    "    [{}] {} ({}) wall25 {:.3}ms steps25 {} loss/L0 {:.3e} loss/Rbest {:.3e} status25={} long_status={} long_loss/Rbest {:.3e}",
                    r.idx + 1,
                    p.name,
                    p.tag,
                    r.r25.wall,
                    r.r25.steps,
                    if p.loss0 > 0.0 { r.r25.loss / p.loss0 } else { f64::NAN },
                    if p.best_loss > 0.0 { r.r25.loss / p.best_loss } else { f64::NAN },
                    r.r25.status,
                    r.rlong.status,
                    if p.best_loss > 0.0 { r.rlong.loss / p.best_loss } else { f64::NAN },
                );
            }
        }
    }

    // rankings by wall and by steps (@25 ms)
    let mut by_wall: Vec<usize> = (0..n).collect();
    by_wall.sort_by(|&a, &b| prof[b].r25.wall.partial_cmp(&prof[a].r25.wall).unwrap_or(std::cmp::Ordering::Equal));
    println!("\n== RANKING by wall@25 desc (top 15) ==");
    for &i in by_wall.iter().take(15) {
        let r = &prof[i];
        let p = &probs[r.idx];
        println!(
            "  wall {:9.3}ms steps {:>5} {:<10} gateT {} [{}] {} ({}) m={} p={}",
            r.r25.wall,
            r.r25.steps,
            r.r25.status,
            if r.r25.gate_tight { "Y" } else { "N" },
            r.class,
            p.name,
            p.tag,
            p.m,
            p.p
        );
    }
    let mut by_steps: Vec<usize> = (0..n).collect();
    by_steps.sort_by(|&a, &b| prof[b].r25.steps.cmp(&prof[a].r25.steps));
    println!("\n== RANKING by steps@25 desc (top 15) ==");
    for &i in by_steps.iter().take(15) {
        let r = &prof[i];
        let p = &probs[r.idx];
        println!(
            "  steps {:>6} wall {:9.3}ms {:<10} gateT {} [{}] {} ({}) loss/Rbest {:.3e}",
            r.r25.steps,
            r.r25.wall,
            r.r25.status,
            if r.r25.gate_tight { "Y" } else { "N" },
            r.class,
            p.name,
            p.tag,
            if p.best_loss > 0.0 { r.r25.loss / p.best_loss } else { f64::NAN },
        );
    }

    // ---- BackToBackExponential (expwerfc) subset: cross-build erfcx table
    {
        let btb: Vec<&ProfRec> = prof.iter().filter(|r| is_btb(&probs[r.idx])).collect();
        println!(
            "\n== BtB/expwerfc SUBSET ({} problems; this build erfcxfast={mode_erfcx}) ==",
            btb.len()
        );
        println!("   compare with the same bin built WITHOUT --features erfcxfast for the erfcx-fast BtB speedup (identical otherwise).");
        let mut walls = Vec::new();
        for r in &btb {
            let p = &probs[r.idx];
            walls.push(r.r25.wall);
            println!(
                "  wall25 {:8.3}ms wall5 {:8.3}ms steps25 {:>4} status {:<10} loss {:12.5e} gateT25 {} [{}] {} m={}",
                r.r25.wall,
                r.r5.wall,
                r.r25.steps,
                r.r25.status,
                r.r25.loss,
                if r.r25.gate_tight { "Y" } else { "N" },
                r.class,
                p.name,
                p.m
            );
        }
        if !walls.is_empty() {
            println!(
                "  BtB medwall25 {:.3}ms totalwall25 {:.3}ms (erfcxfast={mode_erfcx})",
                median(&walls),
                walls.iter().sum::<f64>()
            );
        }
    }

    if skip_levers {
        println!("\n(FITBENCHPROF_SKIP_LEVERS set: lever section skipped)");
        println!("\nDONE fitbenchprof");
        return;
    }

    // ---- worst-5 ranking and levers
    struct Rank {
        idx: usize,
        ft: usize,
        fl: usize,
        wall: f64,
        steps: usize,
    }
    let mut ranks: Vec<Rank> = Vec::new();
    for (idx, p) in probs.iter().enumerate() {
        let sel: Vec<&ProfRec> = prof.iter().filter(|r| r.idx == idx).collect();
        let _ = p;
        ranks.push(Rank {
            idx,
            ft: sel.iter().filter(|r| !r.r25.gate_tight).count(),
            fl: sel.iter().filter(|r| !r.r25.gate_loose).count(),
            wall: sel.iter().map(|r| r.r25.wall).sum(),
            steps: sel.iter().map(|r| r.r25.steps).sum(),
        });
    }
    ranks.sort_by(|a, b| {
        b.ft.cmp(&a.ft)
            .then(b.fl.cmp(&a.fl))
            .then(b.wall.partial_cmp(&a.wall).unwrap_or(std::cmp::Ordering::Equal))
            .then(b.steps.cmp(&a.steps))
    });
    println!("\n== RANKING worst (tight-fails@25 desc, loose-fails@25 desc, wall@25 desc) ==");
    for r in &ranks {
        let p = &probs[r.idx];
        println!(
            "  [{}] {:<45} ({}) tightfail={} loosefail={} wall25={:.3}ms steps25={}",
            r.idx + 1,
            p.name,
            p.tag,
            r.ft,
            r.fl,
            r.wall,
            r.steps
        );
    }
    let worst: Vec<usize> = ranks.iter().take(5).map(|r| r.idx).collect();

    println!("\n== LEVERS on worst 5 (25 ms; speedup vs lever-base at same start) ==");
    for &idx in &worst {
        let p = &probs[idx];
        let prec = prof.iter().find(|r| r.idx == idx).unwrap();
        println!(
            "-- [{}] {} [{}] comps={} m={} p={} route={} lin={:?} nonlin={:?} class={} sqnorm_square={} (square-normal {}: applies iff LmFactor Jacobian square)",
            idx + 1,
            p.set,
            p.name,
            p.tag,
            p.m,
            p.p,
            route(p),
            p.lin,
            p.nonlin,
            prec.class,
            sqnorm_applies(p),
            if sqnorm_applies(p) { "feature" } else { "feature (n/a: tall Jacobian)" },
        );
        println!("   expr={}", p.expr);
        println!("   given_start={:?}", p.start);
        println!("   best_found_params={:?} Rbest={:.6e} L0={:.6e}", p.best_params, p.best_loss, p.loss0);

        let base = run_med(p, &p.start.clone(), 25.0, lever_reps, false, 0.0);
        println!("   base     given: {}", fmt_rec(p, &base));

        // (a) lininit
        if mode_lin {
            let r = run_med(p, &p.start.clone(), 25.0, lever_reps, true, 0.0);
            println!(
                "   lininit  given: {} | speedup {:.2}x{}",
                fmt_rec(p, &r),
                base.wall / r.wall.max(1e-9),
                rescue(&base, &r),
            );
            println!(
                "   lininit identical-trajectory {} (steps+nfev+status+params equal: probe rejected / no-op receipt)",
                same_trajectory(&base, &r)
            );
        } else {
            println!("   lininit  n/a (build without --features lininit)");
        }

        // (b) erfcx-fast note
        if is_btb(p) {
            println!(
                "   erfcx    BtB/expwerfc: this build erfcxfast={mode_erfcx}; speedup = BtB wall ratio between +/- erfcxfast builds (see BtB subset section; synthetic precedent 5.4x identical steps)"
            );
        } else {
            println!("   erfcx    n/a (no expwerfc in this model)");
        }

        // (c) spectral
        if spectral_applies(p) {
            let (vars, spec_ms) = timed_spectral(p, &p.start.clone());
            if vars.is_empty() {
                println!("   spectral : estimator None (non-uniform grid / no credible roots)");
            }
            for (label, q) in vars {
                let mut r = run_med(p, &q, 25.0, lever_reps, false, 0.0);
                r.wall += spec_ms;
                fix_gates(p, &mut r);
                println!(
                    "   {label:<30} given: {} | speedup {:.2}x{} | spec_est {:.3}ms | p0={q:?}",
                    fmt_rec(p, &r),
                    base.wall / r.wall.max(1e-9),
                    rescue(&base, &r),
                    spec_ms,
                );
            }
        } else {
            println!("   spectral n/a (no *_Frequency params in this model)");
        }

        // (d) sqnorm note (already in header line; explicit)
        println!(
            "   sqnorm   square={} (Full m==p? {} ; Separable m==#nonlin? {})",
            sqnorm_applies(p),
            p.m == p.p,
            p.m == p.nonlin.len()
        );

        // (e) start diagnostics: oracle = best-found params
        let oracle = p.best_params.clone();
        let r_o = run_med(p, &oracle, 25.0, lever_reps, false, 0.0);
        println!("   oracle(best)     : {} | p0={oracle:?}", fmt_rec(p, &r_o));
        let x01: Vec<f64> = oracle.iter().map(|v| if *v != 0.0 { v * 0.1 } else { 0.1 }).collect();
        let r_x = run_med(p, &x01, 25.0, lever_reps, false, 0.0);
        println!("   oracle_x0.1      : {}", fmt_rec(p, &r_x));

        // long diagnostic (already measured in profile; reprinted for context)
        println!("   long{long_ms:.0}ms given (profile): {}", fmt_rec(p, &prec.rlong));
    }

    // ---- spectral A/B on _Frequency problems outside the worst-5
    let extra: Vec<usize> = probs
        .iter()
        .enumerate()
        .filter(|(i, p)| spectral_applies(p) && !worst.contains(i))
        .map(|(i, _)| i)
        .collect();
    if !extra.is_empty() {
        println!("\n== SPECTRAL A/B on non-worst _Frequency problems ==");
        for idx in extra {
            let p = &probs[idx];
            println!("-- [{}] {} best_params={:?}", idx + 1, p.name, p.best_params);
            let base = run_med(p, &p.start.clone(), 25.0, lever_reps, false, 0.0);
            println!("   base            given: {}", fmt_rec(p, &base));
            let (vars, spec_ms) = timed_spectral(p, &p.start.clone());
            if vars.is_empty() {
                println!("   spectral        given: estimator None");
            }
            for (label, q) in vars {
                let mut r = run_med(p, &q, 25.0, lever_reps, false, 0.0);
                r.wall += spec_ms;
                fix_gates(p, &mut r);
                println!(
                    "   {label:<30} given: {} | speedup {:.2}x{} | spec_est {:.3}ms",
                    fmt_rec(p, &r),
                    base.wall / r.wall.max(1e-9),
                    rescue(&base, &r),
                    spec_ms,
                );
            }
            let ro = run_med(p, &p.best_params.clone(), 25.0, lever_reps, false, 0.0);
            println!("   oracle(best)    given: {}", fmt_rec(p, &ro));
        }
    }
    println!("\nDONE fitbenchprof");
}

fn fix_gates(p: &Prob, r: &mut Rec) {
    let fin = r.params.iter().all(|v| v.is_finite()) && r.loss.is_finite();
    r.gate_loose = fin && r.loss <= p.loose_target;
    r.gate_tight = fin && r.loss <= p.tight_target;
}
