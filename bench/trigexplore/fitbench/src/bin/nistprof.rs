//! NIST StRD profile + 2x-lever hunt (27 problems x 2 official starts).
//! See docs/plans/TRIG_APPROX_EXPLORATION.md Round 3 (gate) and Rounds 4-5
//! (confirmed levers: spectral starts, lin-init, square-normal, erfcx-fast).
//! NIST is the last large untouched timed suite (54 gate cases at 25 ms).
//!
//! Data/model definitions copied from bench/suites/nist.py: MODELS
//! expressions, DIFFICULTY order, parse_dat logic (b-line regex, certified
//! RSS line, last "Data:" header, log response for Nelson), starts =
//! cols 0/1, certified = col 2. .dat files: data/external/nist (from
//! `uv run --no-sync python -m bench.prepare nist`, which unpacks
//! bench/fixtures/nist.zip) or $NISTPROF_DIR.
//!
//! Gate (bench/gate/workload.py _suite + worker.py record): loss <=
//! target and parameter error <= 1e-4, param err = min over certified
//! truth and _exchanged_truth permutations (workload.py:152-174: MGH17,
//! Lanczos1-3, Gauss1-3 exchangeable term groups) of
//! max_j |est-truth_j| / max(|truth_j|,1). Target replicates _suite:
//! ref_py = loss_at(certified) in normalised units (denominator =
//! mean(y^2), floored 1e-12; NIST loss_norm = mean_square), slack =
//! 1e-8*max(|ref_py|,1e-8), target = (ref_py+slack)*denom, converted to
//! Rust mean-SSE units (FitResult.loss). Status is printed separately
//! (gate quality solved() additionally requires converged|stalled).
//!
//! Protocol: every problem x {start1,start2} at 25 ms and 5 ms,
//! NISTPROF_REPS (default 7) reps, median wall (record = median-wall
//! rep). Worst 5 (gate fails at 25 ms desc, then 5 ms fails, then wall)
//! get levers at 25 ms, NISTPROF_LEVER_REPS reps (default 9):
//!   (a) lininit: FitOptions.linear_init (feature lininit; driver gates
//!       to single-variable data, so Nelson is a no-op by construction).
//!   (b) spectral: ESPRIT/Prony copied from src/spectral.rs into this
//!       bin (so it works in the mandated lininit-only build; the
//!       driver spectral_init field needs feature spectral-init).
//!       ENSO: ESPRIT k=3 (annual + 2 free sinusoids), plausibility
//!       window widened to angular freqs [0.05,0.65] (periods
//!       44.3/26.9 months -> w=0.14/0.23, annual w=0.52; the src window
//!       [0.2,4pi+0.5] would reject both free components). Raw-y and
//!       demeaned-y variants (b1 offset is a DC Hankel component).
//!       Larger period -> b4, smaller -> b7 (certified/start ordering;
//!       ENSO has no equivalent-truth entries, so the swapped ordering
//!       would fail param_tol despite an identical function).
//!       Lanczos1-3: Prony k=3 rates -> b2,b4,b6 ascending (certified
//!       ordering; all perms are gate-equivalent anyway). MGH17: Prony
//!       k=2 on differenced y (removes the b1 offset), rates -> b4,b5.
//!       Other models have no frequency/rate params: n/a. Estimator
//!       time is charged into the variant wall (driver t0 semantics).
//!   (c) sqnorm: note only (build feature square-normal, not enabled
//!       here): applies iff the LmFactor Jacobian is square
//!       (Full: m==p; Separable: m==#nonlin). Printed per worst case.
//!   (d) start variants (diagnostics, deterministic): oracle =
//!       certified params as p0; oracle_x10 / oracle_x0.1 = certified
//!       scaled componentwise x10 / x0.1. Separates "bad starts" from
//!       "basin/conditioning structure".
//!   (e) long: official starts at 1000 ms, 1 rep. Converges to gate =>
//!       deadline-bound crawl; converges to wrong loss => wrong basin;
//!       still deadline => severe crawl. (Gate quality deadline is
//!       20x25 = 500 ms; 1000 ms is a diagnostic, not a gate budget.)
//! Spectral probes also run A/B on ENSO/Lanczos/MGH17 when they are not
//! already in the worst-5. No randomness anywhere in this bin (lin-init
//! probes and the spectral estimators are deterministic in src).
//!
//! Run:
//!   cargo run --release --offline --features lininit \
//!     --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin nistprof
//! Env: NISTPROF_REPS, NISTPROF_LEVER_REPS, NISTPROF_LONG_MS,
//!      NISTPROF_ONLY=name1,name2 (substring filter),
//!      NISTPROF_DIR=<dir with .dat files>, NISTPROF_SKIP_LEVERS=1.

use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

// ------------------------------------------------------------------ models
// bench/suites/nist.py MODELS / DIFFICULTY / LOG_RESPONSE, verbatim.

struct Spec {
    name: &'static str,
    difficulty: &'static str,
    expr: &'static str,
    vars: &'static [&'static str],
}

const LANCZOS: &str = "b1*exp(-b2*x) + b3*exp(-b4*x) + b5*exp(-b6*x)";
const GAUSS: &str = "b1*exp(-b2*x) + b3*exp(-(x-b4)**2/b5**2) + b6*exp(-(x-b7)**2/b8**2)";
const RATIONAL3: &str =
    "(b1 + b2*x + b3*x**2 + b4*x**3) / (1 + b5*x + b6*x**2 + b7*x**3)";

const SPECS: &[Spec] = &[
    Spec { name: "Misra1a", difficulty: "lower", expr: "b1*(1 - exp(-b2*x))", vars: &["x"] },
    Spec { name: "Chwirut2", difficulty: "lower", expr: "exp(-b1*x) / (b2 + b3*x)", vars: &["x"] },
    Spec { name: "Chwirut1", difficulty: "lower", expr: "exp(-b1*x) / (b2 + b3*x)", vars: &["x"] },
    Spec { name: "Lanczos3", difficulty: "lower", expr: LANCZOS, vars: &["x"] },
    Spec { name: "Gauss1", difficulty: "lower", expr: GAUSS, vars: &["x"] },
    Spec { name: "Gauss2", difficulty: "lower", expr: GAUSS, vars: &["x"] },
    Spec { name: "DanWood", difficulty: "lower", expr: "b1*x**b2", vars: &["x"] },
    Spec { name: "Misra1b", difficulty: "lower", expr: "b1*(1 - (1 + b2*x/2)**(-2))", vars: &["x"] },
    Spec { name: "Kirby2", difficulty: "average", expr: "(b1 + b2*x + b3*x**2) / (1 + b4*x + b5*x**2)", vars: &["x"] },
    Spec { name: "Hahn1", difficulty: "average", expr: RATIONAL3, vars: &["x"] },
    Spec { name: "Nelson", difficulty: "average", expr: "b1 - b2*x1*exp(-b3*x2)", vars: &["x1", "x2"] },
    Spec { name: "MGH17", difficulty: "average", expr: "b1 + b2*exp(-x*b4) + b3*exp(-x*b5)", vars: &["x"] },
    Spec { name: "Lanczos1", difficulty: "average", expr: LANCZOS, vars: &["x"] },
    Spec { name: "Lanczos2", difficulty: "average", expr: LANCZOS, vars: &["x"] },
    Spec { name: "Gauss3", difficulty: "average", expr: GAUSS, vars: &["x"] },
    Spec { name: "Misra1c", difficulty: "average", expr: "b1*(1 - (1 + 2*b2*x)**(-1/2))", vars: &["x"] },
    Spec { name: "Misra1d", difficulty: "average", expr: "b1*b2*x / (1 + b2*x)", vars: &["x"] },
    Spec { name: "Roszman1", difficulty: "average", expr: "b1 - b2*x - atan2(b3, x - b4)/pi", vars: &["x"] },
    Spec {
        name: "ENSO",
        difficulty: "average",
        expr: "b1 + b2*cos(2*pi*x/12) + b3*sin(2*pi*x/12) + b5*cos(2*pi*x/b4) + b6*sin(2*pi*x/b4) + b8*cos(2*pi*x/b7) + b9*sin(2*pi*x/b7)",
        vars: &["x"],
    },
    Spec { name: "MGH09", difficulty: "higher", expr: "b1*(x**2 + x*b2) / (x**2 + x*b3 + b4)", vars: &["x"] },
    Spec { name: "Thurber", difficulty: "higher", expr: RATIONAL3, vars: &["x"] },
    Spec { name: "BoxBOD", difficulty: "higher", expr: "b1*(1 - exp(-b2*x))", vars: &["x"] },
    Spec { name: "Rat42", difficulty: "higher", expr: "b1 / (1 + exp(b2 - b3*x))", vars: &["x"] },
    Spec { name: "MGH10", difficulty: "higher", expr: "b1*exp(b2/(x + b3))", vars: &["x"] },
    Spec { name: "Eckerle4", difficulty: "higher", expr: "(b1/b2) * exp(-(x - b3)**2 / (2*b2**2))", vars: &["x"] },
    Spec { name: "Rat43", difficulty: "higher", expr: "b1 / (1 + exp(b2 - b3*x))**(1/b4)", vars: &["x"] },
    Spec { name: "Bennett5", difficulty: "higher", expr: "b1*(b2 + x)**(-1/b3)", vars: &["x"] },
];

// ------------------------------------------------------------- .dat parser
// Copy of nist.py parse_dat without regex: b-line
// `^\s*b(\d+)\s*=\s*(NUM)\s+(NUM)\s+(NUM)\s+(NUM)`, RSS after the first
// ':' on the "Residual Sum of Squares" line, last "Data:" header wins,
// Nelson y -> log(y).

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
    std::str::from_utf8(&s[start..i]).ok()?.parse::<f64>().ok().map(|v| (v, i))
}

struct RawProb {
    params: Vec<String>,
    variables: Vec<String>,
    cols: Vec<Vec<f64>>,
    y: Vec<f64>,
    start1: Vec<f64>,
    start2: Vec<f64>,
    certified: Vec<f64>,
    rss: f64,
}

fn parse_dat(path: &Path, name: &str) -> RawProb {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let lines: Vec<&str> = text.lines().collect();
    let mut rows: Vec<(usize, [f64; 4])> = Vec::new();
    let mut rss: Option<f64> = None;
    for line in &lines {
        let t = line.trim_start();
        if t.starts_with('b') {
            let b = t.as_bytes();
            let mut i = 1usize;
            let ds = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i > ds {
                let idx: usize = t[ds..i].parse().unwrap_or(0);
                let mut j = i;
                while j < b.len() && b[j] == b' ' {
                    j += 1;
                }
                if j < b.len() && b[j] == b'=' {
                    j += 1;
                    while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                        j += 1;
                    }
                    let mut vals = [0.0f64; 4];
                    let mut ok = true;
                    for v in vals.iter_mut() {
                        match scan_num(b, j) {
                            Some((val, nj)) => {
                                *v = val;
                                j = nj;
                                while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                                    j += 1;
                                }
                            }
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        rows.push((idx, vals));
                    }
                }
            }
        }
        if t.starts_with("Residual Sum of Squares") && rss.is_none() {
            if let Some(c) = line.find(':') {
                let rest = line[c + 1..].as_bytes();
                for k in 0..rest.len() {
                    if let Some((v, _)) = scan_num(rest, k) {
                        rss = Some(v);
                        break;
                    }
                }
            }
        }
    }
    rows.sort_by_key(|r| r.0);
    assert!(!rows.is_empty(), "{name}: no b-lines parsed");
    let data_hdr = lines
        .iter()
        .rposition(|l| l.trim_start().starts_with("Data:"))
        .unwrap_or_else(|| panic!("{name}: no Data: header"));
    let cols_hdr: Vec<String> = lines[data_hdr]
        .split_once(':')
        .map(|(_, r)| r.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    let ycol = cols_hdr.iter().position(|c| c == "y").expect("y column");
    let variables: Vec<String> = cols_hdr.iter().filter(|c| *c != "y").cloned().collect();
    let mut cols: Vec<Vec<f64>> = variables.iter().map(|_| Vec::new()).collect();
    let mut y: Vec<f64> = Vec::new();
    for line in &lines[data_hdr + 1..] {
        if line.trim().is_empty() {
            continue;
        }
        let vals: Vec<f64> = line
            .split_whitespace()
            .map(|tok| tok.parse::<f64>().unwrap_or_else(|_| panic!("{name}: bad token {tok}")))
            .collect();
        assert_eq!(vals.len(), cols_hdr.len(), "{name}: ragged data row {line:?}");
        y.push(vals[ycol]);
        for (ci, v) in variables.iter().enumerate() {
            let _ = v;
            let src = cols_hdr.iter().position(|c| c == &variables[ci]).unwrap();
            cols[ci].push(vals[src]);
        }
    }
    if name == "Nelson" {
        for v in y.iter_mut() {
            *v = v.ln();
        }
    }
    let take = |k: usize| rows.iter().map(|r| r.1[k]).collect::<Vec<f64>>();
    RawProb {
        params: rows.iter().map(|r| format!("b{}", r.0)).collect(),
        variables,
        cols,
        y,
        start1: take(0),
        start2: take(1),
        certified: take(2),
        rss: rss.unwrap_or_else(|| panic!("{name}: no certified RSS")),
    }
}

// ------------------------------------------------------- equivalent truth
// workload.py _exchanged_truth: permutations of exchangeable term groups.

fn permutations(n: usize) -> Vec<Vec<usize>> {
    fn heap(a: &mut Vec<usize>, k: usize, out: &mut Vec<Vec<usize>>) {
        if k == 1 {
            out.push(a.clone());
            return;
        }
        for i in 0..k {
            heap(a, k - 1, out);
            if k % 2 == 1 {
                a.swap(0, k - 1);
            } else {
                a.swap(i, k - 1);
            }
        }
    }
    let mut a: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    if n <= 1 {
        out.push(a);
    } else {
        heap(&mut a, n, &mut out);
    }
    out
}

fn exchanged_truth(name: &str, truth: &[f64]) -> Vec<Vec<f64>> {
    let groups: &[&[usize]] = match name {
        "MGH17" => &[&[1, 3], &[2, 4]],
        "Lanczos1" | "Lanczos2" | "Lanczos3" => &[&[0, 1], &[2, 3], &[4, 5]],
        "Gauss1" | "Gauss2" | "Gauss3" => &[&[2, 3, 4], &[5, 6, 7]],
        _ => return Vec::new(),
    };
    let identity: Vec<usize> = (0..groups.len()).collect();
    let mut out = Vec::new();
    for ordering in permutations(groups.len()) {
        if ordering == identity {
            continue;
        }
        let mut values = truth.to_vec();
        for (j, &source) in ordering.iter().enumerate() {
            for (d, s) in groups[j].iter().zip(groups[source].iter()) {
                values[*d] = truth[*s];
            }
        }
        out.push(values);
    }
    out
}

fn param_err(params: &[f64], targets: &[Vec<f64>]) -> f64 {
    if params.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let mut best = f64::INFINITY;
    for t in targets {
        if t.len() != params.len() {
            continue;
        }
        let e = params
            .iter()
            .zip(t.iter())
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0f64, f64::max);
        best = best.min(e);
    }
    best
}

// ----------------------------------------------------------------- problem

struct Prob {
    name: &'static str,
    difficulty: &'static str,
    expr: &'static str,
    variables: Vec<String>,
    cols: Vec<Vec<f64>>,
    y: Vec<f64>,
    start1: Vec<f64>,
    start2: Vec<f64>,
    certified: Vec<f64>,
    certified_rss: f64,
    model: Model,
    ref_loss: f64, // Rust mean-SSE loss at certified params
    target: f64,   // gate target in Rust mean-SSE units
    targets: Vec<Vec<f64>>, // certified + equivalents, for param err
    lin: Vec<usize>,
    nonlin: Vec<usize>,
    m: usize,
    p: usize,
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
    // LmFactor sees m x p (Full) or m x #nonlin (Separable); Linear goes
    // through the linear solver, not the square/square-normal path.
    match route(p) {
        "Full" => p.m == p.p,
        "Separable" => p.m == p.nonlin.len(),
        _ => false,
    }
}

fn load_all(dir: &Path, only: &[String]) -> Vec<Prob> {
    let mut out = Vec::new();
    for spec in SPECS {
        if !only.is_empty() && !only.iter().any(|f| spec.name.contains(f.as_str())) {
            continue;
        }
        let path = dir.join(format!("{}.dat", spec.name));
        if !path.exists() {
            eprintln!("nistprof: missing data file {}", path.display());
            continue;
        }
        let raw = parse_dat(&path, spec.name);
        assert_eq!(raw.variables, spec.vars, "{}: variables differ from nist.py", spec.name);
        let vars: Vec<String> = spec.vars.iter().map(|s| s.to_string()).collect();
        let model = compile(spec.expr, &vars, Some(&raw.params)).unwrap_or_else(|e| {
            panic!("{}: compile({:?}): {e}", spec.name, spec.expr)
        });
        let (lin, nonlin, ref_loss) = {
            let mut prob = Problem::new(&model, raw.cols.clone(), raw.y.clone(), None)
                .unwrap_or_else(|e| panic!("{}: bind: {e}", spec.name));
            let mut buf = vec![0.0; prob.m];
            let sse = prob.residual(&raw.certified, &mut buf);
            (prob.lin.clone(), prob.nonlin.clone(), prob.loss(sse))
        };
        // Gate target, workload.py _suite arithmetic.
        let m = raw.y.len();
        let denom = (raw.y.iter().map(|v| v * v).sum::<f64>() / m as f64).max(1e-12);
        let ref_py = ref_loss / denom;
        let slack = 1e-8 * ref_py.abs().max(1e-8);
        let target = (ref_py + slack) * denom;
        let mut targets = vec![raw.certified.clone()];
        targets.extend(exchanged_truth(spec.name, &raw.certified));
        out.push(Prob {
            name: spec.name,
            difficulty: spec.difficulty,
            expr: spec.expr,
            variables: vars,
            cols: raw.cols,
            y: raw.y,
            start1: raw.start1,
            start2: raw.start2,
            certified: raw.certified,
            certified_rss: raw.rss,
            model,
            ref_loss,
            target,
            targets,
            lin,
            nonlin,
            m,
            p: raw.params.len(),
        });
    }
    out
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
    perr: f64,
    gate: bool,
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

fn run_med(p: &Prob, p0: &[f64], budget_ms: f64, reps: usize, linear_init: bool) -> Rec {
    let opts = opts_for(budget_ms, linear_init);
    let mut timed: Vec<(f64, FitResult)> = Vec::with_capacity(reps);
    for _ in 0..reps {
        let data = Data {
            x: p.cols.clone(),
            y: p.y.clone(),
            w: None,
            p0: Some(p0.to_vec()),
        };
        let t0 = Instant::now();
        let r = p
            .model
            .fit(data, &opts)
            .unwrap_or_else(|e| panic!("{} fit: {e}", p.name));
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    timed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let (_wall, r) = &timed[timed.len() / 2];
    let perr = param_err(&r.params, &p.targets);
    let gate = r.loss.is_finite()
        && r.loss <= p.target
        && perr <= 1e-4
        && r.params.iter().all(|v| v.is_finite());
    Rec {
        wall: median(&timed.iter().map(|t| t.0).collect::<Vec<_>>()),
        status: r.status.to_string(),
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        params: r.params.clone(),
        perr,
        gate,
    }
}

fn same_trajectory(a: &Rec, b: &Rec) -> bool {
    a.steps == b.steps && a.nfev == b.nfev && a.params == b.params && a.status == b.status
}

fn fmt_rec(p: &Prob, r: &Rec) -> String {
    format!(
        "wall {:8.3}ms {:<10} steps {:>5} nfev {:>6} loss/ref {:>10.3e} perr {:>9.3e} gate {}",
        r.wall,
        r.status,
        r.steps,
        r.nfev,
        if p.ref_loss > 0.0 { r.loss / p.ref_loss } else { f64::NAN },
        r.perr,
        if r.gate { "Y" } else { "N" },
    )
}

// ------------------------------------------------- spectral (copied/adapted)
// Copied from src/spectral.rs (solve_ls, uniform_step, esprit/prony core);
// ENSO plausibility window widened (see header). Deterministic.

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

fn uniform_step(x: &[f64], y: &[f64], k: usize) -> Option<f64> {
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
        let tol = 1e-9 * h + 1e-12 * (1.0 + w[0].abs() + w[1].abs());
        if d <= 0.0 || (d - h).abs() > tol {
            return None;
        }
    }
    Some(h)
}

fn fill_grid(have: &[f64], k: usize, lo: f64, hi: f64) -> Vec<f64> {
    let mut out = have.to_vec();
    let cand: Vec<f64> = (0..40).map(|i| lo + (hi - lo) * i as f64 / 39.0).collect();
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

fn fill_rates(have: &[f64], k: usize) -> Vec<f64> {
    let mut rates = have.to_vec();
    if rates.len() < k {
        let cand: Vec<f64> = (0..24)
            .map(|i| (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * i as f64 / 23.0).exp())
            .collect();
        while rates.len() < k {
            let mut best_c = cand[0];
            let mut best_d = f64::NEG_INFINITY;
            for &cv in &cand {
                let d = rates.iter().map(|&r| (cv.ln() - r.ln()).abs()).fold(f64::INFINITY, f64::min);
                if d > best_d {
                    best_d = d;
                    best_c = cv;
                }
            }
            rates.push(best_c);
        }
    }
    rates
}

/// ESPRIT with widened window [0.05, 0.65] rad/unit-x (ENSO periods).
fn esprit_wide(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    let h = uniform_step(x, y, k)?;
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
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && (0.05..0.65).contains(&f) {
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
    let mut freqs = fill_grid(&freqs, k, 0.05, 0.65);
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(freqs)
}

fn exp_mse(x: &[f64], y: &[f64], rates: &[f64]) -> f64 {
    let m = x.len();
    let mut a = DMatrix::<f64>::zeros(m, rates.len().max(1));
    for (j, &b) in rates.iter().enumerate() {
        for i in 0..m {
            a[(i, j)] = (-b * x[i]).exp();
        }
    }
    let amps = solve_ls(&a, y);
    x.iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            let r = yi - rates.iter().zip(&amps).map(|(&b, &amp)| amp * (-b * xi).exp()).sum::<f64>();
            r * r
        })
        .sum::<f64>()
        / m as f64
}

/// Prony rates, copied from src/spectral.rs.
fn prony_rates(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    uniform_step(x, y, k)?;
    let mut best: Option<(f64, Vec<f64>, usize, usize)> = None;
    for &stride in &[1usize, 2, 4, 8] {
        let seq: Vec<f64> = y.iter().step_by(stride).copied().collect();
        let n = seq.len();
        if n < 2 * k || stride >= x.len() {
            continue;
        }
        let h = x[stride] - x[0];
        if h <= 0.0 {
            continue;
        }
        let eqs = n - k;
        let mut a = DMatrix::<f64>::zeros(eqs, k);
        let mut bvec = vec![0.0f64; eqs];
        for (row, t) in (k..n).enumerate() {
            for j in 0..k {
                a[(row, j)] = seq[t - k + j];
            }
            bvec[row] = seq[t];
        }
        let coef = solve_ls(&a, &bvec);
        let mut comp = DMatrix::<f64>::zeros(k, k);
        for i in 1..k {
            comp[(i, i - 1)] = 1.0;
        }
        for i in 0..k {
            comp[(i, k - 1)] = coef[i];
        }
        let eig = comp.complex_eigenvalues();
        let mut rates: Vec<f64> = Vec::new();
        for i in 0..k {
            let z = eig[i];
            let rate_ok = z.im.abs() <= 1e-3 * (1.0 + z.re.abs()) && z.re > 0.02 && z.re < 1.0;
            if rate_ok {
                let b = -(z.re.ln()) / h;
                if b.is_finite() && (0.01..50.0).contains(&b) {
                    rates.push(b);
                }
            }
        }
        let valid = rates.len();
        let mut rates = fill_rates(&rates, k);
        rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mse = exp_mse(x, y, &rates);
        let replace = match &best {
            None => true,
            Some((bm, _, _, bs)) => mse < *bm * 0.999 || (mse < *bm * 1.001 && stride > *bs),
        };
        if replace {
            best = Some((mse, rates, valid, stride));
        }
    }
    match best {
        Some((_, rates, valid, _)) if valid > 0 => Some(rates),
        _ => None,
    }
}

/// Spectral p0 for the models that have frequency/rate params.
/// Returns (label, p0) variants; empty = not applicable / estimator None.
/// Amplitudes/offsets keep the caller's start (linear params are
/// VarPro-eliminated; nonlin amps in Lanczos are linear too).
fn spectral_variants(p: &Prob, start: &[f64]) -> Vec<(String, Vec<f64>)> {
    let x = &p.cols[0];
    let mut out = Vec::new();
    match p.name {
        "ENSO" => {
            let annual = 2.0 * std::f64::consts::PI / 12.0;
            for (label, yy) in [
                ("spec-esprit-raw", p.y.clone()),
                (
                    "spec-esprit-demean",
                    {
                        let mu = p.y.iter().sum::<f64>() / p.y.len() as f64;
                        p.y.iter().map(|v| v - mu).collect::<Vec<f64>>()
                    },
                ),
            ] {
                if let Some(freqs) = esprit_wide(x, &yy, 3) {
                    // Drop the component nearest the fixed annual frequency;
                    // larger period (smaller w) -> b4, smaller -> b7.
                    let mut rest: Vec<f64> = freqs.clone();
                    let drop = rest
                        .iter()
                        .enumerate()
                        .min_by(|a, b| {
                            (a.1 - annual).abs().partial_cmp(&(b.1 - annual).abs()).unwrap()
                        })
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    rest.remove(drop);
                    if rest.len() == 2 {
                        rest.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let mut q = start.to_vec();
                        q[3] = 2.0 * std::f64::consts::PI / rest[0]; // b4: larger period
                        q[6] = 2.0 * std::f64::consts::PI / rest[1]; // b7
                        out.push((format!("{label} est={freqs:?}"), q));
                    }
                }
            }
        }
        "Lanczos1" | "Lanczos2" | "Lanczos3" => {
            if let Some(rates) = prony_rates(x, &p.y, 3) {
                let mut q = start.to_vec();
                q[1] = rates[0];
                q[3] = rates[1];
                q[5] = rates[2];
                out.push((format!("spec-prony rates={rates:?}"), q));
            }
        }
        "MGH17" => {
            let diff: Vec<f64> = p.y.windows(2).map(|w| w[1] - w[0]).collect();
            if let Some(rates) = prony_rates(&x[..diff.len()], &diff, 2) {
                let mut q = start.to_vec();
                q[3] = rates[0];
                q[4] = rates[1];
                out.push((format!("spec-prony-diff rates={rates:?}"), q));
            }
        }
        _ => {}
    }
    out
}

/// Charge the estimator like the driver does (its t0 precedes the
/// spectral estimate): time spectral_variants once (repeated for
/// sub-ms stability), split evenly across variants (ENSO runs two
/// ESPRIT passes, one per variant), add to each variant's fit wall.
/// The caller must add the returned per-variant ms to Rec.wall.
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

fn spectral_applies(name: &str) -> bool {
    matches!(name, "ENSO" | "Lanczos1" | "Lanczos2" | "Lanczos3" | "MGH17")
}

// -------------------------------------------------------------------- main

struct ProfRec {
    idx: usize,
    r25: Rec,
    r5: Rec,
}

fn find_data_dir() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(d) = std::env::var("NISTPROF_DIR") {
        cands.push(PathBuf::from(d));
    }
    cands.push(PathBuf::from("data/external/nist"));
    cands.push(PathBuf::from(
        "/private/var/folders/pn/rh6kmyjd59lbstgq8p4xbpfw0000gp/T/opencode/nistdata",
    ));
    cands.into_iter().find(|d| d.join("Misra1a.dat").exists())
}

fn main() {
    let reps: usize = std::env::var("NISTPROF_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let lever_reps: usize = std::env::var("NISTPROF_LEVER_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9);
    let long_ms: f64 = std::env::var("NISTPROF_LONG_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000.0);
    let only: Vec<String> = std::env::var("NISTPROF_ONLY")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let skip_levers = std::env::var_os("NISTPROF_SKIP_LEVERS").is_some();

    let mode_lin = cfg!(feature = "lininit");
    let mode_sq = cfg!(feature = "sqnorm");
    println!("== nistprof: NIST StRD profile (27 problems x 2 starts) ==");
    println!(
        "build: lininit={mode_lin} sqnorm={mode_sq} (spectral estimator copied into bin; driver spectral_init unused)"
    );
    println!("reps={reps} (profile), lever_reps={lever_reps}, long_diag={long_ms}ms");

    let Some(dir) = find_data_dir() else {
        eprintln!(
            "nistprof: BLOCKER: NIST .dat files not found. Looked in $NISTPROF_DIR, \
             data/external/nist, and the session temp extraction. Restore them with:\n\
             \x20 uv run --no-sync python -m bench.prepare nist\n\
             (unpacks bench/fixtures/nist.zip into data/external/nist), \
             or set NISTPROF_DIR=<dir containing the 27 .dat files>."
        );
        std::process::exit(2);
    };
    let probs = load_all(&dir, &only);
    println!("data dir: {} ({} problems loaded)\n", dir.display(), probs.len());
    if probs.is_empty() {
        println!("no problems matched NISTPROF_ONLY filter");
        return;
    }

    // Warmup: one untimed fit per model (tape binding / code paths).
    for p in &probs {
        let _ = run_med(p, &p.start1, 25.0, 1, false);
    }

    // ---- profile table at 25 ms and 5 ms
    println!("== PROFILE: gate = loss<=target AND param_err<=1e-4 (status shown separately) ==");
    let mut prof: Vec<ProfRec> = Vec::new();
    for (idx, p) in probs.iter().enumerate() {
        let rss_ratio = if p.certified_rss > 0.0 {
            p.ref_loss * p.m as f64 / p.certified_rss
        } else {
            f64::NAN
        };
        println!(
            "-- {} [{}] m={} p={} route={} lin={:?} nonlin={:?} ref={:.6e} target={:.6e} rss_rust/cert={:.6} sqnorm_square={}",
            p.name,
            p.difficulty,
            p.m,
            p.p,
            route(p),
            p.lin,
            p.nonlin,
            p.ref_loss,
            p.target,
            rss_ratio,
            sqnorm_applies(p),
        );
        for (si, start) in [("start1", &p.start1), ("start2", &p.start2)] {
            let r25 = run_med(p, start, 25.0, reps, false);
            let r5 = run_med(p, start, 5.0, reps, false);
            println!("   {si} 25ms: {}", fmt_rec(p, &r25));
            println!("   {si}  5ms: {}", fmt_rec(p, &r5));
            prof.push(ProfRec { idx, r25, r5 });
        }
    }

    let g25 = prof.iter().filter(|r| r.r25.gate).count();
    let g5 = prof.iter().filter(|r| r.r5.gate).count();
    let dl25 = prof.iter().filter(|r| r.r25.status == "deadline").count();
    let dl5 = prof.iter().filter(|r| r.r5.status == "deadline").count();
    println!(
        "\nSUMMARY profile: gate@25ms {g25}/{} gate@5ms {g5}/{} deadline@25ms {} deadline@5ms {}",
        prof.len(),
        prof.len(),
        dl25,
        dl5,
    );
    for diff in ["lower", "average", "higher"] {
        let sel: Vec<&ProfRec> = prof
            .iter()
            .filter(|r| probs[r.idx].difficulty == diff)
            .collect();
        if sel.is_empty() {
            continue;
        }
        println!(
            "  {}: gate@25 {}/{} gate@5 {}/{} deadline@25 {}",
            diff,
            sel.iter().filter(|r| r.r25.gate).count(),
            sel.len(),
            sel.iter().filter(|r| r.r5.gate).count(),
            sel.len(),
            sel.iter().filter(|r| r.r25.status == "deadline").count(),
        );
    }

    if skip_levers {
        println!("\n(NISTPROF_SKIP_LEVERS set: lever section skipped)");
        return;
    }

    // ---- worst-5 ranking
    struct Rank {
        idx: usize,
        fails25: usize,
        fails5: usize,
        wall25: f64,
    }
    let mut ranks: Vec<Rank> = Vec::new();
    for (idx, p) in probs.iter().enumerate() {
        let _ = p;
        let sel: Vec<&ProfRec> = prof.iter().filter(|r| r.idx == idx).collect();
        ranks.push(Rank {
            idx,
            fails25: sel.iter().filter(|r| !r.r25.gate).count(),
            fails5: sel.iter().filter(|r| !r.r5.gate).count(),
            wall25: sel.iter().map(|r| r.r25.wall).sum(),
        });
    }
    ranks.sort_by(|a, b| {
        b.fails25
            .cmp(&a.fails25)
            .then(b.fails5.cmp(&a.fails5))
            .then(b.wall25.partial_cmp(&a.wall25).unwrap_or(std::cmp::Ordering::Equal))
    });
    println!("\n== RANKING (fails@25 desc, fails@5 desc, wall@25 desc) ==");
    for r in &ranks {
        let p = &probs[r.idx];
        println!(
            "  {:<10} [{}] fails25={} fails5={} sumwall25={:.3}ms",
            p.name, p.difficulty, r.fails25, r.fails5, r.wall25
        );
    }
    let worst: Vec<usize> = ranks.iter().take(5).map(|r| r.idx).collect();

    // ---- lever section
    println!("\n== LEVERS on worst 5 (25 ms unless noted; speedup vs lever-base at same starts) ==");
    for &idx in &worst {
        let p = &probs[idx];
        println!(
            "-- {} [{}] m={} p={} route={} nonlin={:?} vars={:?} sqnorm_square={} (square-normal {}: applies iff LmFactor Jacobian square; measured m vs target dims above)",
            p.name,
            p.difficulty,
            p.m,
            p.p,
            route(p),
            p.nonlin,
            p.variables,
            sqnorm_applies(p),
            if sqnorm_applies(p) { "feature" } else { "feature (n/a here: tall Jacobian)" },
        );
        println!("   certified={:?}", p.certified);
        println!("   expr={}", p.expr);
        let starts: [(&str, &Vec<f64>); 2] = [("start1", &p.start1), ("start2", &p.start2)];
        let mut base_recs: Vec<Rec> = Vec::new();
        for (si, start) in &starts {
            let r = run_med(p, start, 25.0, lever_reps, false);
            println!("   base     {si}: {}", fmt_rec(p, &r));
            base_recs.push(r);
        }
        // (a) lininit
        if mode_lin {
            let mut identical = 0usize;
            for (k, (si, start)) in starts.iter().enumerate() {
                let r = run_med(p, start, 25.0, lever_reps, true);
                if same_trajectory(&r, &base_recs[k]) {
                    identical += 1;
                }
                println!(
                    "   lininit  {si}: {} | speedup {:.2}x{}",
                    fmt_rec(p, &r),
                    base_recs[k].wall / r.wall.max(1e-9),
                    rescue(&base_recs[k], &r),
                );
            }
            println!(
                "   lininit identical-trajectory {identical}/2 (steps+nfev+status+params equal: probe rejected / no-op receipt)"
            );
        } else {
            println!("   lininit  n/a (build without --features lininit)");
        }
        // (b) spectral
        if spectral_applies(p.name) {
            let mut any = false;
            for (si, start) in &starts {
                let (vars, spec_ms) = timed_spectral(p, start);
                for (label, q) in vars {
                    any = true;
                    let k = if *si == "start1" { 0 } else { 1 };
                    let mut r = run_med(p, &q, 25.0, lever_reps, false);
                    r.wall += spec_ms; // estimator charged to the fit, as in the driver
                    println!(
                        "   {label:<28} {si}: {} | speedup {:.2}x{} | spec_est {:.3}ms | p0={q:?}",
                        fmt_rec(p, &r),
                        base_recs[k].wall / r.wall.max(1e-9),
                        rescue(&base_recs[k], &r),
                        spec_ms,
                    );
                }
            }
            if any {
                println!("   spectral certified (diagnostic): {:?}", p.certified);
            } else {
                println!("   spectral: estimator returned None for both official starts");
            }
        } else {
            println!("   spectral n/a (no angular-frequency/decay-rate params in this model)");
        }
        // (d) start variants
        let x10: Vec<f64> = p.certified.iter().map(|v| if *v != 0.0 { v * 10.0 } else { 10.0 }).collect();
        let x01: Vec<f64> = p.certified.iter().map(|v| if *v != 0.0 { v * 0.1 } else { 0.1 }).collect();
        for (label, q) in [
            ("oracle".to_string(), p.certified.clone()),
            ("oracle_x10".to_string(), x10),
            ("oracle_x0.1".to_string(), x01),
        ] {
            let r = run_med(p, &q, 25.0, lever_reps, false);
            println!("   {label:<28} cert: {}", fmt_rec(p, &r));
        }
        // (e) long diagnostic
        for (si, start) in &starts {
            let r = run_med(p, start, long_ms, 1, false);
            println!("   long{long_ms:.0}ms {si}: {}", fmt_rec(p, &r));
        }
    }

    // ---- spectral A/B on spectral-class problems outside the worst-5
    let extra: Vec<usize> = probs
        .iter()
        .enumerate()
        .filter(|(i, p)| spectral_applies(p.name) && !worst.contains(i))
        .map(|(i, _)| i)
        .collect();
    if !extra.is_empty() {
        println!("\n== SPECTRAL A/B on non-worst spectral-class problems ==");
        for idx in extra {
            let p = &probs[idx];
            println!("-- {} certified={:?}", p.name, p.certified);
            for (si, start) in [("start1", &p.start1), ("start2", &p.start2)] {
                let base = run_med(p, start, 25.0, lever_reps, false);
                println!("   base            {si}: {}", fmt_rec(p, &base));
                let (vars, spec_ms) = timed_spectral(p, start);
                if vars.is_empty() {
                    println!("   spectral        {si}: estimator None");
                }
                for (label, q) in vars {
                    let mut r = run_med(p, &q, 25.0, lever_reps, false);
                    r.wall += spec_ms; // estimator charged to the fit, as in the driver
                    println!(
                        "   {label:<28} {si}: {} | speedup {:.2}x{} | spec_est {:.3}ms",
                        fmt_rec(p, &r),
                        base.wall / r.wall.max(1e-9),
                        rescue(&base, &r),
                        spec_ms,
                    );
                }
            }
            let ro = run_med(p, &p.certified, 25.0, lever_reps, false);
            println!("   oracle (ceiling) cert: {}", fmt_rec(p, &ro));
        }
    }
    println!("\nDONE nistprof");
}

fn rescue(base: &Rec, r: &Rec) -> &'static str {
    if !base.gate && r.gate {
        " RESCUE"
    } else if base.gate && !r.gate {
        " LOSES-GATE"
    } else {
        ""
    }
}
