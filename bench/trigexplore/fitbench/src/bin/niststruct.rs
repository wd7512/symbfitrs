//! NIST structural-start batch: can a cheap structural start speed up or
//! rescue the slowest remaining NIST problems, beyond the Lanczos
//! exp-mixture kind-routing (2.70x, src/spectral.rs head commit)?
//!
//! Scope (the slowest NIST problems in the nistprof table, Lanczos now
//! routed and therefore excluded as already covered): ENSO, Hahn1,
//! Gauss1, Gauss2, Gauss3, Bennett5 -- 6 problems x 2 official starts.
//! New bin only; no src/ edits. Loader/gate copied from nistprof.rs.
//!
//! MODEL AUDIT (bench/suites/nist.py):
//! * Gauss1-3 (_GAUSS, nist.py:49): b1*exp(-b2*x) + b3*exp(-(x-b4)^2/b5^2)
//!   + b6*exp(-(x-b7)^2/b8^2) -- a decaying-exponential background plus TWO
//!   gaussians (centres b4<b7, widths b5/b8 in exp(-((x-c)/w)^2) form,
//!   i.e. peakinit's b = 1/w^2). nistprof gate-equivalent groups for Gauss
//!   are &[2,3,4] and &[5,6,7] (0-based), the two gaussian terms.
//! * Hahn1 (_RATIONAL3, nist.py:50,63): cubic/cubic rational
//!   (b1+b2 x+b3 x^2+b4 x^3)/(1+b5 x+b6 x^2+b7 x^3). NOT a scalar link of
//!   an affine argument (output register is a Div; lininit
//!   structural_gate, src/lininit.rs:290-326, would return NoLink), but
//!   the equation y*Den(x) - Num(x) = 0 rearranges to a system LINEAR in
//!   all 7 parameters: y = b1+b2 x+b3 x^2+b4 x^3 - b5 x y - b6 x^2 y
//!   - b7 x^3 y (equation-error linearisation, lininit-style inversion
//!   applied to the rearranged equation instead of an output link).
//! * ENSO (nist.py:73-74): b1 + annual sin/cos (fixed 2*pi*x/12) + two free
//!   sinusoid pairs with periods b4, b7 (angular freqs 2*pi/b4, 2*pi/b7).
//!   3 frequencies total, 2 free (b4, b7); the other 7 params are linear
//!   given the periods. Certified periods 44.31/26.89 (freqs 0.142/0.234,
//!   annual 0.524) -- outside src/spectral.rs's plausible window
//!   (0.2..4*pi+0.5, src/spectral.rs:331; fill grid W_LO/W_HI :54-55), so
//!   the copied estimator widens the acceptance/fill window to
//!   [0.05, 0.65] (nistprof.rs:33-37,666 precedent).
//! * Bennett5 (nist.py:82): b1*(b2+x)^(-1/b3), b1<0, y<0 throughout.
//!   log|y| = log|b1| - (1/b3)*log(b2+x): linear in (log|b1|, 1/b3) given
//!   the shift b2 -- a log-log transform-LS (the same transform-then-LS
//!   pattern as peakinit's logit LS, peakinit.rs:174-229).

//! ESTIMATORS (all data-only, deterministic; charged per fit, timed by
//! repetition-average; copied/adapted logic, small LS via column-scaled
//! normal equations except the copied SVD helpers in the ENSO path):
//! * Gauss1-3: peakinit est_gaussian (peakinit.rs:130-172) generalised to
//!   exp background + 2 peaks: interior local maxima of the 5-pt smoothed
//!   y (greedy by height, min separation 0.08*span) seed centres; far-from-
//!   peak points give the background by log(y) linear LS (b1, b2); per peak
//!   a weighted (w=resid^2) log-quadratic LS on y - background - other peak
//!   gives (amp, centre, width) exactly as peakinit (b=-q2, c=q1/(2b));
//!   linear LS refits all 3 amplitudes given (b2, centres, widths); 2
//!   rounds (peakinit's count).
//! * Hahn1: scaled (u=x/max|x|) equation-error LS in the 7 a-coefficients,
//!   then 3 Sanathanan-Koerner reweightings (row scale 1/|Den_prev(u)|)
//!   approximating output-error LS; transform back b_k = a_k/s^k. No
//!   sign restriction on Den (iterates may cross zero between samples;
//!   rejected only if Den is ~0/non-finite ON a sample).
//! * ENSO: constant-aware ESPRIT v2 copied from src/spectral.rs
//!   (esprit_frequencies :421-459 incl. first-difference + demean
//!   candidates scored by ls_sin_cos_const :355-377, esprit_v1 core
//!   :287-348, demean_iterate :384-394; k=3 here so the k=1 fast path is
//!   not used), window widened as above. Drop the estimate nearest the
//!   fixed annual freq; larger period -> b4, smaller -> b7 (certified and
//!   both official starts order b4>b7; ENSO has no gate-equivalent
//!   permutations, so a swapped assignment would fail param_tol at
//!   identical loss). Linear amps (b1,b2,b3,b5,b6,b8,b9) by LS on
//!   [1, cos/sin(annual x), cos/sin(w1 x), cos/sin(w2 x)].
//! * Bennett5: log-quadratic derivative estimate of the shift + exact
//!   log-log LS. ly=log|y| fit by a quadratic in (x-xmean) (one O(m) pass,
//!   m log evals total): slope beta and curvature 2*gamma of -k/(b2+x)
//!   (k=1/b3) give S=b2+xmean = -beta/(2 gamma) and k. Then one exact
//!   log-log linear LS at that b2 yields (log|b1|, slope) -> (b1, b3).
//!   (A golden-section search over b2 in full log space was prototyped:
//!   loss 3.40314e-6 vs 3.46017e-6 for the quadratic estimate, certified
//!   3.40291e-6 -- the ~2e3 extra ln evals cost more than the 43 us fit
//!   they would polish, so the cheap closed form is kept.)
//! Estimator failure (None) falls back to the official start; the failed
//! attempt's cost is still charged to the struct arm.
//!
//! PROTOCOL: 25 ms budget (the gate budget), NISTSTRUCT_REPS reps
//! (default 10) per problem x {start1, start2}, median-wall rep reported
//! (nistprof semantics). Gate replicates bench/gate workload.py _suite:
//! loss <= target (ref_py = loss_at(certified)/mean(y^2), slack
//! 1e-8*max(|ref_py|,1e-8)) AND param err <= 1e-4, param err = min over
//! certified + _exchanged_truth permutations (Gauss1-3 term groups) of
//! max_j |est-truth_j|/max(|truth_j|,1). Status printed separately.
//! Struct wall = fit wall + measured estimator ms (driver t0 semantics).
//! A secondary "guarded" arm (accept struct start only if its initial
//! loss < official start's initial loss, estimator charged either way)
//! is composed from the two arms' median records and initial losses.
//!
//! 2X CRITERION (defined here): class = the 6 problems above x 2 starts
//! = 12 records at 25 ms (the slowest NIST problems remaining after the
//! Lanczos kind-routing). PASS iff class-total median-wall ratio
//! (base/struct, estimator charged) >= 2.0 AND struct gate count >= base
//! gate count. Per-problem ratio = sum of the 2 starts' median walls,
//! base/struct. Rescue = a record with base gate N and struct gate Y.
//! Median per-record speedup and the guarded arm are reported alongside;
//! the headline verdict is the class-total criterion above.
//!
//! Run:
//!   cargo run --release --offline --features spectralinit \
//!     --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin niststruct
//! Env: NISTSTRUCT_REPS, NISTSTRUCT_BUDGET_MS, NISTSTRUCT_ONLY (substring
//! filter), NISTSTRUCT_DIR (or NISTPROF_DIR) = dir with the .dat files.
//! Data: data/external/nist (uv run --no-sync python -m bench.prepare nist).

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

// ------------------------------------------------------------------ models
// bench/suites/nist.py MODELS (subset: the six in-scope problems).

struct Spec {
    name: &'static str,
    difficulty: &'static str,
    expr: &'static str,
    vars: &'static [&'static str],
}

const GAUSS: &str = "b1*exp(-b2*x) + b3*exp(-(x-b4)**2/b5**2) + b6*exp(-(x-b7)**2/b8**2)";
const RATIONAL3: &str =
    "(b1 + b2*x + b3*x**2 + b4*x**3) / (1 + b5*x + b6*x**2 + b7*x**3)";

const SPECS: &[Spec] = &[
    Spec { name: "Gauss1", difficulty: "lower", expr: GAUSS, vars: &["x"] },
    Spec { name: "Gauss2", difficulty: "lower", expr: GAUSS, vars: &["x"] },
    Spec { name: "Gauss3", difficulty: "average", expr: GAUSS, vars: &["x"] },
    Spec { name: "Hahn1", difficulty: "average", expr: RATIONAL3, vars: &["x"] },
    Spec {
        name: "ENSO",
        difficulty: "average",
        expr: "b1 + b2*cos(2*pi*x/12) + b3*sin(2*pi*x/12) + b5*cos(2*pi*x/b4) + b6*sin(2*pi*x/b4) + b8*cos(2*pi*x/b7) + b9*sin(2*pi*x/b7)",
        vars: &["x"],
    },
    Spec { name: "Bennett5", difficulty: "higher", expr: "b1*(b2 + x)**(-1/b3)", vars: &["x"] },
];

// ------------------------------------------------------------- .dat parser
// Copied from nistprof.rs (nist.py parse_dat without regex).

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
// workload.py _exchanged_truth (Gauss1-3 only among the in-scope models).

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
    ref_loss: f64,
    target: f64,
    targets: Vec<Vec<f64>>,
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

fn load_all(dir: &Path, only: &[String]) -> Vec<Prob> {
    let mut out = Vec::new();
    for spec in SPECS {
        if !only.is_empty() && !only.iter().any(|f| spec.name.contains(f.as_str())) {
            continue;
        }
        let path = dir.join(format!("{}.dat", spec.name));
        if !path.exists() {
            eprintln!("niststruct: missing data file {}", path.display());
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

/// Mean-SSE loss of `theta` on `p` through a freshly bound problem.
fn loss_at(p: &Prob, theta: &[f64]) -> f64 {
    let mut prob = Problem::new(&p.model, p.cols.clone(), p.y.clone(), None)
        .unwrap_or_else(|e| panic!("{}: bind: {e}", p.name));
    let mut buf = vec![0.0; prob.m];
    let sse = prob.residual(theta, &mut buf);
    prob.loss(sse)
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

fn opts_for(budget_ms: f64) -> FitOptions {
    // spectral_init/linear_init stay at their defaults (None/false):
    // the base arm must be the plain official-start fit even in this
    // --features spectralinit build.
    FitOptions { budget_ms, ..Default::default() }
}

fn run_med(p: &Prob, p0: &[f64], budget_ms: f64, reps: usize) -> Rec {
    let opts = opts_for(budget_ms);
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

fn rescue_tag(base: &Rec, r: &Rec) -> &'static str {
    if !base.gate && r.gate {
        " RESCUE"
    } else if base.gate && !r.gate {
        " LOSES-GATE"
    } else {
        ""
    }
}

// ------------------------------------------------------------ small LS
// Column-scaled normal equations (Gaussian elimination, partial pivot).
// Solves min sum_i w_i (sum_j cols[j][i] sol_j - b_i)^2 (w=None -> all 1).
// The estimator sizes here (n <= 7, m <= 250) make this ~microseconds,
// vs an SVD per solve; column scaling keeps the correlation-matrix
// pivots O(1) so the 1e-12 pivot floor is scale-free.

fn ls_normal(cols: &[&[f64]], b: &[f64], w: Option<&[f64]>) -> Option<Vec<f64>> {
    let m = b.len();
    let n = cols.len();
    if n == 0 || m < n {
        return None;
    }
    let wi = |i: usize| w.map_or(1.0, |w| w[i]);
    let mut scale = vec![0.0f64; n];
    for j in 0..n {
        let mut s = 0.0f64;
        for i in 0..m {
            let v = cols[j][i];
            s += wi(i) * v * v;
        }
        if !(s > 0.0) || !s.is_finite() {
            return None;
        }
        scale[j] = s.sqrt();
    }
    // Correlation Gram + rhs.
    let mut g = vec![vec![0.0f64; n + 1]; n];
    for j in 0..n {
        for k in j..n {
            let mut s = 0.0f64;
            for i in 0..m {
                s += wi(i) * cols[j][i] * cols[k][i];
            }
            let v = s / (scale[j] * scale[k]);
            g[j][k] = v;
            g[k][j] = v;
        }
        let mut s = 0.0f64;
        for i in 0..m {
            s += wi(i) * cols[j][i] * b[i];
        }
        g[j][n] = s / scale[j];
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&a, &b| g[a][col].abs().partial_cmp(&g[b][col].abs()).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        if !(g[piv][col].abs() > 1e-12) {
            return None;
        }
        g.swap(col, piv);
        let d = g[col][col];
        for r in (col + 1)..n {
            let f = g[r][col] / d;
            if f != 0.0 {
                for c in col..=n {
                    let v = g[col][c];
                    g[r][c] -= f * v;
                }
            }
        }
    }
    let mut z = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = g[i][n];
        for j in (i + 1)..n {
            s -= g[i][j] * z[j];
        }
        z[i] = s / g[i][i];
    }
    let out: Vec<f64> = z.iter().zip(&scale).map(|(zi, si)| zi / si).collect();
    if out.iter().all(|v| v.is_finite()) {
        Some(out)
    } else {
        None
    }
}

/// Time an estimator by repetition (deterministic: every run identical):
/// at least 3 runs and >= ~2 ms total (capped), returns (result, avg ms).
fn timed_est<F: Fn() -> Option<Vec<f64>>>(f: F) -> (Option<Vec<f64>>, f64) {
    let t0 = Instant::now();
    let mut runs = 0usize;
    loop {
        let res = f();
        runs += 1;
        let el = t0.elapsed().as_secs_f64() * 1e3;
        if (runs >= 3 && el >= 2.0) || runs >= 50 {
            return (res, el / runs as f64);
        }
    }
}

// ------------------------------------------------------------ Gauss1-3
// peakinit est_gaussian generalised: exp background + 2 gaussians.

fn est_gauss(x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    let m = x.len();
    if m < 20 {
        return None;
    }
    let xmin = x.iter().cloned().fold(f64::INFINITY, f64::min);
    let xmax = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = xmax - xmin;
    let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !(span > 0.0) || !(ymax > ymin) {
        return None;
    }
    // 5-point moving average (window clamped at the edges).
    let ys: Vec<f64> = (0..m)
        .map(|i| {
            let lo = i.saturating_sub(2);
            let hi = (i + 3).min(m);
            y[lo..hi].iter().sum::<f64>() / (hi - lo) as f64
        })
        .collect();
    // Interior local maxima (no edge/background shoulder at index 0),
    // greedy by smoothed height with min separation 0.08*span.
    let mut cand: Vec<usize> = (2..m - 2)
        .filter(|&i| {
            ys[i] >= ys[i - 1] && ys[i] >= ys[i + 1] && ys[i] >= ys[i - 2] && ys[i] >= ys[i + 2]
        })
        .collect();
    cand.sort_by(|&a, &b| ys[b].partial_cmp(&ys[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut peaks: Vec<usize> = Vec::new();
    for &idx in &cand {
        if peaks.iter().all(|&pk| (x[idx] - x[pk]).abs() > 0.08 * span) {
            peaks.push(idx);
            if peaks.len() == 2 {
                break;
            }
        }
    }
    if peaks.len() < 2 {
        return None;
    }
    peaks.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut centres: Vec<f64> = peaks.iter().map(|&i| x[i]).collect();
    let mut widths = vec![0.08 * span, 0.08 * span];
    let mut amps: Vec<f64> = peaks.iter().map(|&i| ys[i] - ymin).collect();
    let mut bg_amp = ymax;
    let mut bg_rate = 0.01f64;
    let ones_all = vec![1.0f64; m];

    for _round in 0..2 {
        // Background: log(y) linear LS on points far from both peaks.
        let far: Vec<usize> = (0..m)
            .filter(|&i| {
                y[i] > 0.0
                    && (0..2).all(|j| (x[i] - centres[j]).abs() > 2.0 * widths[j])
            })
            .collect();
        if far.len() >= 8 {
            let fx: Vec<f64> = far.iter().map(|&i| x[i]).collect();
            let fly: Vec<f64> = far.iter().map(|&i| y[i].ln()).collect();
            let fones = vec![1.0f64; far.len()];
            if let Some(sol) = ls_normal(&[&fones, &fx], &fly, None) {
                if sol[1] < 0.0 && sol[0].is_finite() {
                    bg_amp = sol[0].exp();
                    bg_rate = -sol[1];
                }
            }
        }
        // Basis columns for the current background/peaks.
        let bgcol: Vec<f64> = x.iter().map(|&xi| (-bg_rate * xi).exp()).collect();
        let mut gcols: Vec<Vec<f64>> = (0..2)
            .map(|j| {
                x.iter()
                    .map(|&xi| (-((xi - centres[j]) / widths[j]).powi(2)).exp())
                    .collect()
            })
            .collect();
        // Per-peak weighted log-quadratic LS on the residual.
        for j in 0..2 {
            let other = 1 - j;
            let resid: Vec<f64> = (0..m)
                .map(|i| y[i] - bg_amp * bgcol[i] - amps[other] * gcols[other][i])
                .collect();
            let inwin: Vec<usize> = (0..m)
                .filter(|&i| (x[i] - centres[j]).abs() < 2.0 * widths[j])
                .collect();
            let rmax = inwin.iter().map(|&i| resid[i]).fold(f64::NEG_INFINITY, f64::max);
            if !(rmax > 0.0) {
                continue;
            }
            let sel: Vec<usize> = inwin
                .iter()
                .copied()
                .filter(|&i| resid[i] > 0.08 * rmax && resid[i] > 0.0)
                .collect();
            if sel.len() < 6 {
                continue;
            }
            let sx2: Vec<f64> = sel.iter().map(|&i| x[i] * x[i]).collect();
            let sx: Vec<f64> = sel.iter().map(|&i| x[i]).collect();
            let sly: Vec<f64> = sel.iter().map(|&i| resid[i].ln()).collect();
            let sw: Vec<f64> = sel.iter().map(|&i| resid[i] * resid[i]).collect();
            let sones = vec![1.0f64; sel.len()];
            let Some(sol) = ls_normal(&[&sx2, &sx, &sones], &sly, Some(&sw)) else {
                continue;
            };
            if sol[0] >= -1e-12 {
                continue;
            }
            let b = -sol[0];
            let w = 1.0 / b.sqrt();
            let c = sol[1] / (2.0 * b);
            let a = (sol[2] + c * c / (w * w)).exp();
            if c.is_finite() && a.is_finite() && w > 0.0 && w <= span {
                centres[j] = c;
                widths[j] = w;
                amps[j] = a;
            }
        }
        // Keep peaks ordered by centre (certified Gauss ordering).
        if centres[0] > centres[1] {
            centres.swap(0, 1);
            widths.swap(0, 1);
            amps.swap(0, 1);
        }
        // Linear refit of all amplitudes given (bg_rate, centres, widths).
        let bgcol: Vec<f64> = x.iter().map(|&xi| (-bg_rate * xi).exp()).collect();
        gcols = (0..2)
            .map(|j| {
                x.iter()
                    .map(|&xi| (-((xi - centres[j]) / widths[j]).powi(2)).exp())
                    .collect()
            })
            .collect();
        let Some(sol) = ls_normal(&[&bgcol, &gcols[0], &gcols[1]], y, None) else {
            return None;
        };
        bg_amp = sol[0];
        amps[0] = sol[1];
        amps[1] = sol[2];
    }
    let _ = ones_all;
    let out = vec![
        bg_amp, bg_rate, amps[0], centres[0], widths[0], amps[1], centres[1], widths[1],
    ];
    if out.iter().all(|v| v.is_finite()) && widths[0] > 0.0 && widths[1] > 0.0 && bg_rate > 0.0 {
        Some(out)
    } else {
        None
    }
}

// ------------------------------------------------------------ Hahn1
// Equation-error linearisation + Sanathanan-Koerner reweighting.

fn est_hahn(x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    let m = x.len();
    if m < 16 {
        return None;
    }
    let s = x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if !(s > 0.0) {
        return None;
    }
    let u: Vec<f64> = x.iter().map(|&xi| xi / s).collect();
    let u2: Vec<f64> = u.iter().map(|&v| v * v).collect();
    let u3: Vec<f64> = u2.iter().zip(&u).map(|(&a, &b)| a * b).collect();
    let ones = vec![1.0f64; m];
    let uy: Vec<f64> = u.iter().zip(y).map(|(&a, &b)| -a * b).collect();
    let u2y: Vec<f64> = u2.iter().zip(y).map(|(&a, &b)| -a * b).collect();
    let u3y: Vec<f64> = u3.iter().zip(y).map(|(&a, &b)| -a * b).collect();
    let cols: [&[f64]; 7] = [&ones, &u, &u2, &u3, &uy, &u2y, &u3y];
    // Direct equation-error solve, then 3 SK reweightings.
    let mut a = ls_normal(&cols, y, None)?;
    for _ in 0..3 {
        let mut w = vec![0.0f64; m];
        for i in 0..m {
            let den = 1.0 + a[4] * u[i] + a[5] * u2[i] + a[6] * u3[i];
            if !den.is_finite() {
                return None;
            }
            let r = 1.0 / den.abs().max(1e-9);
            w[i] = r * r;
        }
        a = ls_normal(&cols, y, Some(&w))?;
    }
    // Reject if the denominator is (near-)zero on a sample.
    for i in 0..m {
        let den = 1.0 + a[4] * u[i] + a[5] * u2[i] + a[6] * u3[i];
        if !den.is_finite() || den.abs() < 1e-12 {
            return None;
        }
    }
    let out = vec![
        a[0],
        a[1] / s,
        a[2] / (s * s),
        a[3] / (s * s * s),
        a[4] / s,
        a[5] / (s * s),
        a[6] / (s * s * s),
    ];
    if out.iter().all(|v| v.is_finite()) {
        Some(out)
    } else {
        None
    }
}

// ------------------------------------------------------------ Bennett5
// log-quadratic shift estimate + exact log-log LS.

fn est_bennett(x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    let m = x.len();
    if m < 12 {
        return None;
    }
    if !y.iter().all(|&v| v.is_finite() && v != 0.0) {
        return None;
    }
    let all_pos = y.iter().all(|&v| v > 0.0);
    let all_neg = y.iter().all(|&v| v < 0.0);
    if !all_pos && !all_neg {
        return None; // (b2+x)^(-1/b3) > 0 forces b1 to carry y's sign
    }
    let sign = if all_neg { -1.0 } else { 1.0 };
    let ly: Vec<f64> = y.iter().map(|v| v.abs().ln()).collect();
    let xmean = x.iter().sum::<f64>() / m as f64;
    let t: Vec<f64> = x.iter().map(|&xi| xi - xmean).collect();
    let t2: Vec<f64> = t.iter().map(|&v| v * v).collect();
    let ones = vec![1.0f64; m];
    let sol = ls_normal(&[&ones, &t, &t2], &ly, None)?;
    let (beta, gamma) = (sol[1], sol[2]);
    // d/dx log|y| = -k/(b2+x): beta<0, 2 gamma = k/(b2+xmean)^2 > 0.
    if !(beta < 0.0) || !(gamma > 0.0) {
        return None;
    }
    let big_s = -beta / (2.0 * gamma); // b2 + xmean
    let b2 = big_s - xmean;
    if !b2.is_finite() || x.iter().any(|&xi| b2 + xi <= 0.0) {
        return None;
    }
    let lx: Vec<f64> = x.iter().map(|&xi| (b2 + xi).ln()).collect();
    let sol2 = ls_normal(&[&ones, &lx], &ly, None)?;
    let (intercept, slope) = (sol2[0], sol2[1]);
    if !(slope < 0.0) {
        return None;
    }
    let out = vec![sign * intercept.exp(), b2, -1.0 / slope];
    if out.iter().all(|v| v.is_finite()) {
        Some(out)
    } else {
        None
    }
}

// ------------------------------------------------------------ ENSO
// Constant-aware ESPRIT v2 copied from src/spectral.rs (solve_ls,
// uniform_step, esprit_v1 core, ls_sin_cos_const, demean_iterate,
// esprit_frequencies scoring), with the plausible-frequency window
// widened to [0.05, 0.65] (ENSO periods; src window [0.2, 4*pi+0.5]
// and fill grid [0.5, 4*pi] would reject the free components).

const ENSO_W_LO: f64 = 0.05;
const ENSO_W_HI: f64 = 0.65;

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

fn fill_freqs_wide(have: &[f64], k: usize) -> Vec<f64> {
    let mut out = have.to_vec();
    let cand: Vec<f64> = (0..40)
        .map(|i| ENSO_W_LO + (ENSO_W_HI - ENSO_W_LO) * i as f64 / 39.0)
        .collect();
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

/// esprit_v1 core (src/spectral.rs:287-348), window widened.
fn esprit_v1_wide(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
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
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && (ENSO_W_LO..ENSO_W_HI).contains(&f) {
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
    let mut freqs = fill_freqs_wide(&freqs, k);
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(freqs)
}

/// ls_sin_cos_const (src/spectral.rs:355-377).
fn ls_sin_cos_const(x: &[f64], y: &[f64], freqs: &[f64]) -> (f64, f64) {
    let m = x.len();
    let ncol = 2 * freqs.len() + 1;
    let mut a = DMatrix::<f64>::zeros(m, ncol.max(1));
    for (j, &w) in freqs.iter().enumerate() {
        for i in 0..m {
            a[(i, 2 * j)] = (w * x[i]).sin();
            a[(i, 2 * j + 1)] = (w * x[i]).cos();
        }
    }
    for i in 0..m {
        a[(i, ncol - 1)] = 1.0;
    }
    let sol = solve_ls(&a, y);
    let sse: f64 = (0..m)
        .map(|i| {
            let fit: f64 = (0..ncol).map(|j| a[(i, j)] * sol[j]).sum();
            let r = y[i] - fit;
            r * r
        })
        .sum();
    (sol[ncol - 1], sse / m as f64)
}

/// demean_iterate (src/spectral.rs:384-394), calling the wide v1 core.
fn demean_iterate_wide(x: &[f64], y: &[f64], k: usize, mut f: Vec<f64>) -> Vec<f64> {
    for _ in 0..2 {
        let d = ls_sin_cos_const(x, y, &f).0;
        let yd: Vec<f64> = y.iter().map(|v| v - d).collect();
        match esprit_v1_wide(x, &yd, k) {
            Some(f2) => f = f2,
            None => break,
        }
    }
    f
}

/// Constant-aware ESPRIT v2 (src/spectral.rs:421-459, k>=2 path),
/// window widened. Early exit copied (v1 residual <= 1e-14 * scale).
fn esprit_v2_wide(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    uniform_step(x, y, k)?;
    let mut best: Option<(f64, Vec<f64>)> = None;
    let consider = |cand: Option<Vec<f64>>, best: &mut Option<(f64, Vec<f64>)>| {
        if let Some(f) = cand {
            let (_, mse) = ls_sin_cos_const(x, y, &f);
            let better = match best {
                None => true,
                Some((bm, _)) => mse < *bm,
            };
            if better {
                *best = Some((mse, f));
            }
        }
    };
    let v1 = esprit_v1_wide(x, y, k);
    if let Some(f) = &v1 {
        let (_, mse) = ls_sin_cos_const(x, y, f);
        let scale = y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64;
        if mse <= 1e-14 * scale {
            return Some(f.clone());
        }
    }
    consider(v1, &mut best);
    let yd: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
    let d = esprit_v1_wide(&x[..x.len() - 1], &yd, k);
    if let Some(df) = &d {
        let dr = demean_iterate_wide(x, y, k, df.clone());
        consider(Some(dr), &mut best);
    }
    consider(d, &mut best);
    best.map(|(_, f)| f)
}

fn est_enso(x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    let freqs = esprit_v2_wide(x, y, 3)?;
    let annual = 2.0 * std::f64::consts::PI / 12.0;
    // Drop the component nearest the fixed annual frequency.
    let mut rest = freqs.clone();
    let drop = rest
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - annual).abs().partial_cmp(&(b.1 - annual).abs()).unwrap())
        .map(|(i, _)| i)?;
    rest.remove(drop);
    if rest.len() != 2 {
        return None;
    }
    rest.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // rest[0] (smaller w, larger period) -> b4; rest[1] -> b7.
    let (w1, w2) = (rest[0], rest[1]);
    let period1 = 2.0 * std::f64::consts::PI / w1;
    let period2 = 2.0 * std::f64::consts::PI / w2;
    // Linear amps given the periods: [1, cos/sin(annual), cos/sin(w1), cos/sin(w2)].
    let m = x.len();
    let mut a = DMatrix::<f64>::zeros(m, 7);
    for i in 0..m {
        a[(i, 0)] = 1.0;
        a[(i, 1)] = (annual * x[i]).cos();
        a[(i, 2)] = (annual * x[i]).sin();
        a[(i, 3)] = (w1 * x[i]).cos();
        a[(i, 4)] = (w1 * x[i]).sin();
        a[(i, 5)] = (w2 * x[i]).cos();
        a[(i, 6)] = (w2 * x[i]).sin();
    }
    let sol = solve_ls(&a, y);
    // Param order b1..b9 (b4, b7 are the periods at indices 3, 6).
    let out = vec![
        sol[0], sol[1], sol[2], period1, sol[3], sol[4], period2, sol[5], sol[6],
    ];
    if out.iter().all(|v| v.is_finite()) && period1 > 0.0 && period2 > 0.0 {
        Some(out)
    } else {
        None
    }
}

// ------------------------------------------------------------ estimator dispatch

fn structural_start(p: &Prob) -> (Option<Vec<f64>>, f64, &'static str) {
    let x = &p.cols[0];
    match p.name {
        "Gauss1" | "Gauss2" | "Gauss3" => {
            let (r, ms) = timed_est(|| est_gauss(x, &p.y));
            (r, ms, "gauss2peak: exp-bg log-LS + per-peak log-quad (peakinit) x2 rounds")
        }
        "Hahn1" => {
            let (r, ms) = timed_est(|| est_hahn(x, &p.y));
            (r, ms, "rational: scaled equation-error LS + 3 SK reweights")
        }
        "ENSO" => {
            let (r, ms) = timed_est(|| est_enso(x, &p.y));
            (r, ms, "ENSO: constant-aware ESPRIT v2 (copied, window [0.05,0.65]) + amp LS")
        }
        "Bennett5" => {
            let (r, ms) = timed_est(|| est_bennett(x, &p.y));
            (r, ms, "Bennett5: log-quad shift + exact log-log LS")
        }
        _ => (None, 0.0, "n/a"),
    }
}

// -------------------------------------------------------------------- main

fn find_data_dir() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(d) = std::env::var("NISTSTRUCT_DIR") {
        cands.push(PathBuf::from(d));
    }
    if let Ok(d) = std::env::var("NISTPROF_DIR") {
        cands.push(PathBuf::from(d));
    }
    cands.push(PathBuf::from("data/external/nist"));
    cands.push(PathBuf::from(
        "/private/var/folders/pn/rh6kmyjd59lbstgq8p4xbpfw0000gp/T/opencode/nistdata",
    ));
    cands.into_iter().find(|d| d.join("Gauss1.dat").exists())
}

fn main() {
    let reps: usize = std::env::var("NISTSTRUCT_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let budget_ms: f64 = std::env::var("NISTSTRUCT_BUDGET_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(25.0);
    let only: Vec<String> = std::env::var("NISTSTRUCT_ONLY")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();

    println!("== niststruct: NIST structural starts (slowest-6 x 2 starts, 25 ms) ==");
    println!("build: spectralinit={} (driver spectral_init/linear_init left at defaults; estimators copied into bin)",
        cfg!(feature = "spectralinit"));
    println!("reps={reps} budget={budget_ms}ms");
    println!("CLASS (2x criterion): Gauss1-3,Hahn1,ENSO,Bennett5 x {{start1,start2}} = 12 records;");
    println!("  PASS iff class-total median-wall base/struct >= 2.0 AND struct gates >= base gates.");
    println!("  Lanczos excluded (already kind-routed, 2.70x). Struct wall includes estimator ms.\n");

    let Some(dir) = find_data_dir() else {
        eprintln!(
            "niststruct: BLOCKER: NIST .dat files not found. Looked in $NISTSTRUCT_DIR, \
             $NISTPROF_DIR, data/external/nist. Restore with:\n\
             \x20 uv run --no-sync python -m bench.prepare nist\n\
             or set NISTSTRUCT_DIR=<dir containing the .dat files>."
        );
        std::process::exit(2);
    };
    let probs = load_all(&dir, &only);
    println!("data dir: {} ({} problems loaded)\n", dir.display(), probs.len());
    if probs.is_empty() {
        println!("no problems matched NISTSTRUCT_ONLY filter");
        return;
    }

    // Warmup: one untimed fit per model.
    for p in &probs {
        let _ = run_med(p, &p.start1, budget_ms, 1);
    }

    // Per-record accumulators for the pooled verdict.
    let mut tot_base = 0.0f64;
    let mut tot_struct = 0.0f64;
    let mut tot_guarded = 0.0f64;
    let mut gates_base = 0usize;
    let mut gates_struct = 0usize;
    let mut gates_guarded = 0usize;
    let mut ratios: Vec<f64> = Vec::new();
    let mut rescues: Vec<String> = Vec::new();
    let mut losses_gate: Vec<String> = Vec::new();
    let mut per_problem: Vec<(String, f64, usize, usize)> = Vec::new();

    for p in &probs {
        println!(
            "-- {} [{}] m={} p={} route={} lin={:?} nonlin={:?} ref={:.6e} target={:.6e} rss_rust/cert={:.6}",
            p.name,
            p.difficulty,
            p.m,
            p.p,
            route(p),
            p.lin,
            p.nonlin,
            p.ref_loss,
            p.target,
            if p.certified_rss > 0.0 { p.ref_loss * p.m as f64 / p.certified_rss } else { f64::NAN },
        );
        println!("   expr={}", p.expr);
        println!("   certified={:?}", p.certified);

        // Structural start (data-only; identical for both official starts).
        let (struct_p0, est_ms, est_label) = structural_start(p);
        let struct_ok = struct_p0.is_some();
        let loss_s1 = loss_at(p, &p.start1);
        let loss_s2 = loss_at(p, &p.start2);
        match &struct_p0 {
            Some(q) => {
                let lq = loss_at(p, q);
                let pq = param_err(q, &p.targets);
                println!(
                    "   estimator: {est_label} | est {:.4}ms | p_struct={q:?}",
                    est_ms
                );
                println!(
                    "   loss_init: start1 {:.6e} start2 {:.6e} struct {:.6e} cert(ref) {:.6e} | struct perr(vs cert+equiv) {:.3e}",
                    loss_s1, loss_s2, lq, p.ref_loss, pq
                );
            }
            None => {
                println!(
                    "   estimator: {est_label} | est {:.4}ms | FAILED (None) -> struct arm falls back to official start (cost still charged)",
                    est_ms
                );
                println!(
                    "   loss_init: start1 {:.6e} start2 {:.6e} cert(ref) {:.6e}",
                    loss_s1, loss_s2, p.ref_loss
                );
            }
        }

        let mut pb = 0.0f64;
        let mut ps = 0.0f64;
        let mut gb = 0usize;
        let mut gs = 0usize;
        for (si, start, loss_init_base) in [
            ("start1", &p.start1, loss_s1),
            ("start2", &p.start2, loss_s2),
        ] {
            let base = run_med(p, start, budget_ms, reps);
            println!("   base    {si}: {}", fmt_rec(p, &base));

            let sp0: Vec<f64> = struct_p0.clone().unwrap_or_else(|| start.clone());
            let loss_init_struct = if struct_ok {
                loss_at(p, &sp0)
            } else {
                loss_init_base
            };
            let mut srec = run_med(p, &sp0, budget_ms, reps);
            srec.wall += est_ms; // estimator charged, driver t0 semantics
            let ratio = base.wall / srec.wall.max(1e-9);
            println!(
                "   struct  {si}: {} | speedup {:.2}x{} | est {:.4}ms{}",
                fmt_rec(p, &srec),
                ratio,
                rescue_tag(&base, &srec),
                est_ms,
                if struct_ok { "" } else { " (fallback=start)" },
            );
            if !base.gate && srec.gate {
                rescues.push(format!("{}/{si}", p.name));
            }
            if base.gate && !srec.gate {
                losses_gate.push(format!("{}/{si}", p.name));
            }

            // Guarded arm (median-composed): accept struct only when its
            // initial loss beats the official start's; estimator charged
            // either way (base wall + est when rejected).
            let (g_wall, g_gate) = if struct_ok && loss_init_struct < loss_init_base {
                (srec.wall, srec.gate)
            } else {
                (base.wall + est_ms, base.gate)
            };
            tot_guarded += g_wall;
            if g_gate {
                gates_guarded += 1;
            }

            tot_base += base.wall;
            tot_struct += srec.wall;
            ratios.push(ratio);
            pb += base.wall;
            ps += srec.wall;
            if base.gate { gb += 1; }
            if srec.gate { gs += 1; }
            if base.gate { gates_base += 1; }
            if srec.gate { gates_struct += 1; }
        }
        let pratio = pb / ps.max(1e-9);
        println!(
            "   => {} pooled(2 starts): base {:.3}ms struct {:.3}ms speedup {:.2}x gates {gb}->{} {}",
            p.name, pb, ps, pratio, gs,
            if pratio >= 2.0 { "[per-problem >=2x]" } else { "" },
        );
        per_problem.push((p.name.to_string(), pratio, gb, gs));
    }

    let nrec = ratios.len();
    let class_ratio = tot_base / tot_struct.max(1e-9);
    let guarded_ratio = tot_base / tot_guarded.max(1e-9);
    let med_ratio = median(&ratios);
    let pass = class_ratio >= 2.0 && gates_struct >= gates_base;
    println!("\n== POOLED (class = {} records) ==", nrec);
    println!(
        "class-total: base {:.3}ms struct {:.3}ms guarded {:.3}ms | ratio base/struct {:.3}x guarded {:.3}x",
        tot_base, tot_struct, tot_guarded, class_ratio, guarded_ratio
    );
    println!(
        "median per-record speedup {:.3}x | struct gates {}/{} base gates {}/{} guarded gates {}/{}",
        med_ratio, gates_struct, nrec, gates_base, nrec, gates_guarded, nrec
    );
    println!(
        "per-problem pooled ratios: {}",
        per_problem
            .iter()
            .map(|(n, r, gb, gs)| format!("{n} {r:.2}x (gates {gb}->{gs})"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "rescues (base N -> struct Y): [{}] | lost gates (base Y -> struct N): [{}]",
        rescues.join(", "),
        losses_gate.join(", ")
    );
    println!(
        "guarded arm: ratio {:.3}x gates {}/{} (accept struct iff loss_init(struct) < loss_init(start); est charged either way)",
        guarded_ratio, gates_guarded, nrec
    );
    if pass {
        println!("VERDICT vs 2x criterion: PASS (class-total {:.2}x >= 2.0, gates {} >= {})", class_ratio, gates_struct, gates_base);
    } else {
        println!(
            "VERDICT vs 2x criterion: NO (class-total {:.2}x {}, gates struct {} vs base {})",
            class_ratio,
            if class_ratio >= 2.0 { ">=2.0 but gates regress" } else { "< 2.0" },
            gates_struct,
            gates_base
        );
    }
    println!("DONE niststruct");
}
