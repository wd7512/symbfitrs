//! ENSO targeted profile-likelihood start (Round-3 follow-up; see
//! docs/plans/TRIG_APPROX_EXPLORATION.md Round 3 and the niststruct bin:
//! constant-aware ESPRIT v2 merged the two free frequencies on this noisy
//! data and cost 0.73 ms vs a 0.13 ms base fit).
//!
//! MODEL AUDIT (bench/suites/nist.py:73-74):
//!   ENSO: b1 + b2*cos(2*pi*x/12) + b3*sin(2*pi*x/12)
//!         + b5*cos(2*pi*x/b4) + b6*sin(2*pi*x/b4)
//!         + b8*cos(2*pi*x/b7) + b9*sin(2*pi*x/b7)
//! 9 params, m=168, x = 1,2,...,168 (uniform step 1). Only b4/b7 are
//! nonlinear; given the two free angular frequencies (w4=2*pi/b4,
//! w7=2*pi/b7) the other 7 parameters (constant, fixed annual pair, two
//! free pairs) are linear. Certified b4=44.311, b7=26.888 months
//! (w4=0.14180, w7=0.23368; annual w=0.52360). No ordering constraint in
//! the model and no gate-equivalent permutations for ENSO, so assignment
//! is sorted: smaller w (larger period) -> b4, larger w -> b7, matching
//! the certified/official ordering.
//!
//! ESTIMATOR (profile likelihood over (w4,w7), sorted w_lo<w_hi):
//! * Coarse 2-D grid: 24 frequencies on [0.05,0.65] (step 0.02609), pairs
//!   i<j only (sorted assignment removes the symmetric half): 276 pairs.
//! * Coordinate golden-section refinement, 2 rounds: round 1 bracket
//!   +-1 grid step, 14 iterations/coordinate; round 2 bracket +-0.25 step,
//!   10 iterations/coordinate (52 profile evaluations). Brackets are
//!   clipped to [0.05,0.65] and keep w_lo+0.004 <= w_hi. Coordinate
//!   sweeps contract the coupled (w_lo,w_hi) error by only ~0.09/round
//!   here (measured: dw~3.5e-5 remains after 2 rounds, period rel err
//!   ~2.5e-4), so a joint finite-difference Newton polish follows: 3
//!   iterations (fd steps 1e-3/3e-4/1e-4, 3x3 pair grids = 27 solves,
//!   18 new-frequency projections), accepted only if the final profile
//!   SSE beats the pre-Newton point. Measured in-bin below.
//! Total profile solves: 276 + 52 + 27 + final(s) ~= 357, BUT each solve is
//! NOT O(m k^2). Two exact reductions make it O(1) Gram + one 4x4 solve:
//!   (1) Fixed block eliminated once: [1, cos(ann*x), sin(ann*x)] Gram
//!       F (3x3), its inverse, F^{-1}*rhs_f and the fixed-only SSE are
//!       precomputed once. Per pair only the 4x4 Schur complement of the
//!       two free pairs is formed and Cholesky-solved.
//!   (2) Uniform x: candidate Gram blocks are closed-form geometric sums
//!       C(w)=sum cos(w*x_i), S(w)=sum sin(w*x_i) via
//!       sin(m*w*h/2)/sin(w*h/2) * (cos,sin)(w*x_mid). Self/cross/fixed
//!       blocks are linear combos of C,S at w, 2w, w+-ann, w1+-w2.
//!       The only O(m) work per NEW frequency is the y-projection
//!       (yc,ys) = sum y*(cos,sin)(w*x), computed by a rotation
//!       recurrence (4 interleaved lanes, stride angle 4*w*h, exact
//!       sin_cos seeds). Grid frequencies pay it 24 times; golden trials
//!       pay it once each (52 times). Verified in-bin: final profile SSE
//!       is cross-checked against loss_at(p0)*m through the real model.
//! Final amplitudes come from the Schur solve (theta_f =
//! F^{-1}(rhs_f - B*theta_c)); periods are 2*pi/w.
//! If x is not a finite arithmetic progression the estimator returns
//! None and the A/B falls back to the official start (ENSO x is uniform).
//! Estimator wall is charged per fit (repetition-averaged, niststruct
//! timed_est semantics) exactly like a driver-side structural start.
//!
//! PROTOCOL: 25 ms budget, ENSOSTRUCT_REPS reps (default 10) per official
//! start, median-wall record. Gate replicates the NIST gate: loss <=
//! target (ref_py = loss_at(certified)/mean(y^2), slack 1e-8 relative)
//! AND param err <= 1e-4 vs certified (no permutations for ENSO).
//! An oracle arm (certified params as p0) is run once for the ceiling:
//! the best any estimator could do at zero cost.
//!
//! 2X CRITERION (defined here): class = ENSO x {start1,start2} (2 records
//! at 25 ms). PASS iff pooled median-wall ratio (base/profile, estimator
//! charged) >= 2.0 AND profile gate count >= base gate count. The
//! zero-cost ceiling is base_pooled / (2 * oracle_fit_wall).
//!
//! Run:
//!   cargo run --release --offline --features spectralinit \
//!     --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin ensostruct
//! Env: ENSOSTRUCT_REPS, ENSOSTRUCT_BUDGET_MS,
//!      ENSOSTRUCT_DIR / NISTSTRUCT_DIR / NISTPROF_DIR.
//! Data: data/external/nist (uv run --no-sync python -m bench.prepare nist).

#![allow(dead_code)]

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::time::Instant;

use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

// ------------------------------------------------------------------ model
// bench/suites/nist.py MODELS["ENSO"] (nist.py:73-74), verbatim.

const ENSO_EXPR: &str =
    "b1 + b2*cos(2*pi*x/12) + b3*sin(2*pi*x/12) + b5*cos(2*pi*x/b4) + b6*sin(2*pi*x/b4) + b8*cos(2*pi*x/b7) + b9*sin(2*pi*x/b7)";

const W_LO: f64 = 0.05;
const W_HI: f64 = 0.65;
const NG: usize = 24;
const MIN_SEP: f64 = 0.004;

// ------------------------------------------------------------- .dat parser
// Copied from nistprof.rs / niststruct.rs (nist.py parse_dat without regex).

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
    certified_rss: f64,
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
        certified_rss: rss.unwrap_or_else(|| panic!("{name}: no certified RSS")),
    }
}

fn param_err(params: &[f64], certified: &[f64]) -> f64 {
    // ENSO has no gate-equivalent permutations (audit in niststruct.rs).
    if params.iter().any(|v| !v.is_finite()) || params.len() != certified.len() {
        return f64::INFINITY;
    }
    params
        .iter()
        .zip(certified.iter())
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0f64, f64::max)
}

// ----------------------------------------------------------------- problem

struct Prob {
    cols: Vec<Vec<f64>>,
    y: Vec<f64>,
    start1: Vec<f64>,
    start2: Vec<f64>,
    certified: Vec<f64>,
    certified_rss: f64,
    model: Model,
    ref_loss: f64,
    target: f64,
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

fn load_enso(dir: &Path) -> Prob {
    let path = dir.join("ENSO.dat");
    let raw = parse_dat(&path, "ENSO");
    assert_eq!(raw.variables, ["x"], "ENSO: variables differ from nist.py");
    let vars: Vec<String> = ["x"].iter().map(|s| s.to_string()).collect();
    let model = compile(ENSO_EXPR, &vars, Some(&raw.params))
        .unwrap_or_else(|e| panic!("ENSO: compile: {e}"));
    let (lin, nonlin, ref_loss) = {
        let mut prob = Problem::new(&model, raw.cols.clone(), raw.y.clone(), None)
            .unwrap_or_else(|e| panic!("ENSO: bind: {e}"));
        let mut buf = vec![0.0; prob.m];
        let sse = prob.residual(&raw.certified, &mut buf);
        (prob.lin.clone(), prob.nonlin.clone(), prob.loss(sse))
    };
    let m = raw.y.len();
    let denom = (raw.y.iter().map(|v| v * v).sum::<f64>() / m as f64).max(1e-12);
    let ref_py = ref_loss / denom;
    let slack = 1e-8 * ref_py.abs().max(1e-8);
    let target = (ref_py + slack) * denom;
    Prob {
        cols: raw.cols,
        y: raw.y,
        start1: raw.start1,
        start2: raw.start2,
        certified: raw.certified,
        certified_rss: raw.certified_rss,
        model,
        ref_loss,
        target,
        lin,
        nonlin,
        m,
        p: raw.params.len(),
    }
}

fn loss_at(p: &Prob, theta: &[f64]) -> f64 {
    let mut prob = Problem::new(&p.model, p.cols.clone(), p.y.clone(), None)
        .unwrap_or_else(|e| panic!("ENSO: bind: {e}"));
    let mut buf = vec![0.0; prob.m];
    let sse = prob.residual(theta, &mut buf);
    prob.loss(sse)
}

// -------------------------------------------------------------- fit timing
// run_med / median semantics copied from niststruct.rs.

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

fn run_med(p: &Prob, p0: &[f64], budget_ms: f64, reps: usize) -> Rec {
    // spectral_init/linear_init stay at defaults: base arm is the plain
    // official-start fit even in this --features spectralinit build.
    let opts = FitOptions { budget_ms, ..Default::default() };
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
            .unwrap_or_else(|e| panic!("ENSO fit: {e}"));
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    timed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let (_wall, r) = &timed[timed.len() / 2];
    let perr = param_err(&r.params, &p.certified);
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

/// Time an estimator by repetition (deterministic: identical every run):
/// at least 3 runs and >= ~2 ms total (capped at 50), returns (result, avg ms).
fn timed_est<F: Fn() -> Option<EstOut>>(f: F) -> (Option<EstOut>, f64) {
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

// ------------------------------------------------- profile-likelihood start
// Closed-form Gram blocks for an arithmetic x-grid (see header).

/// (C(w), S(w)) = (sum cos(w*x_i), sum sin(w*x_i)) over x_i = x0 + i*h
/// via the geometric-sum identity with midpoint phase xmid.
fn cs_sum(w: f64, m: usize, h: f64, xmid: f64) -> (f64, f64) {
    if w == 0.0 {
        return (m as f64, 0.0);
    }
    let denom = (w * h * 0.5).sin();
    if denom.abs() < 1e-14 {
        // w*h near a multiple of 2*pi (never on the ENSO search window
        // except w=0, handled above): ratio limit is m.
        let (s, c) = (w * xmid).sin_cos();
        return (m as f64 * c, m as f64 * s);
    }
    let ratio = (w * h * m as f64 * 0.5).sin() / denom;
    let (s, c) = (w * xmid).sin_cos();
    (ratio * c, ratio * s)
}

/// (sum y*cos(w*x), sum y*sin(w*x)) by rotation recurrence over the
/// arithmetic grid. Four interleaved lanes (stride 4*h) keep four
/// independent rotation chains in flight, hiding the multiply latency
/// of the single-chain recurrence; each lane runs only m/4 rotations,
/// so drift from the exact initial sin_cos stays ~1e-14. The <4 tail
/// uses direct sin_cos.
fn y_proj(x: &[f64], y: &[f64], w: f64, h: f64) -> (f64, f64) {
    let m = x.len();
    let (sw, cw) = (4.0 * w * h).sin_cos();
    let mut c = [0.0f64; 4];
    let mut s = [0.0f64; 4];
    let mut yc = [0.0f64; 4];
    let mut ys = [0.0f64; 4];
    for r in 0..4 {
        if r < m {
            let (s0, c0) = (w * x[r]).sin_cos();
            s[r] = s0;
            c[r] = c0;
        }
    }
    let mut i = 0usize;
    while i + 4 <= m {
        for r in 0..4 {
            let idx = i + r;
            yc[r] += y[idx] * c[r];
            ys[r] += y[idx] * s[r];
            let cn = c[r] * cw - s[r] * sw;
            let sn = s[r] * cw + c[r] * sw;
            c[r] = cn;
            s[r] = sn;
        }
        i += 4;
    }
    let mut tc = yc[0] + yc[1] + yc[2] + yc[3];
    let mut ts = ys[0] + ys[1] + ys[2] + ys[3];
    while i < m {
        let (si, ci) = (w * x[i]).sin_cos();
        tc += y[i] * ci;
        ts += y[i] * si;
        i += 1;
    }
    (tc, ts)
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let scale = a.iter().flatten().map(|v| v.abs()).fold(0.0f64, f64::max);
    if !(scale > 0.0) || !scale.is_finite() {
        return None;
    }
    let mut g = [[0.0f64; 4]; 3];
    for i in 0..3 {
        g[i][..3].copy_from_slice(&a[i]);
        g[i][3] = b[i];
    }
    for col in 0..3 {
        let piv = (col..3)
            .max_by(|&r1, &r2| g[r1][col].abs().partial_cmp(&g[r2][col].abs()).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        if !(g[piv][col].abs() > 1e-12 * scale) {
            return None;
        }
        g.swap(col, piv);
        let d = g[col][col];
        for r in (col + 1)..3 {
            let f = g[r][col] / d;
            if f != 0.0 {
                for c in col..=3 {
                    let v = g[col][c];
                    g[r][c] -= f * v;
                }
            }
        }
    }
    let mut z = [0.0f64; 3];
    for i in (0..3).rev() {
        let mut s = g[i][3];
        for j in (i + 1)..3 {
            s -= g[i][j] * z[j];
        }
        z[i] = s / g[i][i];
    }
    if z.iter().all(|v| v.is_finite()) {
        Some(z)
    } else {
        None
    }
}

fn chol4_solve(a: [[f64; 4]; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    let scale = (0..4).map(|i| a[i][i].abs()).fold(0.0f64, f64::max);
    if !(scale > 0.0) || !scale.is_finite() {
        return None;
    }
    let mut l = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if !(s > 1e-12 * scale) {
                    return None;
                }
                l[i][j] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut z = [0.0f64; 4];
    for i in 0..4 {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * z[k];
        }
        z[i] = s / l[i][i];
    }
    let mut x = [0.0f64; 4];
    for i in (0..4).rev() {
        let mut s = z[i];
        for k in (i + 1)..4 {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// Per-frequency precomputations: fixed-block cross Gram B (3x2),
/// F^{-1}B, the 2x2 Schur self-block, and the adjusted rhs
/// q = (yc,ys) - B^T*theta0.
struct FInfo {
    w: f64,
    bmat: [[f64; 2]; 3],
    finv_b: [[f64; 2]; 3],
    self_schur: [[f64; 2]; 2],
    q: [f64; 2],
}

struct Profiler<'a> {
    x: &'a [f64],
    y: &'a [f64],
    m: usize,
    h: f64,
    xmid: f64,
    ann: f64,
    yy: f64,
    finv: [[f64; 3]; 3],
    theta0: [f64; 3], // F^{-1} rhs_f
    const_sse: f64,   // yy - rhs_f . theta0 (fixed-block-only SSE)
    solves: Cell<usize>,
}

impl<'a> Profiler<'a> {
    fn new(x: &'a [f64], y: &'a [f64]) -> Option<Profiler<'a>> {
        let m = y.len();
        if m < 16 || x.len() != m || !x.iter().chain(y).all(|v| v.is_finite()) {
            return None;
        }
        let h = x[1] - x[0];
        if !(h > 0.0) {
            return None;
        }
        for w in x.windows(2) {
            let d = w[1] - w[0];
            let tol = 1e-9 * h + 1e-12 * (1.0 + w[0].abs() + w[1].abs());
            if d <= 0.0 || (d - h).abs() > tol {
                return None; // closed-form sums need an arithmetic grid
            }
        }
        let xmid = x[0] + (m - 1) as f64 * h * 0.5;
        let ann = 2.0 * std::f64::consts::PI / 12.0;
        let yy: f64 = y.iter().map(|v| v * v).sum();
        let mf = m as f64;
        let (ca, sa) = cs_sum(ann, m, h, xmid);
        let (c2, s2) = cs_sum(2.0 * ann, m, h, xmid);
        // Fixed Gram F for [1, cos(ann*x), sin(ann*x)].
        let f = [
            [mf, ca, sa],
            [ca, 0.5 * (mf + c2), 0.5 * s2],
            [sa, 0.5 * s2, 0.5 * (mf - c2)],
        ];
        let (ya_c, ya_s) = y_proj(x, y, ann, h);
        let rhs_f = [y.iter().sum::<f64>(), ya_c, ya_s];
        let theta0 = solve3(f, rhs_f)?;
        let const_sse = yy
            - (rhs_f[0] * theta0[0] + rhs_f[1] * theta0[1] + rhs_f[2] * theta0[2]);
        // F^{-1} by solving against unit vectors.
        let mut finv = [[0.0f64; 3]; 3];
        for col in 0..3 {
            let mut e = [0.0f64; 3];
            e[col] = 1.0;
            let sol = solve3(f, e)?;
            for r in 0..3 {
                finv[r][col] = sol[r];
            }
        }
        Some(Profiler {
            x,
            y,
            m,
            h,
            xmid,
            ann,
            yy,
            finv,
            theta0,
            const_sse,
            solves: Cell::new(0),
        })
    }

    fn cs(&self, w: f64) -> (f64, f64) {
        cs_sum(w, self.m, self.h, self.xmid)
    }

    fn make_finfo(&self, w: f64) -> FInfo {
        let mf = self.m as f64;
        let (cw1, sw1) = self.cs(w);
        let (c2, s2) = self.cs(2.0 * w);
        let (cd, sd) = self.cs(w - self.ann);
        let (csu, ssu) = self.cs(w + self.ann);
        // B rows (fixed [1, ca, sa]) x cols [cos(w x), sin(w x)]:
        //   ca.cos = .5(C(w-ann)+C(w+ann)), ca.sin = .5(S(w+ann)+S(w-ann))
        //   sa.cos = .5(S(w+ann)-S(w-ann)), sa.sin = .5(C(w-ann)-C(w+ann))
        let bmat = [
            [cw1, sw1],
            [0.5 * (cd + csu), 0.5 * (ssu + sd)],
            [0.5 * (ssu - sd), 0.5 * (cd - csu)],
        ];
        let gself = [[0.5 * (mf + c2), 0.5 * s2], [0.5 * s2, 0.5 * (mf - c2)]];
        let (yc, ys) = y_proj(self.x, self.y, w, self.h);
        // finv_b = F^{-1} B; self_schur = Gself - B^T F^{-1} B;
        // q = (yc,ys) - B^T theta0.
        let mut finv_b = [[0.0f64; 2]; 3];
        for r in 0..3 {
            for c in 0..2 {
                finv_b[r][c] = self.finv[r][0] * bmat[0][c]
                    + self.finv[r][1] * bmat[1][c]
                    + self.finv[r][2] * bmat[2][c];
            }
        }
        let mut self_schur = [[0.0f64; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                let bt = bmat[0][i] * finv_b[0][j]
                    + bmat[1][i] * finv_b[1][j]
                    + bmat[2][i] * finv_b[2][j];
                self_schur[i][j] = gself[i][j] - bt;
            }
        }
        let q = [
            yc - (bmat[0][0] * self.theta0[0]
                + bmat[1][0] * self.theta0[1]
                + bmat[2][0] * self.theta0[2]),
            ys - (bmat[0][1] * self.theta0[0]
                + bmat[1][1] * self.theta0[1]
                + bmat[2][1] * self.theta0[2]),
        ];
        FInfo { w, bmat, finv_b, self_schur, q }
    }

    /// Profile SSE for the pair (f1,f2); optionally also returns the 7
    /// linear amplitudes [b1,b2,b3,b5,b6,b8,b9].
    fn sse_pair(&self, f1: &FInfo, f2: &FInfo, want_amps: bool) -> (f64, Option<[f64; 7]>) {
        self.solves.set(self.solves.get() + 1);
        let (cd, sd) = self.cs(f1.w - f2.w);
        let (csu, ssu) = self.cs(f1.w + f2.w);
        // G12 = [[cc, c1.s2],[s1.c2, ss]] with d=w1-w2, s=w1+w2:
        //   cc=.5(Cd+Cs), ss=.5(Cd-Cs)
        //   c1.s2=.5(Ss-Sd), s1.c2=.5(Ss+Sd)
        let g12 = [[0.5 * (cd + csu), 0.5 * (ssu - sd)], [0.5 * (ssu + sd), 0.5 * (cd - csu)]];
        let mut cross = [[0.0f64; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                let bt = f1.bmat[0][i] * f2.finv_b[0][j]
                    + f1.bmat[1][i] * f2.finv_b[1][j]
                    + f1.bmat[2][i] * f2.finv_b[2][j];
                cross[i][j] = g12[i][j] - bt;
            }
        }
        let a = [
            [f1.self_schur[0][0], f1.self_schur[0][1], cross[0][0], cross[0][1]],
            [f1.self_schur[1][0], f1.self_schur[1][1], cross[1][0], cross[1][1]],
            [cross[0][0], cross[1][0], f2.self_schur[0][0], f2.self_schur[0][1]],
            [cross[0][1], cross[1][1], f2.self_schur[1][0], f2.self_schur[1][1]],
        ];
        let q = [f1.q[0], f1.q[1], f2.q[0], f2.q[1]];
        let Some(z) = chol4_solve(a, q) else {
            return (f64::INFINITY, None);
        };
        let gain = q[0] * z[0] + q[1] * z[1] + q[2] * z[2] + q[3] * z[3];
        let sse_raw = self.const_sse - gain;
        if !sse_raw.is_finite() {
            return (f64::INFINITY, None);
        }
        let sse = if sse_raw < 0.0 {
            if sse_raw < -1e-9 * self.yy.max(1.0) {
                return (f64::INFINITY, None);
            }
            0.0
        } else {
            sse_raw
        };
        if !want_amps {
            return (sse, None);
        }
        // theta_f = theta0 - F^{-1}B1*z1 - F^{-1}B2*z2; theta_c = z.
        let mut amps = [0.0f64; 7];
        for r in 0..3 {
            amps[r] = self.theta0[r]
                - (f1.finv_b[r][0] * z[0] + f1.finv_b[r][1] * z[1])
                - (f2.finv_b[r][0] * z[2] + f2.finv_b[r][1] * z[3]);
        }
        amps[3] = z[0];
        amps[4] = z[1];
        amps[5] = z[2];
        amps[6] = z[3];
        if amps.iter().all(|v| v.is_finite()) {
            (sse, Some(amps))
        } else {
            (f64::INFINITY, None)
        }
    }

    fn eval_trial(&self, w: f64, other: &FInfo) -> (f64, FInfo) {
        let info = self.make_finfo(w);
        let (s, _) = self.sse_pair(&info, other, false);
        (s, info)
    }

    fn golden(&self, other: &FInfo, mut lo: f64, mut hi: f64, iters: usize) -> f64 {
        if !(hi > lo) {
            return lo;
        }
        let gr = (5.0f64.sqrt() - 1.0) / 2.0;
        let mut c = hi - gr * (hi - lo);
        let mut d = lo + gr * (hi - lo);
        let (mut fc, ci) = self.eval_trial(c, other);
        let (mut fd, di) = self.eval_trial(d, other);
        let mut cinfo = ci;
        let mut _dinfo = di;
        for _ in 0..iters {
            if fc < fd {
                hi = d;
                d = c;
                fd = fc;
                _dinfo = cinfo;
                c = hi - gr * (hi - lo);
                let (f, inf) = self.eval_trial(c, other);
                fc = f;
                cinfo = inf;
            } else {
                lo = c;
                c = d;
                fc = fd;
                cinfo = _dinfo;
                d = lo + gr * (hi - lo);
                let (f, inf) = self.eval_trial(d, other);
                fd = f;
                _dinfo = inf;
            }
        }
        let _ = (&cinfo, &_dinfo);
        0.5 * (lo + hi)
    }

    /// Joint Newton polish on the profile SSE by central finite
    /// differences (3 iterations, shrinking fd step). Coordinate golden
    /// sweeps leave coupled error (~0.09 contraction/round on ENSO);
    /// one Newton step removes most of it for 9 pair solves + 6 new
    /// frequency projections. Steps are clamped and rejected if the
    /// fd Hessian is not positive definite.
    fn newton_polish(&self, mut w1: f64, mut w2: f64) -> (f64, f64) {
        for &(hfd, clamp) in &[(1e-3f64, 0.01f64), (3e-4, 0.003), (1e-4, 0.001)] {
            if w1 - hfd < W_LO || w2 + hfd > W_HI || w2 - w1 < 2.0 * hfd + MIN_SEP {
                break;
            }
            let a1 = [
                self.make_finfo(w1 - hfd),
                self.make_finfo(w1),
                self.make_finfo(w1 + hfd),
            ];
            let a2 = [
                self.make_finfo(w2 - hfd),
                self.make_finfo(w2),
                self.make_finfo(w2 + hfd),
            ];
            let mut s = [[0.0f64; 3]; 3];
            let mut ok = true;
            for i in 0..3 {
                for j in 0..3 {
                    let (v, _) = self.sse_pair(&a1[i], &a2[j], false);
                    if !v.is_finite() {
                        ok = false;
                    }
                    s[i][j] = v;
                }
            }
            if !ok {
                break;
            }
            let g1 = (s[2][1] - s[0][1]) / (2.0 * hfd);
            let g2 = (s[1][2] - s[1][0]) / (2.0 * hfd);
            let h11 = (s[2][1] - 2.0 * s[1][1] + s[0][1]) / (hfd * hfd);
            let h22 = (s[1][2] - 2.0 * s[1][1] + s[1][0]) / (hfd * hfd);
            let h12 = (s[2][2] - s[2][0] - s[0][2] + s[0][0]) / (4.0 * hfd * hfd);
            let det = h11 * h22 - h12 * h12;
            if !(h11 > 0.0) || !(det > 0.0) || !det.is_finite() {
                break;
            }
            let step1 = -(h22 * g1 - h12 * g2) / det;
            let step2 = (h12 * g1 - h11 * g2) / det;
            if !step1.is_finite() || !step2.is_finite() {
                break;
            }
            let step1 = step1.clamp(-clamp, clamp);
            let step2 = step2.clamp(-clamp, clamp);
            w1 += step1;
            w2 += step2;
            if step1.abs() < 1e-10 && step2.abs() < 1e-10 {
                break;
            }
        }
        (w1, w2)
    }
}

struct EstOut {
    p0: Vec<f64>,
    w_lo: f64,
    w_hi: f64,
    profile_sse: f64,
    solves: usize,
}

fn est_enso_profile(x: &[f64], y: &[f64]) -> Option<EstOut> {
    let prof = Profiler::new(x, y)?;
    let step = (W_HI - W_LO) / (NG - 1) as f64;
    let grid: Vec<f64> = (0..NG).map(|i| W_LO + step * i as f64).collect();
    let infos: Vec<FInfo> = grid.iter().map(|&w| prof.make_finfo(w)).collect();
    // Coarse 2-D grid, sorted pairs only (w_lo -> b4, w_hi -> b7).
    let mut best_sse = f64::INFINITY;
    let (mut bi, mut bj) = (0usize, 1usize);
    for i in 0..NG {
        for j in (i + 1)..NG {
            let (s, _) = prof.sse_pair(&infos[i], &infos[j], false);
            if s < best_sse {
                best_sse = s;
                bi = i;
                bj = j;
            }
        }
    }
    if !best_sse.is_finite() {
        return None;
    }
    let (mut w1, mut w2) = (grid[bi], grid[bj]);
    // Coordinate golden-section refinement, 2 rounds.
    for round in 0..2 {
        let (half, iters) = if round == 0 { (step, 14usize) } else { (0.25 * step, 10usize) };
        {
            let other = prof.make_finfo(w2);
            let lo = (w1 - half).max(W_LO);
            let hi = (w1 + half).min(w2 - MIN_SEP);
            if hi > lo {
                w1 = prof.golden(&other, lo, hi, iters);
            }
        }
        {
            let other = prof.make_finfo(w1);
            let lo = (w2 - half).max(w1 + MIN_SEP);
            let hi = (w2 + half).min(W_HI);
            if hi > lo {
                w2 = prof.golden(&other, lo, hi, iters);
            }
        }
    }
    // Joint Newton polish; keep whichever point has the lower SSE.
    let f1 = prof.make_finfo(w1);
    let f2 = prof.make_finfo(w2);
    let (sse_pre, amps_pre) = prof.sse_pair(&f1, &f2, true);
    let (nw1, nw2) = prof.newton_polish(w1, w2);
    let (sse, amps, w1_used, w2_used) = if nw1 != w1 || nw2 != w2 {
        let nf1 = prof.make_finfo(nw1);
        let nf2 = prof.make_finfo(nw2);
        let (sse_post, amps_post) = prof.sse_pair(&nf1, &nf2, true);
        match (amps_pre, amps_post) {
            (Some(_ap), Some(aq)) if sse_post < sse_pre => (sse_post, aq, nw1, nw2),
            (Some(ap), _) => (sse_pre, ap, w1, w2),
            (None, Some(aq)) => (sse_post, aq, nw1, nw2),
            (None, None) => return None,
        }
    } else {
        match amps_pre {
            Some(ap) => (sse_pre, ap, w1, w2),
            None => return None,
        }
    };
    let (w1, w2) = (w1_used, w2_used);
    if !sse.is_finite() || !(w1 > 0.0) || !(w2 > 0.0) {
        return None;
    }
    let tau = 2.0 * std::f64::consts::PI;
    let (per1, per2) = (tau / w1, tau / w2);
    // Param order b1..b9 (periods at indices 3, 6); amps are
    // [b1,b2,b3,b5,b6,b8,b9]. w1<w2 => per1>per2 => b4=per1, b7=per2.
    let p0 = vec![
        amps[0], amps[1], amps[2], per1, amps[3], amps[4], per2, amps[5], amps[6],
    ];
    if !p0.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(EstOut {
        p0,
        w_lo: w1,
        w_hi: w2,
        profile_sse: sse,
        solves: prof.solves.get(),
    })
}

// -------------------------------------------------------------------- main

fn find_data_dir() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    for var in ["ENSOSTRUCT_DIR", "NISTSTRUCT_DIR", "NISTPROF_DIR"] {
        if let Ok(d) = std::env::var(var) {
            cands.push(PathBuf::from(d));
        }
    }
    cands.push(PathBuf::from("data/external/nist"));
    cands.push(PathBuf::from(
        "/private/var/folders/pn/rh6kmyjd59lbstgq8p4xbpfw0000gp/T/opencode/nistdata",
    ));
    cands.into_iter().find(|d| d.join("ENSO.dat").exists())
}

fn main() {
    let reps: usize = std::env::var("ENSOSTRUCT_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let budget_ms: f64 = std::env::var("ENSOSTRUCT_BUDGET_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(25.0);

    println!("== ensostruct: ENSO profile-likelihood start (2-D freq profile, 25 ms) ==");
    println!(
        "build: spectralinit={} (driver spectral_init/linear_init left at defaults; profile estimator in-bin)",
        cfg!(feature = "spectralinit")
    );
    println!("reps={reps} budget={budget_ms}ms");
    println!("estimator: 24-pt grid on w in [{W_LO},{W_HI}] (276 sorted pairs) + 2-round coordinate");
    println!("  golden refinement (52 evals) + joint fd-Newton polish (27 solves); fixed block Schur-eliminated once, Gram blocks");
    println!("  closed-form for uniform x, only y-projection is O(m) per new frequency.");
    println!("CLASS (2x criterion): ENSO x {{start1,start2}} = 2 records; PASS iff pooled");
    println!("  base/profile(+est) >= 2.0 AND profile gates >= base gates.\n");

    let Some(dir) = find_data_dir() else {
        eprintln!(
            "ensostruct: BLOCKER: ENSO.dat not found. Looked in $ENSOSTRUCT_DIR, \
             $NISTSTRUCT_DIR, $NISTPROF_DIR, data/external/nist. Restore with:\n\
             \x20 uv run --no-sync python -m bench.prepare nist\n\
             or set ENSOSTRUCT_DIR=<dir containing ENSO.dat>."
        );
        std::process::exit(2);
    };
    let p = load_enso(&dir);
    println!("data dir: {}\n", dir.display());
    println!(
        "-- ENSO [average] m={} p={} route={} lin={:?} nonlin={:?} ref={:.6e} target={:.6e} rss_rust/cert={:.6}",
        p.m,
        p.p,
        route(&p),
        p.lin,
        p.nonlin,
        p.ref_loss,
        p.target,
        if p.certified_rss > 0.0 { p.ref_loss * p.m as f64 / p.certified_rss } else { f64::NAN },
    );
    println!("   expr={ENSO_EXPR}");
    println!("   certified={:?}", p.certified);
    println!("   start1={:?}", p.start1);
    println!("   start2={:?}", p.start2);

    // Warmup: one untimed fit.
    let _ = run_med(&p, &p.start1, budget_ms, 1);

    // Estimator (data-only; identical for both official starts).
    let x = &p.cols[0];
    let (est, est_ms) = timed_est(|| est_enso_profile(x, &p.y));
    let annual = 2.0 * std::f64::consts::PI / 12.0;
    let tau = 2.0 * std::f64::consts::PI;
    let (wc4, wc7) = (tau / p.certified[3], tau / p.certified[6]);
    println!(
        "   certified freqs: annual={annual:.6} w(b4)={wc4:.6} (b4={:.4}) w(b7)={wc7:.6} (b7={:.4})",
        p.certified[3], p.certified[6]
    );
    let (prof_p0, prof_ok) = match &est {
        Some(e) => {
            let lq = loss_at(&p, &e.p0);
            let pq = param_err(&e.p0, &p.certified);
            println!(
                "   estimator: profile grid+golden+Newton | est {:.4}ms ({:.1}us) | {} profile solves (276 grid + {} golden/Newton + final)",
                est_ms,
                est_ms * 1e3,
                e.solves,
                e.solves.saturating_sub(278)
            );
            println!("   p_struct={:?}", e.p0);
            println!(
                "   recovered freqs: w_lo={:.6} (period {:.4}, cert {:.4}, rel {:.3e})  w_hi={:.6} (period {:.4}, cert {:.4}, rel {:.3e})",
                e.w_lo,
                tau / e.w_lo,
                p.certified[3],
                (tau / e.w_lo - p.certified[3]).abs() / p.certified[3],
                e.w_hi,
                tau / e.w_hi,
                p.certified[6],
                (tau / e.w_hi - p.certified[6]).abs() / p.certified[6],
            );
            println!(
                "   profile SSE={:.6} vs loss_at(p_struct)*m={:.6} (rel diff {:.3e}) | struct perr(vs cert) {:.3e}",
                e.profile_sse,
                lq * p.m as f64,
                (e.profile_sse - lq * p.m as f64).abs() / (lq * p.m as f64).max(1e-30),
                pq
            );
            (e.p0.clone(), true)
        }
        None => {
            println!(
                "   estimator: FAILED (None) after {:.4}ms -> profile arm falls back to official start (cost still charged)",
                est_ms
            );
            (p.start1.clone(), false)
        }
    };
    let loss_s1 = loss_at(&p, &p.start1);
    let loss_s2 = loss_at(&p, &p.start2);
    println!(
        "   loss_init: start1 {:.6e} start2 {:.6e} cert(ref) {:.6e}{}",
        loss_s1,
        loss_s2,
        p.ref_loss,
        if prof_ok {
            format!(" struct {:.6e}", loss_at(&p, &prof_p0))
        } else {
            String::new()
        }
    );

    // Oracle ceiling arm (certified as p0), once.
    let oracle = run_med(&p, &p.certified, budget_ms, reps);
    println!("   oracle(certified p0): {} | fit-wall floor for any start", fmt_rec(&p, &oracle));

    let mut tot_base = 0.0f64;
    let mut tot_prof = 0.0f64;
    let mut gates_base = 0usize;
    let mut gates_prof = 0usize;
    let mut ratios: Vec<f64> = Vec::new();

    println!("\nAB table (25 ms, {reps} reps, median wall; profile wall = fit + est {:.4}ms):", est_ms);
    println!("  {:<8} {:<9} {:>9} {:>6} {:>6} {:>13} {:>10} {:>5}", "start", "arm", "wall_ms", "steps", "nfev", "loss/ref", "perr", "gate");
    for (si, start) in [("start1", &p.start1), ("start2", &p.start2)] {
        let base = run_med(&p, start, budget_ms, reps);
        println!(
            "AB {:<8} {:<9} {:>9.3} {:>6} {:>6} {:>13.3e} {:>10.3e} {:>5}",
            si, "base", base.wall, base.steps, base.nfev,
            if p.ref_loss > 0.0 { base.loss / p.ref_loss } else { f64::NAN },
            base.perr, if base.gate { "Y" } else { "N" },
        );

        let sp0: Vec<f64> = if prof_ok { prof_p0.clone() } else { start.clone() };
        let mut prec = run_med(&p, &sp0, budget_ms, reps);
        let fit_wall = prec.wall;
        prec.wall += est_ms; // estimator charged, driver t0 semantics
        let ratio = base.wall / prec.wall.max(1e-9);
        println!(
            "AB {:<8} {:<9} {:>9.3} {:>6} {:>6} {:>13.3e} {:>10.3e} {:>5}  fit {:.3}ms speedup {:.2}x{}",
            si, "profile", prec.wall, prec.steps, prec.nfev,
            if p.ref_loss > 0.0 { prec.loss / p.ref_loss } else { f64::NAN },
            prec.perr, if prec.gate { "Y" } else { "N" },
            fit_wall, ratio,
            rescue_tag(&base, &prec),
        );
        println!("   base    {si}: {}", fmt_rec(&p, &base));
        println!(
            "   profile {si}: {} | speedup {:.2}x{} | est {:.4}ms{}",
            fmt_rec(&p, &prec),
            ratio,
            rescue_tag(&base, &prec),
            est_ms,
            if prof_ok { "" } else { " (fallback=start)" },
        );
        tot_base += base.wall;
        tot_prof += prec.wall;
        ratios.push(ratio);
        if base.gate { gates_base += 1; }
        if prec.gate { gates_prof += 1; }
    }

    let pooled = tot_base / tot_prof.max(1e-9);
    let ceiling = tot_base / (2.0 * oracle.wall.max(1e-9));
    let med_ratio = if ratios.is_empty() { f64::NAN } else { median(&ratios) };
    let pass = pooled >= 2.0 && gates_prof >= gates_base;
    println!("\n== POOLED (class = ENSO x 2 starts) ==");
    println!(
        "base {:.3}ms profile {:.3}ms (est {:.4}ms x2 charged) pooled {:.3}x median-record {:.3}x gates base {}/2 profile {}/2",
        tot_base, tot_prof, est_ms, pooled, med_ratio, gates_base, gates_prof
    );
    println!(
        "ceiling (zero-cost estimator, oracle fit {:.3}ms x2): {:.3}x -> max attainable pooled speedup",
        oracle.wall, ceiling
    );
    if pass {
        println!("VERDICT vs 2x criterion: PASS (pooled {:.2}x >= 2.0, gates {} >= {})", pooled, gates_prof, gates_base);
    } else {
        println!(
            "VERDICT vs 2x criterion: NO (pooled {:.2}x {}, gates profile {} vs base {}; ceiling {:.2}x)",
            pooled,
            if pooled >= 2.0 { ">=2.0 but gates regress" } else { "< 2.0" },
            gates_prof,
            gates_base,
            ceiling
        );
    }
    println!("DONE ensostruct");
}
