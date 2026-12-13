//! Cheap small-m Prony path: estimator cost/accuracy + fit A/B.
//!
//! Question (Round 3 follow-up): on NIST Lanczos1-3 (exp mixtures, m=24,
//! k=3) a full-scan Prony start (strides {1,2,4,8} scored by full-data
//! exp_mse) netted 1.45-1.84x because the estimator (~8 us) is about half
//! the ~5 us spectral-start fit wall. 2x needs estimator <= ~2 us.
//! The stride scan is 4x the cost of one stride.
//!
//! Shipped design (src/spectral.rs, PRONY_CHEAP_MAX_M=64): m<=64 uses the
//! rule-B stride (pow2_ceil(m/(4k)), cap 8; decimated n in (2k,4k]),
//! accepts iff valid==k, else falls through to the full scan. The RuleB
//! arm below implements exactly that; RuleA/Square/s* arms are the pure
//! single-stride probes that motivated it.
//!
//! This bin measures, per stride and for stride rules:
//!  (a) estimator cost (batch-timed, median per call) and rate accuracy
//!      vs full-scan on Lanczos-like synthetic data (m=24..64, k=3) and
//!      the real Lanczos1-3 NIST cases;
//!  (b) net fit speedup at 25 ms / 10 reps: base vs full-scan vs cheap
//!      (single-stride rule, no exp_mse scoring), estimator cost charged
//!      like the driver (added to median fit wall; nistprof-style).
//! Gate: loss <= target (workload.py _suite arithmetic, relative 1e-8
//! slack vs certified/truth loss) AND param err <= 1e-4 (min over
//! exchanged-truth permutations of the three (amp,rate) groups).
//!
//! Local copies of the src/spectral.rs estimators (solve_ls, uniform_step,
//! fill_rates, exp_mse, prony core) so full-scan stays available after
//! src/spectral.rs gains the cheap path; the library prony_rates is also
//! timed/compared when built --features spectralinit.
//!
//! Env: PRONYCHEAP_REPS (default 10), PRONYCHEAP_SEEDS (default 5,
//! synthetic fit seeds per m), NISTPROF_DIR / data/external/nist.

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, Model};

// ------------------------------------------------------------- estimators
// Copied from src/spectral.rs (prony path only).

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

fn exp_mse(x: &[f64], y: &[f64], rates: &[f64]) -> f64 {
    let m = x.len();
    let mut a = DMatrix::<f64>::zeros(m, rates.len().max(1));
    for (j, &b) in rates.iter().enumerate() {
        for i in 0..m {
            a[(i, j)] = (-b * x[i]).exp();
        }
    }
    let amps = solve_ls(&a, y);
    let sse: f64 = x
        .iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            let r = yi - rates.iter().zip(&amps).map(|(&b, &amp)| amp * (-b * xi).exp()).sum::<f64>();
            r * r
        })
        .sum();
    sse / m as f64
}

/// One stride of the recurrence LS + companion eig + validity filter.
/// Returns (filled sorted rates, valid count). None if infeasible.
fn prony_one_stride(x: &[f64], y: &[f64], k: usize, stride: usize) -> Option<(Vec<f64>, usize)> {
    let seq: Vec<f64> = y.iter().step_by(stride).copied().collect();
    let n = seq.len();
    if n < 2 * k || stride >= x.len() {
        return None;
    }
    let h = x[stride] - x[0];
    if h <= 0.0 {
        return None;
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
    Some((rates, valid))
}

/// Full scan, verbatim logic of src/spectral.rs prony_rates (k>=2).
fn prony_full(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    uniform_step(x, y, k)?;
    let mut best: Option<(f64, Vec<f64>, usize, usize)> = None;
    for &stride in &[1usize, 2, 4, 8] {
        let Some((rates, valid)) = prony_one_stride(x, y, k, stride) else { continue };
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

/// Single stride, no exp_mse scoring.
fn prony_single(x: &[f64], y: &[f64], k: usize, stride: usize) -> Option<Vec<f64>> {
    uniform_step(x, y, k)?;
    match prony_one_stride(x, y, k, stride) {
        Some((rates, valid)) if valid > 0 => Some(rates),
        _ => None,
    }
}

/// Single stride WITH exp_mse computed (cost probe only; result unused).
fn prony_single_scored(x: &[f64], y: &[f64], k: usize, stride: usize) -> Option<Vec<f64>> {
    uniform_step(x, y, k)?;
    match prony_one_stride(x, y, k, stride) {
        Some((rates, valid)) if valid > 0 => {
            std::hint::black_box(exp_mse(x, y, &rates));
            Some(rates)
        }
        _ => None,
    }
}

fn pow2_floor(v: usize) -> usize {
    let mut p = 1usize;
    while p * 2 <= v.max(1) {
        p *= 2;
    }
    p
}
fn pow2_ceil(v: usize) -> usize {
    let mut p = 1usize;
    while p < v.max(1) {
        p *= 2;
    }
    p
}
/// Rule A: largest pow2 <= m/(4k), capped [1,8].
fn rule_a(m: usize, k: usize) -> usize {
    pow2_floor((m / (4 * k).max(1)).max(1)).min(8)
}
/// Rule B: smallest pow2 >= m/(4k), capped [1,8].
fn rule_b(m: usize, k: usize) -> usize {
    pow2_ceil((m / (4 * k).max(1)).max(1)).min(8)
}
/// Rule square: largest pow2 <= m/(2k) (n ~ 2k, recurrence system square), cap 8.
fn rule_square(m: usize, k: usize) -> usize {
    pow2_floor((m / (2 * k).max(1)).max(1)).min(8)
}

fn prony_rule(x: &[f64], y: &[f64], k: usize, rule: fn(usize, usize) -> usize) -> Option<Vec<f64>> {
    prony_single(x, y, k, rule(x.len(), k))
}

/// Final shipped cheap-path semantics (src/spectral.rs): m <= 64 -> rule-B
/// stride (pow2_ceil(m/(4k)), cap 8); accept iff valid == k, else fall
/// through to the full scan.
fn prony_cheap_final(x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
    uniform_step(x, y, k)?;
    if x.len() <= 64 {
        if let Some((rates, valid)) = prony_one_stride(x, y, k, rule_b(x.len(), k)) {
            if valid == k {
                return Some(rates);
            }
        }
    }
    prony_full(x, y, k)
}

// ------------------------------------------------------------------- utils

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

/// Batch-timed median per-call cost (us): 5 batches of 200 calls.
fn est_cost_us<F: FnMut() -> Option<Vec<f64>>>(mut f: F) -> f64 {
    for _ in 0..20 {
        std::hint::black_box(f().map(|v| v.iter().sum::<f64>()));
    }
    let mut per = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let mut acc = 0.0;
        for _ in 0..200 {
            if let Some(v) = f() {
                acc += v.iter().sum::<f64>();
            }
        }
        std::hint::black_box(acc);
        per.push(t0.elapsed().as_secs_f64() * 1e6 / 200.0);
    }
    median(&per)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.next().max(1e-300);
        let u2 = self.next();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// Sorted-rate error: (max abs err, max rel err vs max(|truth|,1)... use |truth|)
fn rate_errs(est: &[f64], truth_sorted: &[f64]) -> (f64, f64) {
    let mut a = 0.0f64;
    let mut r = 0.0f64;
    for (g, w) in est.iter().zip(truth_sorted) {
        a = a.max((g - w).abs());
        r = r.max((g - w).abs() / w.abs().max(1e-12));
    }
    (a, r)
}

// --------------------------------------------------------- synthetic cases

struct Synth {
    m: usize,
    label: String,
    x: Vec<f64>,
    y: Vec<f64>,
    truth: Vec<f64>, // interleaved [a0,b0,a1,b1,a2,b2], b ascending
    p0_far: Vec<f64>,
    p0_near: Vec<f64>,
}

fn synth_case(m: usize, span: f64, seed: u64, exact_lanczos: bool) -> Synth {
    let x = linspace(m, 0.0, span);
    let mut rng = Rng(seed);
    let (amps, rates): (Vec<f64>, Vec<f64>) = if exact_lanczos {
        (vec![0.0951, 0.8607, 1.5576], vec![1.0, 3.0, 5.0])
    } else {
        let amps: Vec<f64> = (0..3).map(|_| rng.range(0.5, 1.5)).collect();
        let rates: Vec<f64> = (0..3)
            .map(|i| (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + rng.next()) / 3.0).exp())
            .collect();
        (amps, rates)
    };
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| amps.iter().zip(&rates).map(|(&a, b)| a * (-b * xi).exp()).sum())
        .collect();
    let mut truth = Vec::new();
    for i in 0..3 {
        truth.push(amps[i]);
        truth.push(rates[i]);
    }
    let p0_far: Vec<f64> = (0..3)
        .flat_map(|_| [rng.range(0.1, 1.8), rng.range(0.3, 7.6)])
        .collect();
    let p0_near: Vec<f64> = truth
        .iter()
        .enumerate()
        .map(|(j, &t)| t + 0.05 * (if j % 2 == 0 { 1.0 } else { 5.7 }) * rng.normal())
        .collect();
    Synth {
        m,
        label: if exact_lanczos { "lanczos-exact".into() } else { format!("seed{seed}") },
        x,
        y,
        truth,
        p0_far,
        p0_near,
    }
}

fn truth_rates(s: &Synth) -> Vec<f64> {
    vec![s.truth[1], s.truth[3], s.truth[5]]
}

// ---------------------------------------------------------------- NIST data
// Minimal copy of nistprof.rs parse_dat (single-predictor Lanczos only).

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

struct NistProb {
    name: String,
    x: Vec<f64>,
    y: Vec<f64>,
    start1: Vec<f64>,
    start2: Vec<f64>,
    certified: Vec<f64>,
}

fn parse_lanczos(path: &std::path::Path, name: &str) -> NistProb {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let lines: Vec<&str> = text.lines().collect();
    let mut rows: Vec<(usize, [f64; 4])> = Vec::new();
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
    }
    rows.sort_by_key(|r| r.0);
    let data_hdr = lines
        .iter()
        .rposition(|l| l.trim_start().starts_with("Data:"))
        .unwrap_or_else(|| panic!("{name}: no Data: header"));
    let cols_hdr: Vec<String> = lines[data_hdr]
        .split_once(':')
        .map(|(_, r)| r.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    let ycol = cols_hdr.iter().position(|c| c == "y").expect("y col");
    let xcol = cols_hdr.iter().position(|c| c == "x").expect("x col");
    let mut x = Vec::new();
    let mut y = Vec::new();
    for line in &lines[data_hdr + 1..] {
        if line.trim().is_empty() {
            continue;
        }
        let vals: Vec<f64> = line.split_whitespace().map(|t| t.parse().unwrap()).collect();
        y.push(vals[ycol]);
        x.push(vals[xcol]);
    }
    let take = |k: usize| rows.iter().map(|r| r.1[k]).collect::<Vec<f64>>();
    NistProb {
        name: name.to_string(),
        x,
        y,
        start1: take(0),
        start2: take(1),
        certified: take(2),
    }
}

fn find_nist_dir() -> Option<std::path::PathBuf> {
    let mut cands = Vec::new();
    if let Ok(d) = std::env::var("NISTPROF_DIR") {
        cands.push(std::path::PathBuf::from(d));
    }
    cands.push(std::path::PathBuf::from("data/external/nist"));
    cands.into_iter().find(|d| d.join("Lanczos1.dat").exists())
}

// --------------------------------------------------------------- gate helpers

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

fn exchanged(truth: &[f64]) -> Vec<Vec<f64>> {
    // groups [0,1],[2,3],[4,5] for 6-param exp mixtures
    let groups: [&[usize]; 3] = [&[0, 1], &[2, 3], &[4, 5]];
    let mut out = vec![truth.to_vec()];
    for ordering in permutations(3) {
        if ordering == [0, 1, 2] {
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
        let e = params
            .iter()
            .zip(t.iter())
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0f64, f64::max);
        best = best.min(e);
    }
    best
}

fn gate_target(model: &Model, cols: &[Vec<f64>], y: &[f64], certified: &[f64]) -> (f64, f64) {
    let mut prob = Problem::new(model, cols.to_vec(), y.to_vec(), None).expect("bind");
    let mut buf = vec![0.0; prob.m];
    let sse = prob.residual(certified, &mut buf);
    let ref_loss = prob.loss(sse);
    let m = y.len() as f64;
    let denom = (y.iter().map(|v| v * v).sum::<f64>() / m).max(1e-12);
    let ref_py = ref_loss / denom;
    let slack = 1e-8 * ref_py.abs().max(1e-8);
    ((ref_py + slack) * denom, ref_loss)
}

// ------------------------------------------------------------------- fits

struct FitRec {
    wall_ms: f64, // median fit-only wall + estimator charge (added by caller)
    steps: usize,
    loss: f64,
    perr: f64,
    gate: bool,
}

fn run_fit_med(
    model: &Model,
    x: &[f64],
    y: &[f64],
    p0: &[f64],
    budget_ms: f64,
    reps: usize,
    target: f64,
    targets: &[Vec<f64>],
) -> FitRec {
    let opts = FitOptions { budget_ms, ..Default::default() };
    let mut timed = Vec::with_capacity(reps);
    for _ in 0..reps {
        let data = Data { x: vec![x.to_vec()], y: y.to_vec(), w: None, p0: Some(p0.to_vec()) };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    // median-wall rep supplies steps/loss/gate (nistprof convention)
    let mut walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
    walls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_wall = median(&walls);
    let rep = timed
        .iter()
        .min_by(|a, b| (a.0 - med_wall).abs().partial_cmp(&(b.0 - med_wall).abs()).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap()
        .1
        .clone();
    let perr = param_err(&rep.params, targets);
    let gate = rep.loss.is_finite() && rep.loss <= target && perr <= 1e-4;
    FitRec { wall_ms: med_wall, steps: rep.steps, loss: rep.loss, perr, gate }
}

struct Agg {
    name: &'static str,
    tot_base: f64,
    tot_arm: f64,
    ratios: Vec<f64>,
    gate_base: usize,
    gate_arm: usize,
    resc: usize,
    lost: usize,
    n: usize,
}

fn mk_aggs(names: &[&'static str]) -> Vec<Agg> {
    names
        .iter()
        .map(|&name| Agg {
            name,
            tot_base: 0.0,
            tot_arm: 0.0,
            ratios: Vec::new(),
            gate_base: 0,
            gate_arm: 0,
            resc: 0,
            lost: 0,
            n: 0,
        })
        .collect()
}

fn override_rates(p0: &[f64], rates: &[f64]) -> Vec<f64> {
    let mut q = p0.to_vec();
    q[1] = rates[0];
    q[3] = rates[1];
    q[5] = rates[2];
    q
}

// --------------------------------------------------------------------- main

fn main() {
    let reps: usize = std::env::var("PRONYCHEAP_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(10);
    let nseeds: u64 = std::env::var("PRONYCHEAP_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    println!("== pronycheap: cheap small-m Prony (single stride, no scoring) vs full scan ==");
    println!("fit protocol: budget 25 ms, {reps} reps, median wall (+ batch-median estimator charge)\n");

    // ---- component breakdown on Lanczos1 (m=24,k=3)
    let nist_dir = find_nist_dir();
    let nist_probs: Vec<NistProb> = match &nist_dir {
        Some(d) => ["Lanczos1", "Lanczos2", "Lanczos3"]
            .iter()
            .map(|n| parse_lanczos(&d.join(format!("{n}.dat")), n))
            .collect(),
        None => {
            println!("(NIST data not found in $NISTPROF_DIR or data/external/nist: skipping real cases)");
            Vec::new()
        }
    };

    // ---- estimator accuracy sweep (synthetic, 1 call/case per variant)
    #[derive(Clone, Copy, PartialEq)]
    enum Var {
        Full,
        S1,
        S2,
        S4,
        S8,
        RuleA,
        RuleB,
        Square,
        S2Scored,
    }
    impl Var {
        fn name(&self) -> &'static str {
            match self {
                Var::Full => "full-scan",
                Var::S1 => "s1",
                Var::S2 => "s2",
                Var::S4 => "s4",
                Var::S8 => "s8",
                Var::RuleA => "ruleA(pow2<=m/4k)",
                Var::RuleB => "ruleB(pow2>=m/4k)",
                Var::Square => "square(pow2<=m/2k)",
                Var::S2Scored => "s2+exp_mse",
            }
        }
        fn all() -> [Var; 9] {
            [Var::Full, Var::S1, Var::S2, Var::S4, Var::S8, Var::RuleA, Var::RuleB, Var::Square, Var::S2Scored]
        }
        fn run(&self, x: &[f64], y: &[f64], k: usize) -> Option<Vec<f64>> {
            match self {
                Var::Full => prony_full(x, y, k),
                Var::S1 => prony_single(x, y, k, 1),
                Var::S2 => prony_single(x, y, k, 2),
                Var::S4 => prony_single(x, y, k, 4),
                Var::S8 => prony_single(x, y, k, 8),
                Var::RuleA => prony_rule(x, y, k, rule_a),
                Var::RuleB => prony_cheap_final(x, y, k),
                Var::Square => prony_rule(x, y, k, rule_square),
                Var::S2Scored => prony_single_scored(x, y, k, 2),
            }
        }
    }

    println!("-- estimator accuracy: synthetic Lanczos-like (k=3), 20 seeds per (m,span) + exact case --");
    // collect sweep cases
    let mut sweep: Vec<Synth> = Vec::new();
    for &m in &[24usize, 32, 48, 64] {
        for &span in &[1.15f64, 1.0] {
            sweep.push(synth_case(m, span, 999, true));
            for s in 300..320u64 {
                sweep.push(synth_case(m, span, s, false));
            }
        }
    }
    for &m in &[24usize, 32, 48, 64] {
        print!("m={m:>2} spans1.15+1.0 (n={}): ", sweep.iter().filter(|c| c.m == m).count());
        for v in Var::all() {
            let (mut rels, mut nones, mut oks) = (Vec::new(), 0usize, 0usize);
            let mut n = 0usize;
            for c in sweep.iter().filter(|c| c.m == m) {
                // span filter: exact case for 1.15 vs seeds all span... approximate: use all with m and skip exact dup check
                n += 1;
                let truth = truth_rates(c);
                match v.run(&c.x, &c.y, 3) {
                    Some(est) => {
                        let (_, r) = rate_errs(&est, &truth);
                        rels.push(r);
                        if r < 1e-3 {
                            oks += 1;
                        }
                    }
                    None => nones += 1,
                }
            }
            std::hint::black_box(n);
            println!(
                "{}: medRel {:.1e} worst {:.1e} <1e-3 {}/{} none {} | ",
                v.name(),
                median(&rels),
                rels.iter().cloned().fold(0.0f64, f64::max),
                oks,
                rels.len() + nones,
                nones
            );
        }
        println!();
    }

    // ---- per-stride validity on NIST Lanczos1-3
    if !nist_probs.is_empty() {
        println!("-- NIST Lanczos1-3: per-stride rates (truth 1/3/5) and validity --");
        for p in &nist_probs {
            println!("{} m={} certified={:?}", p.name, p.x.len(), p.certified);
            for v in [Var::Full, Var::S1, Var::S2, Var::S4, Var::S8, Var::RuleA, Var::RuleB, Var::Square] {
                let est = v.run(&p.x, &p.y, 3);
                let valids: Vec<String> = [1usize, 2, 4, 8]
                    .iter()
                    .map(|&s| match prony_one_stride(&p.x, &p.y, 3, s) {
                        Some((_, valid)) => valid.to_string(),
                        None => "-".into(),
                    })
                    .collect();
                println!("   {:<16} {:?} | valid s1/s2/s4/s8 = {}/{}/{}/{}", v.name(), est, valids[0], valids[1], valids[2], valids[3]);
            }
        }
        println!();
    }

    // ---- robustness sweep: k=2..5, wider rate ranges, rounded data
    // (Lanczos2/3-style digit rounding exposes stride sensitivity that
    // clean data hides: stride 1 on Lanczos3 is catastrophic, see above)
    {
        println!("-- robustness sweep: k=2..5, m=24/64, rates log-stratified, 16 seeds/config --");
        println!("   columns: medRel worstRel none(<1e-3 fail includes none)");
        for &k in &[2usize, 3, 4, 5] {
            for &m in &[24usize, 64] {
                for &(lo, hi, sig, tag) in &[
                    (0.3f64, 6.0f64, 0u32, "clean[0.3,6]"),
                    (0.3, 6.0, 5, "round5[0.3,6]"),
                    (0.1, 12.0, 0, "clean[0.1,12]"),
                    (0.1, 12.0, 6, "round6[0.1,12]"),
                ] {
                    let vars = [Var::Full, Var::RuleA, Var::RuleB, Var::Square];
                    let mut line = format!("k={k} m={m} {tag:<14} strides A/B/sq={}/{}/{}: ", rule_a(m, k), rule_b(m, k), rule_square(m, k));
                    for v in vars {
                        let (mut rels, mut nones, mut oks) = (Vec::new(), 0usize, 0usize);
                        for seed in 500..516u64 {
                            let mut rng = Rng(seed * 31 + k as u64 * 7 + m as u64);
                            let x = linspace(m, 0.0, 1.15);
                            let amps: Vec<f64> = (0..k).map(|_| rng.range(0.5, 1.5)).collect();
                            let rates: Vec<f64> = (0..k)
                                .map(|i| (lo.ln() + (hi.ln() - lo.ln()) * (i as f64 + rng.next()) / k as f64).exp())
                                .collect();
                            let mut y: Vec<f64> =
                                x.iter().map(|&xi| amps.iter().zip(&rates).map(|(&a, b)| a * (-b * xi).exp()).sum()).collect();
                            if sig > 0 {
                                for v in y.iter_mut() {
                                    let e = v.abs().max(1e-300).log10().floor();
                                    let scale = 10f64.powf(sig as f64 - 1.0 - e);
                                    *v = (*v * scale).round() / scale;
                                }
                            }
                            match v.run(&x, &y, k) {
                                Some(est) => {
                                    let (_, r) = rate_errs(&est, &rates);
                                    rels.push(r);
                                    if r < 1e-3 {
                                        oks += 1;
                                    }
                                }
                                None => nones += 1,
                            }
                        }
                        line.push_str(&format!(
                            "{}[med {:.0e} worst {:.0e} ok {}/16 none {}] ",
                            v.name(),
                            median(&rels),
                            rels.iter().cloned().fold(0.0f64, f64::max),
                            oks,
                            nones
                        ));
                    }
                    println!("{line}");
                }
            }
        }
        println!();
    }

    // ---- estimator timing on representative cases
    println!("-- estimator cost (batch median per call, us): Lanczos1 real + synth m=24/64 --");
    let mut timing_cases: Vec<(String, Vec<f64>, Vec<f64>)> = Vec::new();
    if let Some(p) = nist_probs.first() {
        timing_cases.push((format!("{} m={}", p.name, p.x.len()), p.x.clone(), p.y.clone()));
    }
    for c in [synth_case(24, 1.15, 300, false), synth_case(64, 1.15, 300, false)] {
        timing_cases.push((format!("synth {} m={}", c.label, c.m), c.x.clone(), c.y.clone()));
    }
    for (label, x, y) in &timing_cases {
        println!("{label}:");
        for v in Var::all() {
            let us = est_cost_us(|| v.run(x, y, 3));
            println!("   {:<16} {:6.2} us", v.name(), us);
        }
        #[cfg(feature = "spectralinit")]
        {
            let us =
                est_cost_us(|| symbfitrs::spectral::prony_rates(x, y, 3));
            let lib = symbfitrs::spectral::prony_rates(x, y, 3);
            println!("   {:<16} {:6.2} us  lib={lib:?}", "lib prony_rates", us);
            // Driver caveat: fit() calls esprit_frequencies FIRST and only
            // falls back to prony on None; time the esprit rejection cost.
            let esp_us = est_cost_us(|| symbfitrs::spectral::esprit_frequencies(x, y, 3));
            let esp = symbfitrs::spectral::esprit_frequencies(x, y, 3);
            println!("   {:<16} {:6.2} us  esprit={esp:?} (driver tries this first)", "lib esprit", esp_us);
        }
        #[cfg(not(feature = "spectralinit"))]
        println!("   lib prony_rates    n/a (build --features spectralinit)");
    }

    // ---- breakdown: solve_ls / eig / exp_mse on Lanczos1 stride2
    if let Some(p) = nist_probs.first() {
        let (x, y, k) = (&p.x, &p.y, 3usize);
        let stride = 2usize;
        let seq: Vec<f64> = y.iter().step_by(stride).copied().collect();
        let n = seq.len();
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
        let rates2 = prony_single(x, y, k, 2).unwrap();
        let t_solve = est_cost_us(|| Some(solve_ls(&a, &bvec)));
        let t_eig = est_cost_us(|| {
            let e = comp.complex_eigenvalues();
            Some(vec![e.iter().map(|z| z.re + z.im).sum::<f64>()])
        });
        let t_mse = est_cost_us(|| Some(vec![exp_mse(x, y, &rates2)]));
        println!(
            "\n-- breakdown Lanczos1 s2: solve_ls(eqs={eqs}x{k}) {:.2} us, eig {k}x{k} {:.2} us, exp_mse(m={}) {:.2} us",
            t_solve,
            t_eig,
            x.len(),
            t_mse
        );
    }

    // ---- fit A/B
    println!("\n-- fit A/B (25 ms, {reps} reps; wall = median fit + batch-median estimator charge) --");
    println!("synthetic: m in 24/32/48/64 xx span1.15, seeds 201..201+n, near+far; model a*exp(-b*x) sum k=3");
    println!("NIST: Lanczos1-3 x start1/start2 (official starts, certified gate)\n");

    let expr = "a0*exp(-b0*x) + a1*exp(-b1*x) + a2*exp(-b2*x)";
    let model = compile(expr, &["x".to_string()], None).unwrap();

    // arms: (label, estimator fn) ; est charge measured per case below
    let arms: Vec<(&'static str, Box<dyn Fn(&[f64], &[f64]) -> Option<Vec<f64>>>)> = vec![
        ("base", Box::new(|_, _| None)),
        ("full", Box::new(|x, y| prony_full(x, y, 3))),
        ("ruleA", Box::new(|x, y| prony_rule(x, y, 3, rule_a))),
        ("ruleB", Box::new(|x, y| prony_cheap_final(x, y, 3))),
        ("square", Box::new(|x, y| prony_rule(x, y, 3, rule_square))),
    ];

    let run_ab = |label: &str,
                      x: &[f64],
                      y: &[f64],
                      p0: &[f64],
                      certified: &[f64],
                      model: &Model,
                      aggs: &mut Vec<Agg>,
                      detail: bool| {
        let _ = label;
        let (target, _ref_loss) = gate_target(model, &[x.to_vec()], y, certified);
        let targets = exchanged(certified);
        let base = run_fit_med(model, x, y, p0, 25.0, reps, target, &targets);
        if detail {
            println!(
                "base{:>28} wall {:8.4}ms steps {:>3} loss {:.2e} perr {:.1e} gate {}",
                "",
                base.wall_ms,
                base.steps,
                base.loss,
                base.perr,
                if base.gate { "Y" } else { "N" }
            );
        }
        for (ai, (aname, estfn)) in arms.iter().enumerate() {
            if ai == 0 {
                continue; // base handled separately
            }
            let est = estfn(x, y);
            let est_us = if est.is_some() {
                est_cost_us(|| estfn(x, y))
            } else {
                0.0
            };
            let p0a = match &est {
                Some(r) => override_rates(p0, r),
                None => p0.to_vec(),
            };
            let mut rec = run_fit_med(model, x, y, &p0a, 25.0, reps, target, &targets);
            rec.wall_ms += est_us / 1e3;
            let agg = &mut aggs[ai - 1];
            agg.tot_base += base.wall_ms;
            agg.tot_arm += rec.wall_ms;
            agg.ratios.push(base.wall_ms / rec.wall_ms.max(1e-9));
            agg.gate_base += base.gate as usize;
            agg.gate_arm += rec.gate as usize;
            agg.resc += (!base.gate && rec.gate) as usize;
            agg.lost += (base.gate && !rec.gate) as usize;
            agg.n += 1;
            if detail {
                println!(
                    "{:<32} wall {:8.4}ms steps {:>3} loss {:.2e} perr {:.1e} gate {} est {:.2}us speedup {:.2}x{}",
                    aname,
                    rec.wall_ms,
                    rec.steps,
                    rec.loss,
                    rec.perr,
                    if rec.gate { "Y" } else { "N" },
                    est_us,
                    base.wall_ms / rec.wall_ms.max(1e-9),
                    if !base.gate && rec.gate {
                        " RESCUE"
                    } else if base.gate && !rec.gate {
                        " LOSES"
                    } else {
                        ""
                    }
                );
            }
        }
        base
    };

    let arm_names = ["full", "ruleA", "ruleB", "square"];

    // NIST fits (detailed)
    let mut nist_aggs = mk_aggs(&arm_names);
    if !nist_probs.is_empty() {
        let lanczos_model =
            compile("b1*exp(-b2*x) + b3*exp(-b4*x) + b5*exp(-b6*x)", &["x".to_string()], None).unwrap();
        for p in &nist_probs {
            for (sn, start) in [("start1", &p.start1), ("start2", &p.start2)] {
                println!("-- NIST {} {sn} m={} certified={:?}", p.name, p.x.len(), p.certified);
                let mut ag = mk_aggs(&arm_names);
                run_ab(&p.name, &p.x, &p.y, start, &p.certified, &lanczos_model, &mut ag, true);
                for (i, a) in ag.into_iter().enumerate() {
                    // merge into nist_aggs[i]
                    let t = &mut nist_aggs[i];
                    t.tot_base += a.tot_base;
                    t.tot_arm += a.tot_arm;
                    t.ratios.extend(a.ratios);
                    t.gate_base += a.gate_base;
                    t.gate_arm += a.gate_arm;
                    t.resc += a.resc;
                    t.lost += a.lost;
                    t.n += a.n;
                }
                println!();
            }
        }
    }

    // Synthetic fits (aggregate; detail off)
    let mut synth_aggs = mk_aggs(&arm_names);
    let mut synth_by_m: Vec<(usize, Vec<Agg>)> = Vec::new();
    for &m in &[24usize, 32, 48, 64] {
        let mut aggs_m = mk_aggs(&arm_names);
        for seed in 201..201 + nseeds {
            for exact in [true, false] {
                if exact && seed != 201 {
                    continue;
                }
                let c = synth_case(m, 1.15, seed, exact);
                for (which, p0) in [("far", &c.p0_far), ("near", &c.p0_near)] {
                    let _ = which;
                    run_ab(&c.label, &c.x, &c.y, p0, &c.truth, &model, &mut aggs_m, false);
                }
            }
        }
        // merge into synth_aggs
        for (i, a) in aggs_m.iter().enumerate() {
            let t = &mut synth_aggs[i];
            t.tot_base += a.tot_base;
            t.tot_arm += a.tot_arm;
            t.ratios.extend(a.ratios.iter().copied());
            t.gate_base += a.gate_base;
            t.gate_arm += a.gate_arm;
            t.resc += a.resc;
            t.lost += a.lost;
            t.n += a.n;
        }
        synth_by_m.push((m, aggs_m));
    }

    let print_agg = |title: &str, aggs: &[Agg]| {
        println!("{title}");
        for a in aggs {
            println!(
                "  {:<8} n={:>3} total-ratio {:.3}x median-ratio {:.3}x geomean-ratio {:.3}x gate {}/{} (base {}) rescues {} losses {}",
                a.name,
                a.n,
                a.tot_base / a.tot_arm.max(1e-9),
                median(&a.ratios),
                {
                    let g: f64 = a.ratios.iter().map(|r| r.ln()).sum::<f64>() / a.ratios.len().max(1) as f64;
                    g.exp()
                },
                a.gate_arm,
                a.n,
                a.gate_base,
                a.resc,
                a.lost
            );
        }
    };
    println!("\n== AGGREGATES ==");
    for (m, aggs) in &synth_by_m {
        print_agg(&format!("Synthetic m={m} (near+far, exact+seeds):"), aggs);
    }
    print_agg("NIST Lanczos1-3 (6 cases):", &nist_aggs);
    print_agg("Synthetic m=24..64 pooled:", &synth_aggs);
    println!("\nDONE pronycheap");
}
