//! Stacking test: does lin-init (steps lever) x multigrid ladder
//! (per-step-cost lever) clear 2x, or do the levers overlap/saturate?
//! Both levers were measured separately in Round 3 (see
//! docs/plans/TRIG_APPROX_EXPLORATION.md): (1) in-driver lin-init
//! (`FitOptions.linear_init`, feature `lin-init`) on coupled_tanh:
//! suite total-wall 2.12x, median 1.63x, S unchanged; (2) multigrid
//! coarse-to-fine ladder stride 8->4->2->full: coupled_tanh m=5000
//! 1.44x, large-m few-step classes 2.2-3.9x. They act on different
//! costs in principle (number of full steps vs cost of each step).
//!
//! Configs (coupled_tanh): A default; B linear_init; C multigrid
//! ladder (B8 allocation copied from multigrid.rs: stride 8 for B/8,
//! stride 4 for B/8, stride 2 for B/8, full for 5B/8; unused stage
//! time rolls forward, overshoot deducted, subset construction timed,
//! warm-started between stages, equal total budget B); D linear_init
//! + multigrid (linear_init on EVERY ladder stage fit call, so the
//! coarse stages also pay the probe+solve inside their slice of B and
//! the loss guard compares against the warm start inherited from the
//! previous stage). Diagnostic D2 (extra, NOT part of the
//! pre-registered verdict): lin only on the FIRST (stride-8) stage,
//! plain warm-started stages after -- the best-case stack placement,
//! a ceiling probe against the objection that D wastefully repeats
//! the probe. E spectral_init is SKIPPED for coupled_tanh: its
//! params are link amplitudes t_k (no b_i angular-frequency/decay
//! params for the spectral estimator to fill).
//!
//! F section (sin/exp mixtures, p=8 only, requires the `spectralinit`
//! feature in addition to `lininit`; skipped with a note otherwise):
//! A default, B linear_init, E spectral_init (b_i indices 1,3,5,7),
//! F linear_init + spectral_init (driver applies spectral first, then
//! the lin candidate guard compares against the spectral start).
//!
//! Protocol (coupled_tanh): p in {8,32,64,99}; m in {max(64,4p), 512,
//! 2000}; x = linspace(0,1,m); design cos(k*pi*x)/sqrt(p),
//! f = tanh(sum_k t_k cos(k*pi*x)/sqrt(p)); truth U[-1.5,1.5]^p;
//! far start = independent U[-1.5,1.5]^p draw; near start =
//! truth + 0.05*3.0*N(0,1) (generator order truth,far,near as in
//! tanhinit.rs, so tt/p0 are m-independent and paired across m);
//! seeds 201..=210 (10); budgets 5/25 ms; REPS interleaved reps per
//! (seed,budget,config) (env STACKBENCH_REPS, default 5; rep outer,
//! config inner); per-seed record = median-wall rep (as in
//! lininit.rs); wall includes Data/subset construction and, for B/D,
//! the in-fit lin probes+solve; final full-data loss is re-evaluated
//! untimed via Problem after the timed wall is captured.
//! Gate (task definition, rep-level and per-seed-record level):
//! full loss <= 1e-16 AND param err <= 1e-4. For coupled_tanh the
//! ordered max|dtheta| is valid (well-conditioned design, no
//! permutation symmetry); for mixtures best-permutation error with
//! the sin sign-flip orbit (copied from multigrid.rs).
//!
//! 2x CRITERION (pre-registered here, before any run):
//!   Primary class: coupled_tanh FAR starts, p>=32, m=max(64,4p)
//!     (the pooled lin-init class where 2.12x total-wall was
//!     measured), pooled over p={32,64,99} x 10 seeds = 30 records
//!     per config per budget. Statistic: total-wall ratio A/D
//!     (sum of per-seed median walls) and median-wall ratio.
//!   Secondary class: coupled_tanh FAR starts, m=2000, all p
//!     (40 records), same statistics -- the dimension where
//!     multigrid per-step savings have room to act.
//!   "Clears 2x" = A/D total-wall >= 2.0 in the class (per budget);
//!   "with margin" = >= 2.5. Overlap diagnostics printed per pool:
//!     steps per config, incremental D/B (multigrid on top of lin)
//!     and D/C (lin on top of multigrid), and the multiplicative
//!     prediction (A/B)*(A/C) on total-wall vs measured A/D
//!     (saturation factor = measured/predicted; <1 = overlap,
//!     ~1 = independent, >1 = synergy).
//! Build/run: cargo run --release --offline --features lininit
//!   --manifest-path bench/trigexplore/fitbench/Cargo.toml
//!   --bin stackbench   (add ,spectralinit for the F section)
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::time::Instant;

use symbfitrs::problem::Problem;
#[cfg(feature = "lininit")]
use symbfitrs::{compile, Data, FitOptions, Model};

const GATE_LOSS: f64 = 1e-16;
const GATE_PERR: f64 = 1e-4;

// --------------------------------------------------------------- utilities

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

fn median_finite(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn max_dtheta(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max)
}

// ------------------------------------------------------------------- cases

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    CoupledOrdered,
    SinMix(usize),
    ExpMix(usize),
}

struct Case {
    label: String,
    expr: String,
    names: Option<Vec<String>>,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    tt: Vec<f64>,
    kind: Kind,
}

/// Copied from fitbench main.rs / tanhinit.rs (coupled_tanh), with m and
/// start explicit. RNG draw order truth -> far -> near matches
/// tanhinit.rs exactly, so draws are m-independent.
fn coupled_tanh_case(p: usize, m: usize, near: bool, seed: u64) -> Case {
    let x = linspace(m, 0.0, 1.0);
    let sqrtp = (p as f64).sqrt();
    let mut rng = Rng(seed);
    let tt: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
    let far: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
    let near_start: Vec<f64> = tt.iter().map(|&t| t + 0.05 * 3.0 * rng.normal()).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let z: f64 = (0..p)
                .map(|k| tt[k] * (k as f64 * std::f64::consts::PI * xi).cos())
                .sum::<f64>()
                / sqrtp;
            z.tanh()
        })
        .collect();
    let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
    let terms: Vec<String> = (0..p)
        .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * std::f64::consts::PI))
        .collect();
    let expr = format!("tanh(({terms})/{:.17e})", sqrtp, terms = terms.join("+"));
    Case {
        label: format!("coupled_tanh p={p} m={m} {}", if near { "near" } else { "far" }),
        expr,
        names: Some(names),
        x,
        y,
        p0: if near { near_start } else { far },
        tt,
        kind: Kind::CoupledOrdered,
    }
}

/// Copied from fitbench main.rs (sin_mixture), m explicit.
fn sin_mixture_case(p: usize, near: bool, seed: u64, m: usize) -> Case {
    let k = p / 2;
    let odd = p % 2 == 1;
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let mut tt = Vec::new();
    let mut expr = String::new();
    for i in 0..k {
        let a = if rng.next() < 0.5 { -1.0 } else { 1.0 } * rng.range(0.5, 1.5);
        let b = 1.0 + (4.0 * std::f64::consts::PI - 1.0) * (i as f64 + rng.next()) / k as f64;
        tt.push(a);
        tt.push(b);
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*sin(b{i}*x)"));
    }
    if odd {
        tt.push(rng.range(-0.5, 0.5));
        if k > 0 {
            expr.push('+');
        }
        expr.push_str("c");
    }
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let mut s = if odd { *tt.last().unwrap() } else { 0.0 };
            for i in 0..k {
                s += tt[2 * i] * (tt[2 * i + 1] * xi).sin();
            }
            s
        })
        .collect();
    let p0: Vec<f64> = if near {
        tt.iter()
            .enumerate()
            .map(|(j, &t)| {
                let width = if j % 2 == 0 && !(odd && j == p - 1) {
                    3.0
                } else if odd && j == p - 1 {
                    1.0
                } else {
                    4.0 * std::f64::consts::PI - 1.0
                };
                t + 0.05 * width * rng.normal()
            })
            .collect()
    } else {
        tt.iter()
            .enumerate()
            .map(|(j, _)| {
                if odd && j == p - 1 {
                    rng.range(-0.5, 0.5)
                } else if j % 2 == 0 {
                    rng.range(-1.5, 1.5)
                } else {
                    rng.range(1.0, 4.0 * std::f64::consts::PI)
                }
            })
            .collect()
    };
    Case {
        label: format!("sinmix p={p} {}", if near { "near" } else { "far" }),
        expr,
        names: None,
        x,
        y,
        p0,
        tt,
        kind: Kind::SinMix(k),
    }
}

/// Copied from fitbench main.rs (exp_mixture), m explicit.
fn exp_mixture_case(p: usize, near: bool, seed: u64, m: usize) -> Case {
    let k = p / 2;
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let mut tt = Vec::new();
    let mut expr = String::new();
    for i in 0..k {
        let a = rng.range(0.5, 1.5);
        let b = (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + rng.next()) / k as f64).exp();
        tt.push(a);
        tt.push(b);
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*exp(-b{i}*x)"));
    }
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| (0..k).map(|i| tt[2 * i] * (-tt[2 * i + 1] * xi).exp()).sum())
        .collect();
    let p0: Vec<f64> = if near {
        tt.iter()
            .enumerate()
            .map(|(j, &t)| t + 0.05 * (if j % 2 == 0 { 1.0 } else { 5.7 }) * rng.normal())
            .collect()
    } else {
        tt.iter()
            .enumerate()
            .map(|(j, _)| if j % 2 == 0 { rng.range(0.5, 1.5) } else { rng.range(0.3, 6.0) })
            .collect()
    };
    Case {
        label: format!("expmix p={p} {}", if near { "near" } else { "far" }),
        expr,
        names: None,
        x,
        y,
        p0,
        tt,
        kind: Kind::ExpMix(k),
    }
}

// ------------------------------------------------------------ param errors

fn permutations(k: usize) -> Vec<Vec<usize>> {
    fn rec(prefix: &mut Vec<usize>, rest: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if rest.is_empty() {
            out.push(prefix.clone());
            return;
        }
        for i in 0..rest.len() {
            let v = rest.remove(i);
            prefix.push(v);
            rec(prefix, rest, out);
            prefix.pop();
            rest.insert(i, v);
        }
    }
    let mut out = Vec::new();
    rec(&mut Vec::new(), &mut (0..k).collect(), &mut out);
    out
}

/// Copied from multigrid.rs mix_err (flip_orbit only for sin).
fn mix_err(k: usize, params: &[f64], tt: &[f64], flip_orbit: bool) -> f64 {
    if params.len() < 2 * k || tt.len() < 2 * k {
        return f64::INFINITY;
    }
    let comp = |i: usize, j: usize| -> f64 {
        let (a, b) = (params[2 * i], params[2 * i + 1]);
        let (ta, tb) = (tt[2 * j], tt[2 * j + 1]);
        let same = (a - ta).abs().max((b - tb).abs());
        if flip_orbit {
            same.min((a + ta).abs().max((b + tb).abs()))
        } else {
            same
        }
    };
    let extra = if params.len() == 2 * k + 1 && tt.len() == 2 * k + 1 {
        (params[2 * k] - tt[2 * k]).abs()
    } else {
        0.0
    };
    if k <= 7 {
        let mut best = f64::INFINITY;
        for perm in permutations(k) {
            let mut e = extra;
            for i in 0..k {
                e = e.max(comp(i, perm[i]));
            }
            best = best.min(e);
        }
        best
    } else {
        let mut used_e = vec![false; k];
        let mut used_t = vec![false; k];
        let mut worst = extra;
        for _ in 0..k {
            let mut best = (f64::INFINITY, 0usize, 0usize);
            for i in 0..k {
                if used_e[i] {
                    continue;
                }
                for j in 0..k {
                    if used_t[j] {
                        continue;
                    }
                    let e = comp(i, j);
                    if e < best.0 {
                        best = (e, i, j);
                    }
                }
            }
            worst = worst.max(best.0);
            used_e[best.1] = true;
            used_t[best.2] = true;
        }
        worst
    }
}

fn param_err(c: &Case, params: &[f64]) -> f64 {
    if params.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    match c.kind {
        Kind::CoupledOrdered => max_dtheta(params, &c.tt),
        Kind::SinMix(k) => mix_err(k, params, &c.tt, true),
        Kind::ExpMix(k) => mix_err(k, params, &c.tt, false),
    }
}

// ------------------------------------------------------------------- configs

#[derive(Clone, Copy, PartialEq, Debug)]
enum Cfg {
    A,
    B,
    C,
    D,
    D2,
    E,
    F,
}

impl Cfg {
    fn label(self) -> &'static str {
        match self {
            Cfg::A => "A",
            Cfg::B => "B",
            Cfg::C => "C",
            Cfg::D => "D",
            Cfg::D2 => "D2",
            Cfg::E => "E",
            Cfg::F => "F",
        }
    }
    fn lin(self) -> bool {
        matches!(self, Cfg::B | Cfg::D | Cfg::F)
    }
    fn ladder(self) -> bool {
        matches!(self, Cfg::C | Cfg::D | Cfg::D2)
    }
    /// Lin flag for a specific ladder stage (D2: first stage only).
    fn lin_at_stage(self, stage_idx: usize) -> bool {
        match self {
            Cfg::D2 => stage_idx == 0,
            _ => self.lin(),
        }
    }
    fn spec(self) -> bool {
        matches!(self, Cfg::E | Cfg::F)
    }
}

#[cfg(feature = "lininit")]
#[allow(unused_mut)]
fn make_opts(budget_ms: f64, linear: bool, spec: Option<Vec<usize>>) -> FitOptions {
    let mut o = FitOptions {
        budget_ms,
        linear_init: linear,
        ..Default::default()
    };
    #[cfg(feature = "spectralinit")]
    {
        o.spectral_init = spec;
    }
    #[cfg(not(feature = "spectralinit"))]
    {
        let _ = spec;
    }
    o
}

#[cfg(feature = "lininit")]
fn full_loss(prob: &mut Problem, params: &[f64]) -> f64 {
    if params.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let mut out = vec![0.0; prob.m];
    let sse = prob.residual(params, &mut out);
    prob.loss(sse)
}

#[cfg(feature = "lininit")]
#[derive(Clone)]
struct RepOut {
    wall: f64,
    steps: usize,
    nfev: usize,
    loss_full: f64,
    perr: f64,
    gate: bool,
}

#[cfg(feature = "lininit")]
fn subset_data(c: &Case, stride: usize, start: &[f64]) -> Data {
    let xs: Vec<f64> = (0..c.x.len()).step_by(stride).map(|i| c.x[i]).collect();
    let ys: Vec<f64> = (0..c.y.len()).step_by(stride).map(|i| c.y[i]).collect();
    Data {
        x: vec![xs],
        y: ys,
        w: None,
        p0: Some(start.to_vec()),
    }
}

/// One timed rep. Ladder logic copied from multigrid.rs B8 (allocations
/// B/8, B/8, B/8, 5B/8; carry roll-forward; subset build inside wall).
#[cfg(feature = "lininit")]
fn run_once(
    model: &Model,
    c: &Case,
    cfg: Cfg,
    budget: f64,
    prob_full: &mut Problem,
    spec_idx: Option<&[usize]>,
) -> RepOut {
    let spec_opt: Option<Vec<usize>> = if cfg.spec() {
        spec_idx.map(|s| s.to_vec())
    } else {
        None
    };
    let t0 = Instant::now();
    let mut steps = 0usize;
    let mut nfev = 0usize;
    let mut final_params = c.p0.clone();
    if cfg.ladder() {
        let mut start = c.p0.clone();
        let mut carry = 0.0f64;
        for (stage_idx, &(stride, nominal)) in [
            (8usize, budget / 8.0),
            (4, budget / 8.0),
            (2, budget / 8.0),
            (1, 5.0 * budget / 8.0),
        ]
        .iter()
        .enumerate()
        {
            let elapsed = t0.elapsed().as_secs_f64() * 1e3;
            let remaining = budget - elapsed;
            if remaining <= 0.03 {
                break;
            }
            let alloc = (nominal + carry).clamp(0.01, remaining.max(0.01));
            let ts = Instant::now();
            let data = subset_data(c, stride, &start);
            let build_ms = ts.elapsed().as_secs_f64() * 1e3;
            let fit_budget = (alloc - build_ms).clamp(0.01, alloc.max(0.01));
            let opts = make_opts(fit_budget, cfg.lin_at_stage(stage_idx), spec_opt.clone());
            match model.fit(data, &opts) {
                Ok(r) => {
                    let wall = ts.elapsed().as_secs_f64() * 1e3;
                    carry = alloc - wall;
                    steps += r.steps;
                    nfev += r.nfev;
                    start = r.params.clone();
                    final_params = r.params;
                }
                Err(_) => break,
            }
        }
    } else {
        let data = Data {
            x: vec![c.x.clone()],
            y: c.y.clone(),
            w: None,
            p0: Some(c.p0.clone()),
        };
        let opts = make_opts(budget, cfg.lin(), spec_opt);
        if let Ok(r) = model.fit(data, &opts) {
            steps = r.steps;
            nfev = r.nfev;
            final_params = r.params;
        }
    }
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    // Untimed diagnostics after wall capture.
    let loss_full = full_loss(prob_full, &final_params);
    let perr = param_err(c, &final_params);
    let gate = loss_full <= GATE_LOSS && perr <= GATE_PERR;
    RepOut {
        wall,
        steps,
        nfev,
        loss_full,
        perr,
        gate,
    }
}

// ------------------------------------------------------------------ records

#[cfg(feature = "lininit")]
#[derive(Clone)]
struct SeedRec {
    med_wall: f64,
    steps: f64,
    nfev: f64,
    loss: f64,
    perr: f64,
    gate: bool,
}

#[cfg(feature = "lininit")]
fn seed_rec(reps: &[RepOut]) -> SeedRec {
    let med_wall = median_finite(reps.iter().map(|r| r.wall).collect());
    let r = reps
        .iter()
        .find(|r| (r.wall - med_wall).abs() < 1e-12)
        .unwrap_or(&reps[reps.len() / 2]);
    SeedRec {
        med_wall,
        steps: r.steps as f64,
        nfev: r.nfev as f64,
        loss: r.loss_full,
        perr: r.perr,
        gate: r.gate,
    }
}

#[cfg(feature = "lininit")]
#[derive(Clone)]
struct CellAgg {
    recs: Vec<SeedRec>,
}

#[cfg(feature = "lininit")]
impl CellAgg {
    fn med_wall(&self) -> f64 {
        median_finite(self.recs.iter().map(|r| r.med_wall).collect())
    }
    fn total_wall(&self) -> f64 {
        self.recs.iter().map(|r| r.med_wall).sum()
    }
    fn med_wall_succ(&self) -> Option<f64> {
        let v: Vec<f64> = self.recs.iter().filter(|r| r.gate).map(|r| r.med_wall).collect();
        if v.len() >= 3 {
            Some(median_finite(v))
        } else {
            None
        }
    }
    fn med_steps(&self) -> f64 {
        median_finite(self.recs.iter().map(|r| r.steps).collect())
    }
    fn med_nfev(&self) -> f64 {
        median_finite(self.recs.iter().map(|r| r.nfev).collect())
    }
    fn med_loss(&self) -> f64 {
        median_finite(self.recs.iter().map(|r| r.loss).collect())
    }
    fn med_perr(&self) -> f64 {
        median_finite(self.recs.iter().map(|r| r.perr).collect())
    }
    fn gate_n(&self) -> usize {
        self.recs.iter().filter(|r| r.gate).count()
    }
}

#[cfg(feature = "lininit")]
struct CellResult {
    #[allow(dead_code)]
    p: usize,
    #[allow(dead_code)]
    m: usize,
    near: bool,
    budget: f64,
    aggs: Vec<CellAgg>, // aligned with the section's cfg list
}

#[cfg(feature = "lininit")]
fn ratio_str(num_agg: &CellAgg, den_agg: &CellAgg) -> String {
    let lt = num_agg.total_wall();
    let rt = den_agg.total_wall();
    let lm = num_agg.med_wall();
    let rm = den_agg.med_wall();
    if rt > 0.0 && lt > 0.0 && rt.is_finite() && lt.is_finite() {
        format!(
            "total {:.2}x, median {:.2}x",
            lt / rt,
            if rm > 0.0 { lm / rm } else { f64::NAN }
        )
    } else {
        "n/a".to_string()
    }
}

#[cfg(feature = "lininit")]
fn print_pool(title: &str, cfgs: &[Cfg], pooled: &[CellAgg], budget: f64, stack_idx: Option<usize>) {
    if pooled.first().map_or(true, |a| a.recs.is_empty()) {
        println!("-- {title} B={budget:.0}ms (no records; skipped in smoke/empty pool) --\n");
        return;
    }
    println!("-- {title} B={budget:.0}ms (pooled records/cfg = {}) --", pooled.first().map(|a| a.recs.len()).unwrap_or(0));
    for (i, cfg) in cfgs.iter().enumerate() {
        let a = &pooled[i];
        println!(
            "  {:<2} medwall {:9.3} totalwall {:10.3} medsteps {:>7.0} mednfev {:>7.0} medloss {:10.2e} medperr {:9.2e} gate {}/{} succmed {}",
            cfg.label(),
            a.med_wall(),
            a.total_wall(),
            a.med_steps(),
            a.med_nfev(),
            a.med_loss(),
            a.med_perr(),
            a.gate_n(),
            a.recs.len(),
            a.med_wall_succ()
                .map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "n/a".into()),
        );
    }
    let base = &pooled[0];
    for (i, cfg) in cfgs.iter().enumerate().skip(1) {
        println!("  A/{}: total/median ratio {}", cfg.label(), ratio_str(base, &pooled[i]));
    }
    // Overlap diagnostics for the stacked config (D idx 3 in coupled
    // section; F idx 3 in mixtures section). Predicted multiplicative
    // total-wall ratio = (A/B)*(A/C) resp. (A/B)*(A/E).
    if let Some(si) = stack_idx {
        if pooled.len() > si && si >= 3 {
            let (a, b, c, d) = (
                base.total_wall(),
                pooled[1].total_wall(),
                pooled[2].total_wall(),
                pooled[si].total_wall(),
            );
            if a > 0.0 && b > 0.0 && c > 0.0 && d > 0.0 {
                let pred = (a / b) * (a / c);
                let meas = a / d;
                let sat = meas / pred;
                println!(
                    "  OVERLAP A/{} measured {:.2}x vs multiplicative prediction (A/B)x(A/{}) = {:.2}x -> saturation {:.2} (1=independent, <1=overlap, >1=synergy); steps A/B/{}/{} = {:.0}/{:.0}/{:.0}/{:.0}; incremental speedup {}/vsB (wallB/wall{}) {:.2}x, {}/vs{} (wall{}/wall{}) {:.2}x (total-wall)",
                    cfgs[si].label(),
                    meas,
                    cfgs[2].label(),
                    pred,
                    sat,
                    cfgs[2].label(),
                    cfgs[si].label(),
                    base.med_steps(),
                    pooled[1].med_steps(),
                    pooled[2].med_steps(),
                    pooled[si].med_steps(),
                    cfgs[si].label(),
                    cfgs[si].label(),
                    b / d,
                    cfgs[si].label(),
                    cfgs[2].label(),
                    cfgs[2].label(),
                    cfgs[si].label(),
                    c / d,
                );
            }
        }
        if let Some(d) = pooled.get(si) {
            let tr = ratio_str(base, d);
            let meas_total = if d.total_wall() > 0.0 {
                base.total_wall() / d.total_wall()
            } else {
                f64::NAN
            };
            let verdict = if meas_total >= 2.5 {
                "CLEARS 2x WITH MARGIN (>=2.5x total-wall)"
            } else if meas_total >= 2.0 {
                "clears 2x but WITHOUT margin (2.0-2.5x total-wall)"
            } else {
                "DOES NOT clear 2x (total-wall <2.0x)"
            };
            println!(
                "  VERDICT[{title} B={budget:.0}ms] A/{} {} -> {verdict}",
                cfgs[si].label(),
                tr
            );
        }
    }
    println!();
}

// ------------------------------------------------------------ coupled section

#[cfg(feature = "lininit")]
fn run_coupled(reps: usize, smoke: bool) -> Vec<CellResult> {
    let ps: Vec<usize> = if smoke { vec![8] } else { vec![8, 32, 64, 99] };
    let seeds: Vec<u64> = if smoke {
        (201..=203).collect()
    } else {
        (201..=210).collect()
    };
    let budgets = [5.0f64, 25.0];
    let cfgs = [Cfg::A, Cfg::B, Cfg::C, Cfg::D, Cfg::D2];
    println!("== coupled_tanh: A default | B linear_init | C multigrid B8 ladder | D linear_init+multigrid (lin on every stage) | D2 diagnostic lin-first-stage-only+ladder ==");
    println!("p={ps:?} m in {{max(64,4p),512,2000}} (smoke={smoke}), seeds {}..={} ({}), budgets 5/25 ms, {reps} interleaved reps/seed-budget-config", seeds.first().copied().unwrap_or(0), seeds.last().copied().unwrap_or(0), seeds.len());
    println!("E spectral_init SKIPPED here: coupled_tanh has no b_i frequency/decay params (all t_k are link amplitudes).");
    println!("gate: full loss <= {GATE_LOSS:.0e} AND ordered max|dtheta| <= {GATE_PERR:.0e}; per-seed record = median-wall rep.\n");

    // key: (p, m, near, budget_bits)
    let mut store: BTreeMap<(usize, usize, bool, u64, usize), Vec<SeedRec>> = BTreeMap::new();
    let t_all = Instant::now();

    for &p in &ps {
        // One compiled model per p (expr identical across m/seed/start).
        let probe = coupled_tanh_case(p, 64.max(4 * p), false, seeds[0]);
        let model = compile(&probe.expr, &["x".to_string()], probe.names.as_deref())
            .expect("compile coupled_tanh");
        let ms: Vec<usize> = if smoke {
            vec![64.max(4 * p)]
        } else {
            vec![64.max(4 * p), 512, 2000]
        };
        for &m in &ms {
            for &near in &[false, true] {
                for &seed in &seeds {
                    let case = coupled_tanh_case(p, m, near, seed);
                    let mut prob = Problem::new(&model, vec![case.x.clone()], case.y.clone(), None)
                        .expect("problem coupled_tanh");
                    // Untimed warmup from truth (caches/code paths), same for all cfgs.
                    let _ = model.fit(
                        Data {
                            x: vec![case.x.clone()],
                            y: case.y.clone(),
                            w: None,
                            p0: Some(case.tt.clone()),
                        },
                        &make_opts(200.0, false, None),
                    );
                    for &budget in &budgets {
                        let mut per_cfg: Vec<Vec<RepOut>> = cfgs.iter().map(|_| Vec::new()).collect();
                        for _rep in 0..reps {
                            for (ci, &cfg) in cfgs.iter().enumerate() {
                                per_cfg[ci].push(run_once(&model, &case, cfg, budget, &mut prob, None));
                            }
                        }
                        for (ci, reps_v) in per_cfg.iter().enumerate() {
                            store
                                .entry((p, m, near, budget.to_bits(), ci))
                                .or_default()
                                .push(seed_rec(reps_v));
                        }
                    }
                }
                println!(
                    "[coupled p={p} m={m} {} done, elapsed {:.1}s]",
                    if near { "near" } else { "far" },
                    t_all.elapsed().as_secs_f64()
                );
            }
        }
    }

    // Deterministic cell print in BTreeMap order (p,m,far<near,budget,cfg).
    let mut cells: Vec<CellResult> = Vec::new();
    let mut keys: Vec<(usize, usize, bool, u64)> = Vec::new();
    for k in store.keys() {
        let kk = (k.0, k.1, k.2, k.3);
        if !keys.contains(&kk) {
            keys.push(kk);
        }
    }
    for (p, m, near, bbits) in &keys {
        let budget = f64::from_bits(*bbits);
        let aggs: Vec<CellAgg> = (0..cfgs.len())
            .map(|ci| CellAgg {
                recs: store.get(&(*p, *m, *near, *bbits, ci)).cloned().unwrap_or_default(),
            })
            .collect();
        print!("coupled p={p} m={m} {} B={budget:.0}ms", if *near { "near" } else { "far" });
        for (ci, cfg) in cfgs.iter().enumerate() {
            let a = &aggs[ci];
            print!(
                " | {} medw {:.3} tot {:.3} st {:.0} gate {}/{}",
                cfg.label(),
                a.med_wall(),
                a.total_wall(),
                a.med_steps(),
                a.gate_n(),
                a.recs.len()
            );
        }
        println!();
        // ratios vs A on one summary line per cell
        for (ci, cfg) in cfgs.iter().enumerate().skip(1) {
            println!(
                "    A/{} total {:.3} ({:.2}x) median {:.3} ({:.2}x) medloss {:.2e} medperr {:.2e} mednfev {:.0} succmed {}",
                cfg.label(),
                aggs[ci].total_wall(),
                aggs[0].total_wall() / aggs[ci].total_wall().max(1e-12),
                aggs[ci].med_wall(),
                aggs[0].med_wall() / aggs[ci].med_wall().max(1e-12),
                aggs[ci].med_loss(),
                aggs[ci].med_perr(),
                aggs[ci].med_nfev(),
                aggs[ci]
                    .med_wall_succ()
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "n/a".into()),
            );
        }
        cells.push(CellResult {
            p: *p,
            m: *m,
            near: *near,
            budget,
            aggs,
        });
    }
    println!();
    cells
}

#[cfg(feature = "lininit")]
fn pool_cells<F>(cells: &[CellResult], idx: usize, pred: F) -> CellAgg
where
    F: Fn(&CellResult) -> bool,
{
    let mut recs = Vec::new();
    for c in cells.iter().filter(|c| pred(c)) {
        recs.extend(c.aggs[idx].recs.iter().cloned());
    }
    CellAgg { recs }
}

#[cfg(feature = "lininit")]
fn print_coupled_pools(cells: &[CellResult]) {
    let cfgs = [Cfg::A, Cfg::B, Cfg::C, Cfg::D, Cfg::D2];
    println!("== coupled_tanh pooled classes (pre-registered 2x classes marked *) ==");
    for &budget in &[5.0f64, 25.0] {
        // * PRIMARY: far, p>=32, m=max(64,4p)
        let pooled: Vec<CellAgg> = (0..cfgs.len())
            .map(|i| {
                pool_cells(cells, i, |c| {
                    !c.near && c.p >= 32 && c.m == 64usize.max(4 * c.p) && c.budget == budget
                })
            })
            .collect();
        print_pool(
            "*PRIMARY far p>=32 m=max(64,4p)",
            &cfgs,
            &pooled,
            budget,
            Some(3),
        );
        // * SECONDARY: far, m=2000, all p
        let pooled: Vec<CellAgg> = (0..cfgs.len())
            .map(|i| pool_cells(cells, i, |c| !c.near && c.m == 2000 && c.budget == budget))
            .collect();
        print_pool("*SECONDARY far m=2000 all-p", &cfgs, &pooled, budget, Some(3));
        // Near counterpart of primary (diagnostic, no verdict emphasis beyond print)
        let pooled: Vec<CellAgg> = (0..cfgs.len())
            .map(|i| {
                pool_cells(cells, i, |c| {
                    c.near && c.p >= 32 && c.m == 64usize.max(4 * c.p) && c.budget == budget
                })
            })
            .collect();
        print_pool("near p>=32 m=max(64,4p) (diagnostic)", &cfgs, &pooled, budget, Some(3));
        // All far cells (all p, all m)
        let pooled: Vec<CellAgg> = (0..cfgs.len())
            .map(|i| pool_cells(cells, i, |c| !c.near && c.budget == budget))
            .collect();
        print_pool("all far cells (all p,m)", &cfgs, &pooled, budget, Some(3));
        // Large-m per-p spot pools: far m=512 and m=2000 at p=8 (multigrid-favourable shape)
        for &mm in &[512usize, 2000] {
            let pooled: Vec<CellAgg> = (0..cfgs.len())
                .map(|i| pool_cells(cells, i, |c| !c.near && c.p == 8 && c.m == mm && c.budget == budget))
                .collect();
            if !pooled[0].recs.is_empty() {
                print_pool(&format!("far p=8 m={mm}"), &cfgs, &pooled, budget, Some(3));
            }
        }
    }
}

// ------------------------------------------------------------ mixture section

#[cfg(all(feature = "lininit", feature = "spectralinit"))]
fn run_mixtures(reps: usize, smoke: bool) {
    println!("== F section: sin/exp mixtures p=8, A default | B linear_init | E spectral_init | F linear_init+spectral_init ==");
    println!("(spectralinit feature present; F = both flags, driver applies spectral first, lin guard second)\n");
    let seeds: Vec<u64> = if smoke { (201..=203).collect() } else { (201..=210).collect() };
    let budgets = [5.0f64, 25.0];
    let cfgs = [Cfg::A, Cfg::B, Cfg::E, Cfg::F];
    let spec_idx: Vec<usize> = vec![1, 3, 5, 7]; // b_i for k=4, p=8
    let mut store: BTreeMap<(usize, bool, u64, usize), Vec<SeedRec>> = BTreeMap::new();
    // fam: 0=sin, 1=exp
    for fam in 0..2usize {
        let mk = |near: bool, seed: u64| -> Case {
            if fam == 0 {
                sin_mixture_case(8, near, seed, 64)
            } else {
                exp_mixture_case(8, near, seed, 64)
            }
        };
        let probe = mk(false, seeds[0]);
        let model = compile(&probe.expr, &["x".to_string()], None).expect("compile mixture");
        for &near in &[false, true] {
            for &seed in &seeds {
                let case = mk(near, seed);
                let mut prob =
                    Problem::new(&model, vec![case.x.clone()], case.y.clone(), None).expect("problem mixture");
                let _ = model.fit(
                    Data {
                        x: vec![case.x.clone()],
                        y: case.y.clone(),
                        w: None,
                        p0: Some(case.tt.clone()),
                    },
                    &make_opts(200.0, false, None),
                );
                for &budget in &budgets {
                    let mut per_cfg: Vec<Vec<RepOut>> = cfgs.iter().map(|_| Vec::new()).collect();
                    for _rep in 0..reps {
                        for (ci, &cfg) in cfgs.iter().enumerate() {
                            per_cfg[ci].push(run_once(
                                &model,
                                &case,
                                cfg,
                                budget,
                                &mut prob,
                                Some(&spec_idx),
                            ));
                        }
                    }
                    for (ci, reps_v) in per_cfg.iter().enumerate() {
                        store
                            .entry((fam, near, budget.to_bits(), ci))
                            .or_default()
                            .push(seed_rec(reps_v));
                    }
                }
            }
        }
    }
    let fam_name = |f: usize| if f == 0 { "sinmix" } else { "expmix" };
    let mut keys: Vec<(usize, bool, u64)> = Vec::new();
    for k in store.keys() {
        let kk = (k.0, k.1, k.2);
        if !keys.contains(&kk) {
            keys.push(kk);
        }
    }
    let mut cells: Vec<CellResult> = Vec::new();
    let mut cell_titles: Vec<String> = Vec::new();
    for (fam, near, bbits) in &keys {
        let budget = f64::from_bits(*bbits);
        let aggs: Vec<CellAgg> = (0..cfgs.len())
            .map(|ci| CellAgg {
                recs: store.get(&(*fam, *near, *bbits, ci)).cloned().unwrap_or_default(),
            })
            .collect();
        print!(
            "{} p=8 {} B={budget:.0}ms",
            fam_name(*fam),
            if *near { "near" } else { "far" }
        );
        for (ci, cfg) in cfgs.iter().enumerate() {
            let a = &aggs[ci];
            print!(
                " | {} medw {:.3} tot {:.3} st {:.0} gate {}/{}",
                cfg.label(),
                a.med_wall(),
                a.total_wall(),
                a.med_steps(),
                a.gate_n(),
                a.recs.len()
            );
        }
        println!();
        cells.push(CellResult {
            p: 8,
            m: 64,
            near: *near,
            budget,
            aggs,
        });
        cell_titles.push(format!(
            "{} p=8 {} (F stacking)",
            fam_name(*fam),
            if *near { "near" } else { "far" }
        ));
    }
    println!();
    // Pooled per family/start/budget is the cell itself (10 seeds pooled).
    for (c, title) in cells.iter().zip(cell_titles.iter()) {
        print_pool(title, &cfgs, &c.aggs, c.budget, Some(3));
    }
}

#[cfg(all(feature = "lininit", not(feature = "spectralinit")))]
fn run_mixtures(_reps: usize, _smoke: bool) {
    println!("== F section SKIPPED: linear_init+spectral_init on sin/exp mixtures p=8 requires --features spectralinit in addition to lininit (specified run enables lininit only; FitOptions.spectral_init field absent). Rebuild with --features lininit,spectralinit to run E/F. ==");
    println!();
}

// ----------------------------------------------------------------------- main

#[cfg(not(feature = "lininit"))]
fn main() {
    println!("stackbench needs --features lininit (symbfitrs/lin-init)");
}

#[cfg(feature = "lininit")]
fn main() {
    let reps: usize = std::env::var("STACKBENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let smoke = std::env::var("STACKBENCH_SMOKE").is_ok();
    let t_all = Instant::now();
    println!("stackbench: lin-init x multigrid stacking (and lin x spectral where applicable).");
    println!("reps/seed-budget-config={reps} interleaved (env STACKBENCH_REPS), smoke={smoke} (env STACKBENCH_SMOKE).\n");
    let cells = run_coupled(reps, smoke);
    print_coupled_pools(&cells);
    run_mixtures(reps, smoke);
    println!("Done in {:.1}s. Primary 2x class: *PRIMARY far p>=32 m=max(64,4p) (see VERDICT lines).", t_all.elapsed().as_secs_f64());
}
