//! Hierarchical / coarse-to-fine (multigrid) fitting vs full-data control,
//! under an equal total wall budget B (5 ms and 25 ms). See
//! docs/plans/TRIG_APPROX_EXPLORATION.md Round 3 (gate: loss <= 1e-16 AND
//! param err <= 1e-4; over-polishing; VarPro).
//!
//! Idea: fit the SAME model on a strided subset of rows first (cheap tape
//! evals AND cheaper factorisations), then warm-start finer levels and
//! finally the full data. Unlike trial-sketching (rejected: nothing saved
//! per trial), coarse stages here are real full fits on fewer rows.
//!
//! Strategies (all nominal stage budgets sum to B; unused time from a stage
//! that converges early rolls forward to later stages, deadline overshoot
//! is deducted from later stages; wall is measured including subset-data
//! construction):
//!   A  control: full data, budget B.
//!   B  ladder: stride 4 for B/6, stride 2 for B/6, full for 4B/6.
//!   B8 variant: stride 8 for B/8, stride 4 for B/8, stride 2 for B/8,
//!      full for 5B/8.
//!   C  adaptive: probe with a full-data fit for B/6 from p0. If the probe
//!      full-data loss <= 1e-12, skip the ladder and continue full-data
//!      (5B/6) warm-started from the probe. Otherwise run the B ladder
//!      (stride 4 B/6, stride 2 B/6, full B/2) warm-started from the probe.
//!
//! Rows are taken at stride s with offset 0 (indices 0, s, 2s, ...). All
//! cases use linspace x, sorted; striding preserves that order, so subsets
//! are coarser grids on (almost) the same interval — the endpoint is dropped
//! when (m-1) % s != 0. Strides are fixed: the bench is deterministic apart
//! from wall-clock deadline jitter (same p0 every rep).
//!
//! Data are noise-free, so theta_true is also the exact optimum of every
//! coarse sub-problem: there is no coarse-model bias in the optimum, only
//! changed conditioning / basin structure / aliasing (striding multiplies
//! dx by s, dividing the Nyquist frequency by s).
//!
//! Gate success per rep: full-data loss <= 1e-16 AND param err <= 1e-4,
//! where param err is best-permutation (with the sinmix sign-flip orbit)
//! for sin mixtures, best term-permutation for the tanh mixture, and
//! orbit/phase-aware direct error for chirp/erf (equivalent representations
//! of the same function, cf. multistart.rs); direct max|dtheta| otherwise.
//! Final full loss and per-stage full losses are re-evaluated untimed via
//! symbfitrs::problem::Problem after the timed wall is captured.
//!
//! 2x criterion class (pre-registered): noise-free sin mixtures at p=10
//! (near = crawl showcase, far = hard start) — the many-step cases where
//! cheap coarse steps could plausibly traverse the flat valley 2x faster.
//! Few-step p=50 VarPro is the predicted-negative control class.
//! 7 reps per cell, interleaved by rep across strategies.
//!
//! Follow-up sections (same gate, fixed strides/seeds):
//!   S1 multi-seed: sinmix p=10 near, m=64, seeds 11..=20, A vs B8 @25ms —
//!      is the seed-11 B8 win (8.87ms, paired 2.78x) stable across seeds?
//!   S2 sweep: A vs B8 @25ms over families {sinmix, expmix, coupled_tanh}
//!      x p{4,10} and {damped (fitbench p=3 form), gaussian (gate-synthetic
//!      p=4 form)} x m{128,512,2000,5000}, near starts. One deterministic
//!      seed per (family,p), held fixed across m (tt/p0 draws are m-independent
//!      in these generators, so m is the only thing that varies within a row
//!      family). Per cell: paired median speedup over both-gate reps and
//!      whether median steps are unchanged (pure cost-per-step win).
//!      Driver-gate class: m>=2000 AND ceil(m/8) >= max(64, 8*k_nonlin).

use std::collections::HashMap;
use std::time::Instant;

use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

const C_THRESH: f64 = 1e-12;
const GATE_LOSS: f64 = 1e-16;
const GATE_PERR: f64 = 1e-4;
const REPS: usize = 7;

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

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    SinMix(usize),
    ExpMix(usize),
    TanhPerm,
    Chirp,
    ErfOrbit,
    Direct,
}

struct Case {
    name: String,
    expr: String,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    tt: Vec<f64>,
    kind: Kind,
    class: &'static str,
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// Copied from fitbench main.rs (sin_mixture), with m explicit (original
/// call sites pass max(64, 4p)); tt/p0 draws do not depend on m.
fn sin_mixture(p: usize, near: bool, seed: u64, m: usize) -> Case {
    let k = p / 2;
    let odd = p % 2 == 1;
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let mut theta_true = Vec::new();
    let mut expr = String::new();
    for i in 0..k {
        let a = if rng.next() < 0.5 { -1.0 } else { 1.0 } * rng.range(0.5, 1.5);
        let b = 1.0 + (4.0 * std::f64::consts::PI - 1.0) * (i as f64 + rng.next()) / k as f64;
        theta_true.push(a);
        theta_true.push(b);
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*sin(b{i}*x)"));
    }
    if odd {
        theta_true.push(rng.range(-0.5, 0.5));
        if k > 0 {
            expr.push('+');
        }
        expr.push_str("c");
    }
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let mut s = if odd { *theta_true.last().unwrap() } else { 0.0 };
            for i in 0..k {
                s += theta_true[2 * i] * (theta_true[2 * i + 1] * xi).sin();
            }
            s
        })
        .collect();
    let p0: Vec<f64> = if near {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                let width = if j % 2 == 0 && !(odd && j == p - 1) { 3.0 } else if odd && j == p - 1 { 1.0 } else { 4.0 * std::f64::consts::PI - 1.0 };
                t + 0.05 * width * rng.normal()
            })
            .collect()
    } else {
        theta_true
            .iter()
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
        name: format!("sinmix p={p} {}", if near { "near" } else { "far" }),
        expr,
        x,
        y,
        p0,
        tt: theta_true,
        kind: Kind::SinMix(k),
        class: if p <= 10 { "sinmix-p10-crawl" } else { "sinmix-p50-fewstep" },
    }
}

fn simple(name: &str, expr: &str, x: Vec<f64>, y: Vec<f64>, p0: Vec<f64>, tt: Vec<f64>, kind: Kind, class: &'static str) -> Case {
    Case { name: name.into(), expr: expr.into(), x, y, p0, tt, kind, class }
}

/// Copied from fitbench main.rs (exp_mixture), with m explicit.
fn exp_mixture(p: usize, near: bool, seed: u64, m: usize) -> Case {
    let k = p / 2;
    let odd = p % 2 == 1;
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let mut theta_true = Vec::new();
    let mut expr = String::new();
    for i in 0..k {
        let a = rng.range(0.5, 1.5);
        let b = (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + rng.next()) / k as f64).exp();
        theta_true.push(a);
        theta_true.push(b);
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*exp(-b{i}*x)"));
    }
    if odd {
        theta_true.push(rng.range(-0.5, 0.5));
        if k > 0 {
            expr.push('+');
        }
        expr.push_str("c");
    }
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let mut s = if odd { *theta_true.last().unwrap() } else { 0.0 };
            for i in 0..k {
                s += theta_true[2 * i] * (-theta_true[2 * i + 1] * xi).exp();
            }
            s
        })
        .collect();
    let p0: Vec<f64> = if near {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, &t)| t + 0.05 * (if j % 2 == 0 { 1.0 } else { 5.7 }) * rng.normal())
            .collect()
    } else {
        theta_true
            .iter()
            .enumerate()
            .map(|(j, _)| if j % 2 == 0 { rng.range(0.5, 1.5) } else { rng.range(0.3, 6.0) })
            .collect()
    };
    Case {
        name: format!("expmix p={p} {}", if near { "near" } else { "far" }),
        expr,
        x,
        y,
        p0,
        tt: theta_true,
        kind: Kind::ExpMix(k),
        class: "sweep",
    }
}

/// bench/suites CoupledTanh: tanh(sum_j theta_j cos(j*pi*x)/sqrt(p)) on
/// x in [0,1]; tt ~ U(-1.5,1.5), near = tt + 0.05*3.0*N(0,1) (suite NEAR_SCALE).
fn coupled_tanh(p: usize, m: usize, seed: u64) -> Case {
    let x = linspace(m, 0.0, 1.0);
    let mut rng = Rng(seed);
    let tt: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
    let p0: Vec<f64> = tt.iter().map(|&t| t + 0.05 * 3.0 * rng.normal()).collect();
    let c = 1.0 / (p as f64).sqrt();
    let mut expr = String::from("tanh(");
    for j in 0..p {
        if j > 0 {
            expr.push('+');
        }
        if j == 0 {
            expr.push_str(&format!("{c:.17}*t0"));
        } else {
            expr.push_str(&format!("{c:.17}*t{j}*cos({:.17}*x)", j as f64 * std::f64::consts::PI));
        }
    }
    expr.push(')');
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let s: f64 = tt
                .iter()
                .enumerate()
                .map(|(j, &t)| t * (j as f64 * std::f64::consts::PI * xi).cos())
                .sum::<f64>()
                * c;
            s.tanh()
        })
        .collect();
    simple("coupled_tanh", &expr, x, y, p0, tt, Kind::Direct, "sweep")
}

/// Gate-synthetic gaussian: a*exp(-b*(x-c)^2)+d, x in [0.05,2],
/// tt ~ U(0.3,1.7)^4, p0 = tt * U(0.87,1.13) per param (bench/gate/workload.py).
fn gaussian(m: usize, seed: u64) -> Case {
    let x = linspace(m, 0.05, 2.0);
    let mut rng = Rng(seed);
    let tt: Vec<f64> = (0..4).map(|_| rng.range(0.3, 1.7)).collect();
    let p0: Vec<f64> = tt.iter().map(|&t| t * rng.range(0.87, 1.13)).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&t| tt[0] * (-tt[1] * (t - tt[2]).powi(2)).exp() + tt[3])
        .collect();
    simple("gaussian", "a*exp(-b*(x-c)^2)+d", x, y, p0, tt, Kind::Direct, "sweep")
}

/// Fitbench damped oscillator (p=3 form), tt/p0 held fixed across m.
fn damped_m(m: usize) -> Case {
    let x = linspace(m, 0.0, 10.0);
    let tt = vec![0.8, 2.3, 0.4];
    let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
    simple("damped", "exp(-a*x)*sin(b*x)+c", x, y, vec![0.5, 1.5, 0.0], tt, Kind::Direct, "sweep")
}

// ---- parameter error -------------------------------------------------------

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

fn direct_err(params: &[f64], target: &[f64]) -> f64 {
    if params.len() != target.len() {
        return f64::INFINITY;
    }
    params.iter().zip(target).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max)
}

fn phase_err(params: &[f64], target: &[f64], phase_idx: &[usize]) -> f64 {
    if params.len() != target.len() {
        return f64::INFINITY;
    }
    (0..params.len())
        .map(|j| {
            let d = params[j] - target[j];
            if phase_idx.contains(&j) {
                d.sin().atan2(d.cos()).abs()
            } else {
                d.abs()
            }
        })
        .fold(0.0f64, f64::max)
}

fn mix_err(k: usize, params: &[f64], tt: &[f64], flip_orbit: bool) -> f64 {
    if params.len() < 2 * k || tt.len() < 2 * k {
        return f64::INFINITY;
    }
    let comp = |i: usize, j: usize| -> f64 {
        let (a, b) = (params[2 * i], params[2 * i + 1]);
        let (ta, tb) = (tt[2 * j], tt[2 * j + 1]);
        let same = (a - ta).abs().max((b - tb).abs());
        // (-a)sin(-bx) == a sin(bx); no such orbit for exp(-bx) mixtures.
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
        // exact best permutation (bottleneck)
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
        // greedy bottleneck assignment (k=25: 25! is not an option; the true
        // components are separated in b, so greedy is exact at gate scale)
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
        Kind::SinMix(k) => mix_err(k, params, &c.tt, true),
        Kind::ExpMix(k) => mix_err(k, params, &c.tt, false),
        Kind::Direct => direct_err(params, &c.tt),
        Kind::Chirp => {
            let alt = vec![-c.tt[0], c.tt[1], c.tt[2], c.tt[3] + std::f64::consts::PI];
            phase_err(params, &c.tt, &[3]).min(phase_err(params, &alt, &[3]))
        }
        Kind::ErfOrbit => {
            let alt = vec![-c.tt[0], -c.tt[1], -c.tt[2], c.tt[3], c.tt[4]];
            direct_err(params, &c.tt).min(direct_err(params, &alt))
        }
        Kind::TanhPerm => {
            let groups: [[usize; 2]; 2] = [[0, 1], [2, 3]];
            let mut best = f64::INFINITY;
            for perm in permutations(2) {
                let mut e = (params[4] - c.tt[4]).abs();
                for (gi, grp) in groups.iter().enumerate() {
                    let src = &groups[perm[gi]];
                    let same = grp.iter().zip(src.iter()).map(|(&tj, &sj)| (params[tj] - c.tt[sj]).abs()).fold(0.0f64, f64::max);
                    let neg = grp.iter().zip(src.iter()).map(|(&tj, &sj)| (params[tj] + c.tt[sj]).abs()).fold(0.0f64, f64::max);
                    e = e.max(same.min(neg));
                }
                best = best.min(e);
            }
            best
        }
    }
}

// ---- strategies ------------------------------------------------------------

fn subset_data(c: &Case, stride: usize, start: &[f64]) -> Data {
    let xs: Vec<f64> = (0..c.x.len()).step_by(stride).map(|i| c.x[i]).collect();
    let ys: Vec<f64> = (0..c.y.len()).step_by(stride).map(|i| c.y[i]).collect();
    Data { x: vec![xs], y: ys, w: None, p0: Some(start.to_vec()) }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Strat {
    A,
    B,
    B8,
    C,
}
impl Strat {
    fn label(self) -> &'static str {
        match self {
            Strat::A => "A",
            Strat::B => "B",
            Strat::B8 => "B8",
            Strat::C => "C",
        }
    }
}

struct Runner<'a> {
    model: &'a Model,
    case: &'a Case,
    t0: Instant,
    budget: f64,
    carry: f64,
    steps: usize,
    nfev: usize,
    stage_params: Vec<(usize, Vec<f64>)>,
}

impl<'a> Runner<'a> {
    fn elapsed(&self) -> f64 {
        self.t0.elapsed().as_secs_f64() * 1e3
    }

    /// One stage on strided rows. `nominal_ms` is this stage's slice of B;
    /// unused time rolls forward via `carry`. Returns None if no wall left.
    fn stage(&mut self, stride: usize, nominal_ms: f64, start: &[f64]) -> Option<FitResult> {
        let remaining = self.budget - self.elapsed();
        if remaining <= 0.03 {
            return None;
        }
        let alloc = (nominal_ms + self.carry).clamp(0.01, remaining.max(0.01));
        let ts = Instant::now();
        let data = subset_data(self.case, stride, start);
        let build_ms = ts.elapsed().as_secs_f64() * 1e3;
        let fit_budget = (alloc - build_ms).clamp(0.01, alloc.max(0.01));
        let opts = FitOptions { budget_ms: fit_budget, ..Default::default() };
        let r = self.model.fit(data, &opts).ok()?;
        let wall = ts.elapsed().as_secs_f64() * 1e3;
        self.carry = alloc - wall;
        self.steps += r.steps;
        self.nfev += r.nfev;
        self.stage_params.push((stride, r.params.clone()));
        Some(r)
    }
}

#[derive(Clone)]
struct RepOut {
    wall: f64,
    loss_full: f64,
    perr: f64,
    gate: bool,
    steps: usize,
    nfev: usize,
    status: String,
    #[allow(dead_code)]
    stages: usize,
    triggered: Option<bool>,
    stage_full_losses: Vec<(usize, f64)>,
}

/// For sin mixtures: how many true components are matched (within 1e-4,
/// non-injectively) by some fitted component and vice versa, plus counts of
/// near-zero-amplitude and duplicate-frequency fitted components. Exact-fit
/// solutions of high-order mixtures routinely split/coalesce components
/// (bench/suites/synthetic.py: "poorly identifiable, by design"), in which
/// case no injective best-permutation match exists at any budget.
fn sinmix_match_diag(c: &Case, params: &[f64]) -> String {
    let Kind::SinMix(k) = c.kind else { return String::new() };
    let canon = |p: &[f64]| -> Vec<(f64, f64)> {
        (0..k)
            .map(|i| {
                let (a, b) = (p[2 * i], p[2 * i + 1]);
                if b < 0.0 { (-a, -b) } else { (a, b) }
            })
            .collect()
    };
    let est = canon(params);
    let tru = canon(&c.tt);
    let comp = |e: &(f64, f64), t: &(f64, f64)| (e.0 - t.0).abs().max((e.1 - t.1).abs());
    let tru_matched = tru.iter().filter(|t| est.iter().any(|e| comp(e, t) <= 1e-4)).count();
    let est_matched = est.iter().filter(|e| tru.iter().any(|t| comp(e, t) <= 1e-4)).count();
    let tiny_a = est.iter().filter(|e| e.0.abs() < 1e-6).count();
    let mut dup_b = 0usize;
    for i in 0..k {
        for j in (i + 1)..k {
            if (est[i].1 - est[j].1).abs() <= 1e-6 {
                dup_b += 1;
            }
        }
    }
    format!(" truMatch@1e-4:{tru_matched}/{k} estMatch:{est_matched}/{k} tinyA:{tiny_a} dupB:{dup_b}")
}

fn full_loss(prob: &mut Problem, params: &[f64]) -> f64 {
    if params.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let mut out = vec![0.0; prob.m];
    let sse = prob.residual(params, &mut out);
    prob.loss(sse)
}

fn median_finite(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Run a strategy (timed), then untimed full-loss evaluation per stage.
fn run_strategy(model: &Model, c: &Case, strat: Strat, budget: f64, prob: &mut Problem) -> RepOut {
    let mut r = Runner {
        model,
        case: c,
        t0: Instant::now(),
        budget,
        carry: 0.0,
        steps: 0,
        nfev: 0,
        stage_params: Vec::new(),
    };
    let mut final_status = "none".to_string();
    let mut final_params = c.p0.clone();
    let mut triggered: Option<bool> = None;
    macro_rules! stage {
        ($stride:expr, $nominal:expr, $start:expr) => {
            match r.stage($stride, $nominal, $start) {
                Some(res) => {
                    final_status = res.status.to_string();
                    final_params = res.params.clone();
                    Some(res)
                }
                None => None,
            }
        };
    }
    match strat {
        Strat::A => {
            stage!(1, budget, &c.p0);
        }
        Strat::B => {
            let mut start = c.p0.clone();
            for (stride, nominal) in [(4usize, budget / 6.0), (2, budget / 6.0), (1, 4.0 * budget / 6.0)] {
                match stage!(stride, nominal, &start) {
                    Some(res) => start = res.params.clone(),
                    None => break,
                }
            }
        }
        Strat::B8 => {
            let mut start = c.p0.clone();
            for (stride, nominal) in [(8usize, budget / 8.0), (4, budget / 8.0), (2, budget / 8.0), (1, 5.0 * budget / 8.0)] {
                match stage!(stride, nominal, &start) {
                    Some(res) => start = res.params.clone(),
                    None => break,
                }
            }
        }
        Strat::C => match stage!(1, budget / 6.0, &c.p0) {
            Some(probe) => {
                let start = probe.params.clone();
                if probe.loss <= C_THRESH {
                    triggered = Some(false);
                    stage!(1, 5.0 * budget / 6.0, &start);
                } else {
                    triggered = Some(true);
                    let mut s = start;
                    for (stride, nominal) in [(4usize, budget / 6.0), (2, budget / 6.0), (1, budget / 2.0)] {
                        match stage!(stride, nominal, &s) {
                            Some(res) => s = res.params.clone(),
                            None => break,
                        }
                    }
                }
            }
            None => triggered = Some(false),
        },
    }
    let wall = r.elapsed();
    let stages = r.stage_params.len();
    let steps = r.steps;
    let nfev = r.nfev;
    // Untimed diagnostics (after wall capture).
    let stage_full_losses: Vec<(usize, f64)> =
        r.stage_params.iter().map(|(s, p)| (*s, full_loss(prob, p))).collect();
    let loss_full = full_loss(prob, &final_params);
    let perr = param_err(c, &final_params);
    let gate = loss_full <= GATE_LOSS && perr <= GATE_PERR;
    RepOut { wall, loss_full, perr, gate, steps, nfev, status: final_status, stages, triggered, stage_full_losses }
}

// ---- follow-up sections: S1 multi-seed, S2 sweep (A vs B8 only) -----------

struct PairOut {
    a: Vec<RepOut>,
    b8: Vec<RepOut>,
}

/// Compile, warm up from theta_true (untimed, fast), then REPS interleaved
/// A/B8 reps at the given budget. Same accounting as the main section.
fn run_pair(c: &Case, budget: f64) -> PairOut {
    let model = compile(&c.expr, &["x".to_string()], None).unwrap();
    let mut prob = Problem::new(&model, vec![c.x.clone()], c.y.clone(), None).unwrap();
    let _ = model
        .fit(Data { x: vec![c.x.clone()], y: c.y.clone(), w: None, p0: Some(c.tt.clone()) },
             &FitOptions { budget_ms: 100.0, ..Default::default() })
        .unwrap();
    let mut a = Vec::new();
    let mut b8 = Vec::new();
    for _ in 0..REPS {
        a.push(run_strategy(&model, c, Strat::A, budget, &mut prob));
        b8.push(run_strategy(&model, c, Strat::B8, budget, &mut prob));
    }
    PairOut { a, b8 }
}

fn paired_ratio(a: &[RepOut], b: &[RepOut]) -> Option<f64> {
    let ratios: Vec<f64> = a
        .iter()
        .zip(b.iter())
        .filter(|(x, y)| x.gate && y.gate)
        .map(|(x, y)| x.wall / y.wall)
        .collect();
    if ratios.is_empty() {
        None
    } else {
        Some(median_finite(ratios))
    }
}

fn med_wall(reps: &[RepOut]) -> f64 {
    median_finite(reps.iter().map(|o| o.wall).collect())
}
fn med_steps(reps: &[RepOut]) -> f64 {
    median_finite(reps.iter().map(|o| o.steps as f64).collect())
}
fn med_loss(reps: &[RepOut]) -> f64 {
    median_finite(reps.iter().map(|o| o.loss_full).collect())
}
fn med_perr(reps: &[RepOut]) -> f64 {
    median_finite(reps.iter().map(|o| o.perr).collect())
}
fn gate_n(reps: &[RepOut]) -> usize {
    reps.iter().filter(|o| o.gate).count()
}

fn multiseed_section() {
    println!("== S1: sinmix p=10 near, m=64, seeds 11..=20, A vs B8 @25ms ==");
    let mut ratios: Vec<f64> = Vec::new();
    let mut n_ge2 = 0usize;
    let mut n_b8_gate = 0usize;
    let mut n_a_gate = 0usize;
    let mut n_neither = 0usize;
    for seed in 11..=20u64 {
        let c = sin_mixture(10, true, seed, 64);
        let out = run_pair(&c, 25.0);
        let r = paired_ratio(&out.a, &out.b8);
        let ga = gate_n(&out.a);
        let gb = gate_n(&out.b8);
        if let Some(v) = r {
            ratios.push(v);
            if v >= 2.0 {
                n_ge2 += 1;
            }
        }
        if gb > 0 {
            n_b8_gate += 1;
        }
        if ga > 0 {
            n_a_gate += 1;
        }
        if ga == 0 && gb == 0 {
            n_neither += 1;
        }
        println!(
            "SEED {:<3} A={:8.3}ms B8={:8.3}ms ratio={} stepsA={:.0} stepsB8={:.0} gateA={}/{} gateB8={}/{} perrA={:.1e} perrB8={:.1e} lossA={:.1e} lossB8={:.1e}",
            seed, med_wall(&out.a), med_wall(&out.b8),
            r.map(|v| format!("{v:.2}x")).unwrap_or_else(|| "n/a".into()),
            med_steps(&out.a), med_steps(&out.b8), ga, REPS, gb, REPS,
            med_perr(&out.a), med_perr(&out.b8), med_loss(&out.a), med_loss(&out.b8)
        );
    }
    println!(
        "S1-SUMMARY seeds=10 paired>=2x: {}/{} computable (median paired ratio {:.2}x over computable seeds); seeds with any gate: A {}, B8 {}; neither-gate seeds: {}",
        n_ge2, ratios.len(), median_finite(ratios.clone()), n_a_gate, n_b8_gate, n_neither
    );
    println!();
}

struct Cell {
    label: String,
    m: usize,
    p: usize,
    ratio: Option<f64>,
    gated_in: bool,
    a_wall: f64,
    b8_wall: f64,
    steps_a: f64,
    steps_b8: f64,
    gate_a: usize,
    gate_b8: usize,
}

fn sweep_section() {
    println!("== S2: A vs B8 @25ms sweep (near starts, one seed per (family,p) across m) ==");
    println!("ratio = paired median wallA/wallB8 over both-gate reps (n/a if none); sameSteps = |dsteps|<=max(1,0.25*stepsA).");
    println!("gatedIn = m>=2000 AND ceil(m/8) >= max(64, 8*k_nonlin) [proposed driver gate].");
    let ms = [128usize, 512, 2000, 5000];
    let mut todo: Vec<(Case, &'static str, usize, u64)> = Vec::new(); // (case, family, k_nonlin, seed)
    for &p in &[4usize, 10] {
        let seed_sin = if p == 10 { 11 } else { 104 };
        let seed_exp = if p == 10 { 210 } else { 216 };
        let seed_ct = if p == 10 { 310 } else { 317 };
        for &m in &ms {
            let mut c = sin_mixture(p, true, seed_sin, m);
            c.name = format!("sinmix p{p} m{m}");
            todo.push((c, "sinmix", p / 2, seed_sin));
            let mut c = exp_mixture(p, true, seed_exp, m);
            c.name = format!("expmix p{p} m{m}");
            todo.push((c, "expmix", p / 2, seed_exp));
            let mut c = coupled_tanh(p, m, seed_ct);
            c.name = format!("coupled_tanh p{p} m{m}");
            todo.push((c, "coupled_tanh", p, seed_ct));
        }
    }
    for &m in &ms {
        let mut c = damped_m(m);
        c.name = format!("damped p3 m{m}");
        todo.push((c, "damped", 2, 0));
        let mut c = gaussian(m, 418);
        c.name = format!("gaussian p4 m{m}");
        todo.push((c, "gaussian", 2, 418));
    }

    let mut cells: Vec<Cell> = Vec::new();
    for (c, _fam, k_nonlin, seed) in &todo {
        let m = c.x.len();
        let p = c.tt.len();
        let out = run_pair(c, 25.0);
        let r = paired_ratio(&out.a, &out.b8);
        let sa = med_steps(&out.a);
        let sb = med_steps(&out.b8);
        let same_steps = (sb - sa).abs() <= (0.25 * sa).max(1.0);
        let gated_in = m >= 2000 && m.div_ceil(8) >= 64.max(8 * k_nonlin);
        println!(
            "SWEEP {:<26} m={:<5} p={:<3} k={:<3} seed={:<4} gated={:<5} A={:8.3}ms B8={:8.3}ms ratio={} stepsA={:.0} stepsB8={:.0} sameSteps={:<5} gateA={}/{} gateB8={}/{} lossA={:.1e} lossB8={:.1e} perrA={:.1e} perrB8={:.1e}",
            c.name, m, p, k_nonlin, seed, gated_in,
            med_wall(&out.a), med_wall(&out.b8),
            r.map(|v| format!("{v:.2}x")).unwrap_or_else(|| "n/a".into()),
            sa, sb, same_steps, gate_n(&out.a), REPS, gate_n(&out.b8), REPS,
            med_loss(&out.a), med_loss(&out.b8), med_perr(&out.a), med_perr(&out.b8)
        );
        cells.push(Cell {
            label: c.name.clone(),
            m,
            p,
            ratio: r,
            gated_in,
            a_wall: med_wall(&out.a),
            b8_wall: med_wall(&out.b8),
            steps_a: sa,
            steps_b8: sb,
            gate_a: gate_n(&out.a),
            gate_b8: gate_n(&out.b8),
        });
    }

    let total = cells.len();
    let n_ge2 = cells.iter().filter(|c| c.ratio.map_or(false, |v| v >= 2.0)).count();
    let n_na = cells.iter().filter(|c| c.ratio.is_none()).count();
    let gated: Vec<&Cell> = cells.iter().filter(|c| c.gated_in).collect();
    let g_ge2 = gated.iter().filter(|c| c.ratio.map_or(false, |v| v >= 2.0)).count();
    let both_gate_cells = cells.iter().filter(|c| c.ratio.is_some()).count();
    let worst = cells
        .iter()
        .filter(|c| c.ratio.is_some())
        .min_by(|x, y| x.ratio.partial_cmp(&y.ratio).unwrap());
    let worst_gated = gated
        .iter()
        .filter(|c| c.ratio.is_some())
        .min_by(|x, y| x.ratio.partial_cmp(&y.ratio).unwrap());
    println!(
        "S2-SUMMARY cells={} paired>=2x: {}/{} ({:.0}%) [n/a-ratio cells: {}]",
        total, n_ge2, total, 100.0 * n_ge2 as f64 / total.max(1) as f64, n_na
    );
    println!(
        "S2-SUMMARY gated-class (m>=2000 & m8>=max(64,8k)): {} cells, paired>=2x {}/{} ({:.0}%) -> >=90% claim {}",
        gated.len(), g_ge2, gated.len(),
        100.0 * g_ge2 as f64 / gated.len().max(1) as f64,
        g_ge2 * 10 >= gated.len() * 9
    );
    println!(
        "S2-SUMMARY both-gate cells only: {} cells, paired>=2x {:.0}%",
        both_gate_cells,
        100.0 * n_ge2 as f64 / both_gate_cells.max(1) as f64
    );
    if let Some(w) = worst {
        println!("S2-WORST overall: {} m={} p={} ratio={:.2}x A={:.3}ms B8={:.3}ms steps {}/{} gate {}/{}..{}/{}",
            w.label, w.m, w.p, w.ratio.unwrap(), w.a_wall, w.b8_wall, w.steps_a as usize, w.steps_b8 as usize, w.gate_a, REPS, w.gate_b8, REPS);
    }
    if let Some(w) = worst_gated {
        println!("S2-WORST gated-class: {} m={} p={} ratio={:.2}x A={:.3}ms B8={:.3}ms steps {}/{} gate {}/{}..{}/{}",
            w.label, w.m, w.p, w.ratio.unwrap(), w.a_wall, w.b8_wall, w.steps_a as usize, w.steps_b8 as usize, w.gate_a, REPS, w.gate_b8, REPS);
    }
    let na_names: Vec<&str> = cells.iter().filter(|c| c.ratio.is_none()).map(|c| c.label.as_str()).collect();
    if !na_names.is_empty() {
        println!("S2-NA cells (no both-gate rep): {}", na_names.join(", "));
    }
}

fn main() {
    println!("== multigrid (coarse-to-fine) vs full-data control, equal total budget B ==");
    println!("A=full(B)  B=stride4(B/6)+stride2(B/6)+full(4B/6)  B8=stride8/4/2(B/8 each)+full(5B/8)");
    println!("C=adaptive: full probe(B/6); if probe loss<={C_THRESH:.0e} continue full(5B/6), else ladder 4(B/6)+2(B/6)+full(B/2) from probe.");
    println!("Stages chained warm-start; unused stage time rolls forward; wall includes subset construction.");
    println!("Strides fixed offset 0 on sorted linspace x (endpoint dropped if (m-1)%stride!=0); deterministic starts, 7 reps, interleaved.");
    println!("gate: full loss<={GATE_LOSS:.0e} AND param-err<={GATE_PERR:.0e} (perm/orbit-aware). 2x class: sinmix-p10-crawl.");
    println!();

    let cases: Vec<Case> = vec![
        sin_mixture(10, true, 11, 64),
        sin_mixture(10, false, 12, 64),
        {
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3, 0.4];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
            simple("damped far", "exp(-a*x)*sin(b*x)+c", x, y, vec![0.15, 6.5, -1.5], tt, Kind::Direct, "far-nonmix")
        },
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = vec![1.0, 8.0, 19.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[1] * t + tt[2] * t * t + tt[3]).sin()).collect();
            simple("chirp", "a*sin(b*x+c*x^2+d)", x, y, vec![1.05, 8.3, 19.5, 0.35], tt, Kind::Chirp, "chirp-localmin")
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.5, 1.2, 1.0, 0.3, 0.1];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * libm::erf(tt[1] * t - tt[2]) + tt[3] * t + tt[4]).collect();
            simple("erf bad start", "a*erf(b*x-c)+d*x+e", x, y, vec![0.4, 0.3, 2.8, -0.8, 1.2], tt, Kind::ErfOrbit, "far-nonmix")
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.2, 0.8, 0.7, 2.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t).tanh() + tt[2] * (tt[3] * t).tanh() + tt[4]).collect();
            simple("tanh bad start", "a*tanh(b*x)+c*tanh(d*x)+e", x, y, vec![-0.5, 3.0, 0.2, 0.3, -1.0], tt, Kind::TanhPerm, "far-nonmix")
        },
        {
            let x = linspace(2000, 0.05, 3.0);
            let tt = vec![1.3, 0.7, 0.4, 0.2];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * t.powf(tt[1]) + tt[2] * t + tt[3]).collect();
            simple("pow bad start", "a*x^b+c*x+d", x, y, vec![0.3, 2.5, 1.5, -1.0], tt, Kind::Direct, "far-nonmix")
        },
        sin_mixture(50, true, 13, 200),
        sin_mixture(50, false, 14, 200),
    ];

    let budgets = [5.0f64, 25.0];
    let strats = [Strat::A, Strat::B, Strat::B8, Strat::C];
    let mut results: Vec<Vec<Vec<Vec<RepOut>>>> =
        cases.iter().map(|_| budgets.iter().map(|_| strats.iter().map(|_| Vec::new()).collect()).collect()).collect();

    for (ci, c) in cases.iter().enumerate() {
        let model = compile(&c.expr, &["x".to_string()], None).unwrap();
        let mut prob = Problem::new(&model, vec![c.x.clone()], c.y.clone(), None).unwrap();
        let m = c.x.len();
        let (m2, m4, m8) = (m.div_ceil(2), m.div_ceil(4), m.div_ceil(8));
        let loss_tt = full_loss(&mut prob, &c.tt);
        let loss_p0 = full_loss(&mut prob, &c.p0);
        // untimed warmup (also a natural-convergence sanity datapoint)
        let warm = model
            .fit(Data { x: vec![c.x.clone()], y: c.y.clone(), w: None, p0: Some(c.p0.clone()) },
                 &FitOptions { budget_ms: 1000.0, ..Default::default() })
            .unwrap();
        println!(
            "{:<24} class={:<18} m={:<5} p={:<3} m2={:<5} m4={:<5} m8={:<5} loss@tt={:.2e} loss@p0={:.2e} warm1000ms: {:.1}ms {} loss={:.2e} steps={} warmperr={:.2e}{}",
            c.name, c.class, m, c.tt.len(), m2, m4, m8, loss_tt, loss_p0, warm.time_ms, warm.status, warm.loss, warm.steps,
            param_err(c, &warm.params), sinmix_match_diag(c, &warm.params)
        );
        for (bi, &budget) in budgets.iter().enumerate() {
            let mut per_strat: Vec<Vec<RepOut>> = strats.iter().map(|_| Vec::new()).collect();
            for _rep in 0..REPS {
                for (si, &strat) in strats.iter().enumerate() {
                    let o = run_strategy(&model, c, strat, budget, &mut prob);
                    per_strat[si].push(o);
                }
            }
            for (si, &strat) in strats.iter().enumerate() {
                let reps = &per_strat[si];
                let med_wall = median_finite(reps.iter().map(|o| o.wall).collect());
                let max_wall = reps.iter().map(|o| o.wall).fold(0.0f64, f64::max);
                let med_loss = median_finite(reps.iter().map(|o| o.loss_full).collect());
                let med_perr = median_finite(reps.iter().map(|o| o.perr).collect());
                let med_steps = median_finite(reps.iter().map(|o| o.steps as f64).collect());
                let med_nfev = median_finite(reps.iter().map(|o| o.nfev as f64).collect());
                let gate_n = reps.iter().filter(|o| o.gate).count();
                let mut status_counts: HashMap<&str, usize> = HashMap::new();
                for o in reps {
                    *status_counts.entry(o.status.as_str()).or_insert(0) += 1;
                }
                let mut st: Vec<(&str, usize)> = status_counts.into_iter().collect();
                st.sort();
                let paired = if si == 0 {
                    " - ".to_string()
                } else {
                    let ratios: Vec<f64> = (0..REPS)
                        .filter(|&i| per_strat[0][i].gate && reps[i].gate)
                        .map(|i| per_strat[0][i].wall / reps[i].wall)
                        .collect();
                    if ratios.is_empty() {
                        "n/a".to_string()
                    } else {
                        format!("{:.2}x(n={})", median_finite(ratios.clone()), ratios.len())
                    }
                };
                // Median full-data loss after each stage position (stage
                // order is fixed per strategy; strides may repeat, e.g. C).
                let mut stage_strs: Vec<String> = Vec::new();
                let max_stages = reps.iter().map(|o| o.stage_full_losses.len()).max().unwrap_or(0);
                for idx in 0..max_stages {
                    let stride = reps
                        .iter()
                        .find_map(|o| o.stage_full_losses.get(idx).map(|&(s, _)| s))
                        .unwrap_or(0);
                    let vals: Vec<f64> = reps
                        .iter()
                        .filter_map(|o| o.stage_full_losses.get(idx).map(|&(_, l)| l))
                        .collect();
                    stage_strs.push(format!("st{idx}s{stride}:{:.1e}", median_finite(vals)));
                }
                let trig = if strat == Strat::C {
                    let n = reps.iter().filter(|o| o.triggered == Some(true)).count();
                    format!(" ladder:{}-{}/{}", "trig", n, REPS)
                } else {
                    String::new()
                };
                println!(
                    "  B={:>4.0}ms {:<3} medwall {:8.3} max {:8.3} gate {}/{} medloss {:10.3e} medperr {:9.2e} medsteps {:>7.0} mednfev {:>7.0} pairedA {:>10} [{}]{} stages[{}]",
                    budget, strat.label(), med_wall, max_wall, gate_n, REPS, med_loss, med_perr,
                    med_steps, med_nfev, paired,
                    st.iter().map(|(s, n)| format!("{s}:{n}")).collect::<Vec<_>>().join(" "),
                    trig,
                    stage_strs.join(" ")
                );
                results[ci][bi][si] = reps.clone();
            }
        }
        println!();
    }

    println!("== class summary (gate totals; paired speedup = median wallA/wallS over reps where BOTH gate) ==");
    let mut classes: Vec<&str> = Vec::new();
    for c in &cases {
        if !classes.contains(&c.class) {
            classes.push(c.class);
        }
    }
    for class in &classes {
        for (bi, &budget) in budgets.iter().enumerate() {
            let mut line = format!("CLASS {:<18} B={:>4.0}ms", class, budget);
            for (si, &strat) in strats.iter().enumerate() {
                let mut gate_tot = 0usize;
                let mut tot = 0usize;
                let mut ratios: Vec<f64> = Vec::new();
                for (ci, c) in cases.iter().enumerate() {
                    if c.class != *class {
                        continue;
                    }
                    for rep in 0..REPS {
                        let o = &results[ci][bi][si][rep];
                        gate_tot += o.gate as usize;
                        tot += 1;
                        if si > 0 {
                            let a = &results[ci][bi][0][rep];
                            if a.gate && o.gate && o.wall > 0.0 {
                                ratios.push(a.wall / o.wall);
                            }
                        }
                    }
                }
                if si == 0 {
                    line.push_str(&format!(" A:{}/{}", gate_tot, tot));
                } else if ratios.is_empty() {
                    line.push_str(&format!(" {}:{}/{} paired:n/a", strat.label(), gate_tot, tot));
                } else {
                    line.push_str(&format!(
                        " {}:{}/{} paired:{:.2}x(n={})",
                        strat.label(), gate_tot, tot, median_finite(ratios.clone()), ratios.len()
                    ));
                }
            }
            println!("{}", line);
        }
    }

    multiseed_section();
    sweep_section();
}
