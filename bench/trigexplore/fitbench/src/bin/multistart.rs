//! Multi-start screening vs single-start control under a fixed total budget.
//!
//! Strategy A (control): one fit from the given p0 with budget B.
//! Strategy B (two-stage screening): N starts (p0 + N-1 deterministic perturbations),
//!   stage 1 screens each with budget B/(4N) (stage-1 wall capped at B/4 by not launching
//!   further starts once the cap is hit), stage 2 continues the best-2 screen results
//!   (warm-started from their best params) splitting 65% of the remaining wall equally,
//!   then the winner is polished with whatever budget remains. Total nominal budget = B;
//!   actual wall is measured and overshoots recorded per fit call.
//!
//! Perturbations: seeded xorshift RNG (same as fitbench main.rs), Gaussian scaled by
//! per-case per-param scales (box widths from case construction); start 1 flips all
//! "frequency/phase" param signs, start 2 flips only the first, start 3 resamples the
//! frequency/phase params uniformly from their construction ranges (where defined).
//!
//! Success: loss <= thr (thr = max(1e-16, 100*best_known), best_known from a 1s fit
//! started at theta_true) AND, for "gate" success, status in {converged, stalled} and
//! max|dtheta| <= 1e-4 (best-permutation for sinmix, phase-wrapped for phase params;
//! symmetry-orbit aware: explicit equivalent-representation vectors for chirp/erf/
//! stringer-like, term-swap permutations for tanh — a naive param metric would fail
//! solutions that land on the orbit, e.g. med|dtheta| plateaus at pi, 3.0, 1.20).
//! 7 reps per cell; multistart reps use different perturbation seeds (deterministic),
//! single-start reps differ only through deadline jitter.

use std::collections::HashMap;
use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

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

struct Case {
    name: String,
    expr: String,
    params_order: Option<Vec<String>>,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    tt: Vec<f64>,
    /// 1-sigma perturbation unit per param (box widths from construction).
    scale: Vec<f64>,
    /// Params whose sign flip is a distinct start (freq/phase params).
    flip_idx: Vec<usize>,
    /// Params resampled uniformly for one start: (param, lo, hi).
    resample: Vec<(usize, f64, f64)>,
    /// Params compared modulo 2*pi in theta error.
    phase_idx: Vec<usize>,
    /// Some(k) for sinmix: k (a,b) pairs, theta error minimised over permutations/sign flips.
    sinmix_k: Option<usize>,
    /// Explicit equivalent parameter vectors on symmetry orbits (e.g. chirp
    /// (a,d)->(-a,d+pi)); theta error minimised over {tt} + alt_tts.
    alt_tts: Vec<Vec<f64>>,
    /// Interchangeable term parameter groups (e.g. tanh term swap); theta error
    /// minimised over group permutations.
    perm_groups: Vec<Vec<usize>>,
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// Copied from fitbench main.rs (sin_mixture), plus scale/flip metadata.
fn sin_mixture(p: usize, near: bool, seed: u64) -> Case {
    let k = p / 2;
    let odd = p % 2 == 1;
    let m = 64.max(4 * p);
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
    let scale: Vec<f64> = (0..p)
        .map(|j| {
            if odd && j == p - 1 {
                1.0
            } else if j % 2 == 0 {
                1.5
            } else {
                0.5 * (4.0 * std::f64::consts::PI - 1.0)
            }
        })
        .collect();
    let flip_idx: Vec<usize> = (0..k).map(|i| 2 * i + 1).collect();
    let resample: Vec<(usize, f64, f64)> =
        flip_idx.iter().map(|&j| (j, 1.0, 4.0 * std::f64::consts::PI)).collect();
    Case {
        name: format!("sinmix p={p} {}", if near { "near" } else { "far" }),
        expr,
        params_order: None,
        x,
        y,
        p0,
        tt: theta_true,
        scale,
        flip_idx,
        resample,
        phase_idx: vec![],
        sinmix_k: Some(k),
        alt_tts: vec![],
        perm_groups: vec![],
    }
}

fn base(
    name: &str,
    expr: &str,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    tt: Vec<f64>,
    scale: Vec<f64>,
    flip_idx: Vec<usize>,
    resample: Vec<(usize, f64, f64)>,
    phase_idx: Vec<usize>,
    alt_tts: Vec<Vec<f64>>,
    perm_groups: Vec<Vec<usize>>,
) -> Case {
    Case {
        name: name.into(),
        expr: expr.into(),
        params_order: None,
        x,
        y,
        p0,
        tt,
        scale,
        flip_idx,
        resample,
        phase_idx,
        sinmix_k: None,
        alt_tts,
        perm_groups,
    }
}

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

fn err_vs(c: &Case, target: &[f64], params: &[f64]) -> f64 {
    let adiff = |got: f64, want: f64, j: usize| {
        let d = got - want;
        if c.phase_idx.contains(&j) {
            d.sin().atan2(d.cos()).abs()
        } else {
            d.abs()
        }
    };
    if !c.perm_groups.is_empty() {
        let grouped: Vec<usize> = c.perm_groups.iter().flatten().copied().collect();
        let mut best = f64::INFINITY;
        for perm in permutations(c.perm_groups.len()) {
            let mut e = 0.0f64;
            for (gi, grp) in c.perm_groups.iter().enumerate() {
                let src = &c.perm_groups[perm[gi]];
                // per-term sign orbit: (-a)tanh(-b x) == a tanh(b x)
                let same = grp
                    .iter()
                    .enumerate()
                    .map(|(tgt_i, &tj)| adiff(params[tj], target[src[tgt_i]], tj))
                    .fold(0.0f64, f64::max);
                let neg = grp
                    .iter()
                    .enumerate()
                    .map(|(tgt_i, &tj)| adiff(params[tj], -target[src[tgt_i]], tj))
                    .fold(0.0f64, f64::max);
                e = e.max(same.min(neg));
            }
            for j in 0..params.len() {
                if !grouped.contains(&j) {
                    e = e.max(adiff(params[j], target[j], j));
                }
            }
            best = best.min(e);
        }
        return best;
    }
    (0..params.len()).map(|j| adiff(params[j], target[j], j)).fold(0.0f64, f64::max)
}

fn theta_err(c: &Case, params: &[f64]) -> f64 {
    if let Some(k) = c.sinmix_k {
        let mut best = f64::INFINITY;
        for perm in permutations(k) {
            let mut err = 0.0f64;
            for i in 0..k {
                let (a, b) = (params[2 * i], params[2 * i + 1]);
                let (ta, tb) = (c.tt[2 * perm[i]], c.tt[2 * perm[i] + 1]);
                let same = (a - ta).abs().max((b - tb).abs());
                let flipped = (a + ta).abs().max((b + tb).abs()); // (-a)sin(-b x) == a sin(b x)
                err = err.max(same.min(flipped));
            }
            if params.len() == 2 * k + 1 {
                err = err.max((params[2 * k] - c.tt[2 * k]).abs());
            }
            best = best.min(err);
        }
        return best;
    }
    let mut e = err_vs(c, &c.tt, params);
    for alt in &c.alt_tts {
        e = e.min(err_vs(c, alt, params));
    }
    e
}

fn data_for(c: &Case, p0: &[f64]) -> Data {
    Data {
        x: vec![c.x.clone()],
        y: c.y.clone(),
        w: None,
        p0: Some(p0.to_vec()),
    }
}

fn one_fit(model: &Model, c: &Case, start: &[f64], budget_ms: f64) -> (FitResult, f64) {
    let opts = FitOptions {
        budget_ms: budget_ms.max(0.01),
        ..Default::default()
    };
    let t0 = Instant::now();
    let r = model.fit(data_for(c, start), &opts).unwrap();
    (r, t0.elapsed().as_secs_f64() * 1e3)
}

fn gen_starts(c: &Case, n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Rng(if seed == 0 { 1 } else { seed });
    let mut starts = vec![c.p0.clone()];
    let factors = [0.35, 0.7, 1.4];
    for i in 1..n {
        let f = factors[(i - 1) % 3];
        let mut p: Vec<f64> = c
            .p0
            .iter()
            .enumerate()
            .map(|(j, &v)| {
                let s = c.scale.get(j).copied().unwrap_or_else(|| v.abs().max(1.0));
                v + f * s * rng.normal()
            })
            .collect();
        if i == 1 {
            for &j in &c.flip_idx {
                p[j] = -p[j];
            }
        } else if i == 2 {
            if let Some(&j) = c.flip_idx.first() {
                p[j] = -p[j];
            }
        } else if i == 3 {
            for &(j, lo, hi) in &c.resample {
                p[j] = rng.range(lo, hi);
            }
        }
        starts.push(p);
    }
    starts
}

struct Out {
    loss: f64,
    status: String,
    params: Vec<f64>,
    wall: f64,
    /// wall - requested budget, per fit call.
    overshoots: Vec<f64>,
    /// overshoots restricted to fits that ended on deadline.
    deadline_overshoots: Vec<f64>,
    launched: usize,
}

fn record(r: &FitResult, wall: f64, budget: f64, out: &mut Out) {
    let ex = wall - budget;
    out.overshoots.push(ex);
    if r.status == "deadline" {
        out.deadline_overshoots.push(ex);
    }
}

fn run_single(model: &Model, c: &Case, budget: f64) -> Out {
    let (r, w) = one_fit(model, c, &c.p0, budget);
    let mut out = Out {
        loss: r.loss,
        status: r.status.to_string(),
        params: r.params.clone(),
        wall: w,
        overshoots: vec![],
        deadline_overshoots: vec![],
        launched: 1,
    };
    record(&r, w, budget, &mut out);
    out
}

fn run_multistart(model: &Model, c: &Case, budget: f64, n_starts: usize, seed: u64) -> Out {
    let t0 = Instant::now();
    let elapsed = |t0: &Instant| t0.elapsed().as_secs_f64() * 1e3;
    let mut out = Out {
        loss: f64::NAN,
        status: "none".into(),
        params: c.p0.clone(),
        wall: 0.0,
        overshoots: vec![],
        deadline_overshoots: vec![],
        launched: 0,
    };
    let starts = gen_starts(c, n_starts, seed);
    let b_screen = budget / (4.0 * n_starts as f64);
    let mut screen: Vec<(f64, Vec<f64>, String)> = Vec::new();
    for s in &starts {
        if out.launched > 0 && elapsed(&t0) >= budget / 4.0 {
            break;
        }
        let (r, w) = one_fit(model, c, s, b_screen);
        record(&r, w, b_screen, &mut out);
        out.launched += 1;
        screen.push((r.loss, r.params, r.status.to_string()));
    }
    if screen.is_empty() {
        out.wall = elapsed(&t0);
        return out;
    }
    let mut order: Vec<usize> = (0..screen.len()).collect();
    order.sort_by(|&a, &b| {
        let ka = if screen[a].0.is_nan() { f64::INFINITY } else { screen[a].0 };
        let kb = if screen[b].0.is_nan() { f64::INFINITY } else { screen[b].0 };
        ka.partial_cmp(&kb).unwrap()
    });
    // Stage 2: continue best-2 with 65% of remaining wall split equally.
    let mut stage2: Vec<(f64, Vec<f64>, String)> = Vec::new();
    let k_cont = 2.min(screen.len());
    let remaining = budget - elapsed(&t0);
    if remaining > 0.05 && k_cont > 0 {
        let b2 = 0.65 * remaining / k_cont as f64;
        for &idx in &order[..k_cont] {
            if !stage2.is_empty() && elapsed(&t0) >= budget {
                break;
            }
            let (r, w) = one_fit(model, c, &screen[idx].1, b2);
            record(&r, w, b2, &mut out);
            stage2.push((r.loss, r.params, r.status.to_string()));
        }
    }
    let candidates = if stage2.is_empty() { &screen } else { &stage2 };
    let mut best = candidates
        .iter()
        .min_by(|a, b| {
            let ka = if a.0.is_nan() { f64::INFINITY } else { a.0 };
            let kb = if b.0.is_nan() { f64::INFINITY } else { b.0 };
            ka.partial_cmp(&kb).unwrap()
        })
        .unwrap()
        .clone();
    // Polish winner with whatever remains (only if stage 2 ran).
    let rem3 = budget - elapsed(&t0);
    if !stage2.is_empty() && rem3 > 0.05 {
        let (r, w) = one_fit(model, c, &best.1, rem3);
        record(&r, w, rem3, &mut out);
        if r.loss <= best.0 || best.0.is_nan() {
            best = (r.loss, r.params, r.status.to_string());
        }
    }
    out.loss = best.0;
    out.params = best.1;
    out.status = best.2;
    out.wall = elapsed(&t0);
    out
}

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn seed_for(case_idx: usize, budget_ms: f64, n_starts: usize, rep: usize) -> u64 {
    let s = 0x2545_F491_4F6C_DD1Du64
        ^ ((case_idx as u64 + 1) * 0x9E37_79B9_7F4A_7C15)
        ^ ((budget_ms as u64) * 0x100_0193)
        ^ ((n_starts as u64) << 32)
        ^ ((rep as u64 + 1) * 7919);
    if s == 0 { 1 } else { s }
}

fn main() {
    println!("== multistart screening vs single-start, fixed total budget B ==");
    println!("A = single fit from p0, budget B.  MS-N = two-stage: N screens at B/(4N) (stage-1 wall cap B/4),");
    println!("  best-2 continued with 65% of remaining wall split equally, winner polished with the rest.");
    println!("loss_ok: loss <= thr = max(1e-16, 100*best_known_from_tt).  gate_ok: loss_ok + status in");
    println!("{{converged,stalled}} + max|dtheta| <= 1e-4 (perm/phase-aware). 7 reps per cell.");
    println!();

    let pi = std::f64::consts::PI;
    let cases: Vec<Case> = vec![
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = vec![1.0, 8.0, 19.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[1] * t + tt[2] * t * t + tt[3]).sin()).collect();
            base(
                "chirp (known local min)",
                "a*sin(b*x+c*x^2+d)",
                x, y,
                vec![1.05, 8.3, 19.5, 0.35],
                tt,
                vec![0.3, 3.0, 6.0, 1.5],
                vec![1, 2],
                vec![(1, 2.0, 20.0), (2, 5.0, 40.0)],
                vec![3],
                vec![vec![-1.0, 8.0, 19.0, 0.3 + pi]],
                vec![],
            )
        },
        {
            let x = linspace(5000, 0.0, 10.0);
            let tt = vec![0.8, 2.3, 0.4];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
            base(
                "damped osc far",
                "exp(-a*x)*sin(b*x)+c",
                x, y,
                vec![0.15, 6.5, -1.5],
                tt,
                vec![0.8, 4.0, 1.5],
                vec![1],
                vec![(1, 0.5, 10.0)],
                vec![],
                vec![],
                vec![],
            )
        },
        sin_mixture(10, false, 12),
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.5, 1.2, 1.0, 0.3, 0.1];
            let y: Vec<f64> = x
                .iter()
                .map(|&t| tt[0] * libm::erf(tt[1] * t - tt[2]) + tt[3] * t + tt[4])
                .collect();
            base(
                "erf bad start",
                "a*erf(b*x-c)+d*x+e",
                x, y,
                vec![0.4, 0.3, 2.8, -0.8, 1.2],
                tt,
                vec![1.5, 1.2, 1.5, 0.6, 0.8],
                vec![],
                vec![],
                vec![],
                vec![vec![-1.5, -1.2, -1.0, 0.3, 0.1]],
                vec![],
            )
        },
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = vec![1.2, 0.8, 0.7, 2.0, 0.3];
            let y: Vec<f64> = x
                .iter()
                .map(|&t| tt[0] * (tt[1] * t).tanh() + tt[2] * (tt[3] * t).tanh() + tt[4])
                .collect();
            base(
                "tanh bad start",
                "a*tanh(b*x)+c*tanh(d*x)+e",
                x, y,
                vec![-0.5, 3.0, 0.2, 0.3, -1.0],
                tt,
                vec![1.2, 1.5, 0.8, 2.0, 1.0],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![vec![0, 1], vec![2, 3]],
            )
        },
        {
            let x = linspace(2000, 0.05, 3.0);
            let tt = vec![1.3, 0.7, 0.4, 0.2];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * t.powf(tt[1]) + tt[2] * t + tt[3]).collect();
            base(
                "pow bad start",
                "a*x^b+c*x+d",
                x, y,
                vec![0.3, 2.5, 1.5, -1.0],
                tt,
                vec![1.3, 1.5, 1.0, 1.0],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
            )
        },
        {
            // SYNTHETIC Stringer-like (idea_35 shape, wrap-free periodic form):
            // von-Mises peaks at m and m+pi with tanh skew, shuffled trial order.
            // tt order = explicit param order passed to compile.
            let names = ["b", "a1", "k", "m", "r", "s", "a2", "h", "phi"];
            let tt = vec![0.2, 2.0, 2.5, 0.7, 0.4, 0.8, 0.5, 0.15, -0.4];
            let f = |t: f64, tt: &[f64]| {
                tt[0]
                    + tt[1] * (tt[2] * ((t - tt[3]).cos() - 1.0)).exp()
                        * (1.0 + tt[4] * ((t - tt[3]).sin() / tt[5]).tanh())
                    + tt[6] * (tt[2] * ((t - tt[3] - pi).cos() - 1.0)).exp()
                        * (1.0 - tt[4] * ((t - tt[3] - pi).sin() / tt[5]).tanh())
                    + tt[7] * (t - tt[8]).cos()
            };
            let n = 512;
            let mut pairs: Vec<(f64, f64)> = (0..n)
                .map(|i| {
                    let t = -pi + 2.0 * pi * i as f64 / (n - 1) as f64;
                    (t, f(t, &tt))
                })
                .collect();
            let mut rng = Rng(99);
            for i in (1..n).rev() {
                let j = ((rng.next() * (i + 1) as f64) as usize).min(i);
                pairs.swap(i, j);
            }
            let (x, y): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
            let expr = "b+a1*exp(k*(cos(x-m)-1))*(1+r*tanh(sin(x-m)/s))\
+ a2*exp(k*(cos(x-m-3.141592653589793)-1))*(1-r*tanh(sin(x-m-3.141592653589793)/s))\
+ h*cos(x-phi)";
            Case {
                name: "stringer-like SYNTHETIC".into(),
                expr: expr.into(),
                params_order: Some(names.iter().map(|s| s.to_string()).collect()),
                x,
                y,
                p0: vec![0.0, 1.0, 1.0, 2.2, 0.0, 0.5, 0.3, 0.0, 0.7],
                tt,
                scale: vec![0.5, 1.5, 2.5, 1.6, 0.8, 0.8, 0.8, 0.4, 1.6],
                flip_idx: vec![3, 8],
                resample: vec![(3, -pi, pi), (8, -pi, pi), (2, 0.3, 8.0)],
                phase_idx: vec![3, 8],
                sinmix_k: None,
                alt_tts: vec![
                    vec![0.2, 0.5, 2.5, 0.7 + pi, -0.4, 0.8, 2.0, 0.15, -0.4],
                    vec![0.2, 0.5, 2.5, 0.7 + pi, -0.4, 0.8, 2.0, -0.15, -0.4 + pi],
                ],
                perm_groups: vec![],
            }
        },
    ];

    let reps = 7;
    let mut all_overshoots: Vec<f64> = Vec::new();
    let mut all_deadline_overshoots: Vec<f64> = Vec::new();
    let mut ms_excess: Vec<f64> = Vec::new();
    let mut a_excess: Vec<f64> = Vec::new();

    for (ci, c) in cases.iter().enumerate() {
        let vars = vec!["x".to_string()];
        let t0 = Instant::now();
        let model = compile(&c.expr, &vars, c.params_order.as_deref()).unwrap();
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;
        // best-known: long fit from theta_true (also warms up bind paths).
        let (bk, _bk_wall) = one_fit(&model, c, &c.tt, 1000.0);
        let best_known = bk.loss;
        let thr = (100.0 * best_known).max(1e-16);
        // fixed per-fit overhead probe: min wall over fits with ~zero budget (bind + init).
        let mut probe_walls = Vec::new();
        for _ in 0..15 {
            let (_r, w) = one_fit(&model, c, &c.p0, 0.05);
            probe_walls.push(w);
        }
        let probe_min = probe_walls.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "{:<26} m={:<5} p={:<3} best_known={:9.2e} thr={:9.2e} compile={:7.3}ms fixed_overhead_min={:6.3}ms",
            c.name,
            c.x.len(),
            c.tt.len(),
            best_known,
            thr,
            compile_ms,
            probe_min
        );
        for &budget in &[5.0f64, 25.0] {
            // Strategy A (control) and MS-N for N in {4,8,16}; None = single.
            let strategies: [(&str, Option<usize>); 4] =
                [("A single", None), ("MS N=4", Some(4)), ("MS N=8", Some(8)), ("MS N=16", Some(16))];
            for (label, n_starts) in strategies {
                let mut walls = Vec::new();
                let mut losses = Vec::new();
                let mut therrs = Vec::new();
                let mut loss_ok = 0usize;
                let mut gate_ok = 0usize;
                let mut status_counts: HashMap<String, usize> = HashMap::new();
                let mut launched_tot = 0usize;
                for rep in 0..reps {
                    let out = match n_starts {
                        None => run_single(&model, c, budget),
                        Some(n) => run_multistart(
                            &model,
                            c,
                            budget,
                            n,
                            seed_for(ci, budget, n, rep),
                        ),
                    };
                    launched_tot += out.launched;
                    all_overshoots.extend(out.overshoots.iter().copied());
                    all_deadline_overshoots.extend(out.deadline_overshoots.iter().copied());
                    if n_starts.is_some() {
                        ms_excess.push(out.wall - budget);
                    } else {
                        a_excess.push(out.wall - budget);
                    }
                    walls.push(out.wall);
                    losses.push(out.loss);
                    let te = theta_err(c, &out.params);
                    therrs.push(te);
                    let lok = out.loss <= thr;
                    let gok = lok
                        && (out.status == "converged" || out.status == "stalled")
                        && te <= 1e-4;
                    loss_ok += lok as usize;
                    gate_ok += gok as usize;
                    *status_counts.entry(out.status.clone()).or_insert(0) += 1;
                }
                let med_wall = median(walls.clone());
                let wall_max = walls.iter().copied().fold(0.0f64, f64::max);
                let med_loss = median(losses.clone());
                let min_loss = losses.iter().copied().fold(f64::INFINITY, f64::min);
                let max_loss = losses.iter().copied().fold(0.0f64, f64::max);
                let med_te = median(therrs);
                let mut st: Vec<(String, usize)> = status_counts.into_iter().collect();
                st.sort();
                let st_str: Vec<String> = st.iter().map(|(s, n)| format!("{s}:{n}")).collect();
                print!(
                    "  B={:>4.0}ms {:<10} medwall {:8.3} maxwall {:8.3} loss_ok {}/{} gate_ok {}/{} medloss {:10.3e} minloss {:10.3e} maxloss {:10.3e} med|dth| {:9.2e} [{}]",
                    budget,
                    label,
                    med_wall,
                    wall_max,
                    loss_ok,
                    reps,
                    gate_ok,
                    reps,
                    med_loss,
                    min_loss,
                    max_loss,
                    med_te,
                    st_str.join(" ")
                );
                if n_starts.is_some() {
                    // avg starts actually launched (stage-1 wall cap may cut the tail)
                    print!(" launched/rep {:.1}", launched_tot as f64 / reps as f64);
                }
                println!();
            }
        }
        println!();
    }

    let dmed = median(all_deadline_overshoots.clone());
    let dmax = all_deadline_overshoots.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    println!("== overhead summary ==");
    println!(
        "fit calls total: {} ({} ended on deadline); deadline overshoot median {:+.3}ms max {:+.3}ms",
        all_overshoots.len(),
        all_deadline_overshoots.len(),
        dmed,
        dmax
    );
    println!(
        "wall-B excess: multistart max {:+.3}ms median {:+.3}ms | single max {:+.3}ms median {:+.3}ms",
        ms_excess.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        median(ms_excess.clone()),
        a_excess.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        median(a_excess.clone())
    );
}
