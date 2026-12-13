//! Peak-finding initialisation for Stringer-style models: A/B test.
//!
//! START-GENERATION AUDIT (verified in source):
//! - Given start = suite's own crude peak estimate, NOT truth-relative and NOT
//!   random: `estimate_peaks` (`bench/suites/stringer2019.py:92-102`) bins
//!   theta into 16 bins over [0,2pi), circularly smooths bin means with
//!   (roll+2*roll)/4 weights, takes k=argmax, b=max(min smooth,0),
//!   a1=smooth[k]-b, a2=smooth[k+8]-b (antipodal BIN, floored at 0.05*a1),
//!   m=(k+0.5)*2pi/16. `initial_params` (`:105-124`, Peaks.s=0.5 at `:89`):
//!   shared width FIXED s=0.5, mu2=m+pi, all skews 0, h=0.05*a1, phi=m,
//!   k=1/s^2=4; overrides idea_138 k=0 (`:120-121`), idea_35 s=1 (`:122-123`).
//! - Starts dict (`:180-185`): {"estimate": th0} plus n_perturbed copies
//!   th0 + perturb_scale*max(|th0|,0.1)*N(0,1). Defaults n_perturbed=1,
//!   perturb_scale=0.5 (`bench/experiment.py:92-93`), BUT shipped configs set
//!   n_perturbed=0 (`bench/configs/stringer2019_gratings.toml:18`, compact
//!   `:18`): in practice ONE start per (cell,equation): the estimate above.
//! - Gate: `_suite` (`bench/gate/workload.py:177-210`) loads that start with
//!   cfg.seed=42 (`bench/config.py:23`), target=(best_found+slack)*denom with
//!   slack=1e-8*max(|ref|,1e-8) for stringer (`:191-195,202`); truth=None so
//!   `solved()` (`:273-281`) checks loss only. Bench report: success=relative,
//!   targets [1e-2,1e-6], floor 1e-12 (config toml `:8-10`).
//! - Real data (bench/fixtures/stringer2019.npz, verified): x is (2110,1712)
//!   shuffled trial angles in [0,2pi), y scaled to norm 100 per cell.
//!   wrap(d)=atan2(sin d,cos d), derivative 1 (`bench/models/symbolic.py:48-71`;
//!   Rust twin `src/special.rs:73-82`).
//!
//! EQUATIONS (copied from bench/suites/stringer2019.py; task's ":29-37" is
//! idea_125 in current numbering -- double_gaussian is at :49-52):
//! - double_gaussian [b,a1,a2,m,s] (`:49-52`): antipodal second peak, shared s.
//! - idea_35 [b,a1,a2,m,k,r,s,h,phi] (`:53-57`): von-Mises exp(k(cos-1)) peaks,
//!   antipodal, tanh skew r (shared), cos background h*cos(x-phi).
//! - idea_138 [b,a1,a2,mu1,mu2,s,k,h,phi] (`:64-68`): FREE mu1,mu2, shared s,
//!   sin-skewed widths exp(-/+k sin(wrap)), cos background.
//! Rust exprs use x=theta and numeric 2pi/2 factors via formatted literals.
//!
//! ESTIMATORS (deterministic, data-only, no RNG):
//! (a) peak: sort by x, circular moving-average smooth (window ~m/32);
//!     two largest LOCAL maxima separated >=0.8 rad -> centres (parabolic
//!     refined); width from circular half-max crossings (FWHM/2.355, shared
//!     height-weighted s, clamped [0.08,1.5]); b = 5% quantile of y;
//!     a = smoothed peak heights over b. Map: DG/35 m=peak1 (peak2 implied
//!     antipodal), 35: k=1/s^2, r=0, s=1, h=0, phi=m; 138: mu1,mu2 free,
//!     k=0, h=0, phi=mu1.
//! (b) peakref: 2 rounds of {tiny fit (0.2 ms budget) from current theta;
//!     re-peak the smoothed residual; move the nearer centre onto the
//!     residual peak (antipode-adjusted for DG/35) and add residual height
//!     to that amplitude}. Init wall = measured estimator + tiny fits.
//!     NOTE: tiny-fit step count is wall-clock dependent (deadline), flagged.
//! (c) adapt: if analytic loss(given) <= 1e-6*Var(y) keep given (cost~0);
//!     else run (b) and keep the lower-loss start. Trigger rate reported.
//!
//! PROTOCOL: noise-free synthetic (primary; gate loss<=1e-16), truth ranges
//! Stringer-like (b~0.2, a1~2 from fixture bin means). x: shuffled uniform
//! [-pi,pi), m=512 (env STRINGERINIT_M; real m=1712). 12 seeds/eq (env
//! STRINGERINIT_CASES), budgets 5/25 ms, 15 reps (STRINGERINIT_REPS), record
//! = median-wall rep; strategy wall = fit wall + measured init cost. Secondary
//! noisy block (same seeds, sigma=0.01*std(y_true)): medloss + fraction within
//! relative 1e-6 (floor 1e-12, suite formula) of per-case best median loss.
//! 2X CLASS: "Stringer-style peak models from given starts" (the 3 equations
//! above, suite estimate start). Metric: time-to-gate = median wall among
//! gate successes (>=3 needed), given vs peak/peakref/adapt. No src/ edits.

use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions, Model};

const PI: f64 = std::f64::consts::PI;
const TAU: f64 = std::f64::consts::TAU;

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
        (-2.0 * u1.ln()).sqrt() * (2.0 * TAU * u2).cos()
    }
    fn shuffle(&mut self, v: &mut [f64]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() * (i as f64 + 1.0)) as usize;
            v.swap(i, j.min(i));
        }
    }
}

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Rust twin of src/special.rs wrap() (modulo form on [-pi,pi), atan2 fallback).
fn wrap(d: f64) -> f64 {
    let y = d - TAU * ((d + PI) / TAU).floor();
    if d.abs() <= 1e6 && (-PI..PI).contains(&y) {
        y
    } else {
        d.sin().atan2(d.cos())
    }
}

fn circ_dist(a: f64, b: f64) -> f64 {
    wrap(a - b).abs()
}

// ------------------------------------------------------------------ equations

const EQS: [&str; 3] = ["double_gaussian", "idea_35", "idea_138"];

fn expr_for(eq: &str) -> String {
    let pi = format!("{:.17e}", PI);
    match eq {
        "double_gaussian" => format!(
            "b + a1*exp(-0.5*(wrap(x-m)/s)^2) + a2*exp(-0.5*(wrap(x-m-{pi})/s)^2)"
        ),
        "idea_35" => format!(
            "b + a1*exp(k*(cos(wrap(x-m))-1))*(1+r*tanh(wrap(x-m)/s)) + a2*exp(k*(cos(wrap(x-m-{pi}))-1))*(1-r*tanh(wrap(x-m-{pi})/s)) + h*cos(x-phi)"
        ),
        _ => // idea_138
            "b + a1*exp(-0.5*(wrap(x-mu1)/(s*exp(k*sin(wrap(x-mu1)))))**2) + a2*exp(-0.5*(wrap(x-mu2)/(s*exp(-k*sin(wrap(x-mu2)))))**2) + h*cos(x-phi)"
                .replace("**2", "^2"),
    }
}

fn names_for(eq: &str) -> Vec<String> {
    let raw: &[&str] = match eq {
        "double_gaussian" => &["b", "a1", "a2", "m", "s"],
        "idea_35" => &["b", "a1", "a2", "m", "k", "r", "s", "h", "phi"],
        _ => &["b", "a1", "a2", "mu1", "mu2", "s", "k", "h", "phi"],
    };
    raw.iter().map(|s| s.to_string()).collect()
}

/// Analytic model value (mirrors the compiled expr; wrap twin above).
fn model_val(eq: &str, xi: f64, th: &[f64]) -> f64 {
    match eq {
        "double_gaussian" => {
            let (b, a1, a2, m, s) = (th[0], th[1], th[2], th[3], th[4]);
            let d1 = wrap(xi - m) / s;
            let d2 = wrap(xi - m - PI) / s;
            b + a1 * (-0.5 * d1 * d1).exp() + a2 * (-0.5 * d2 * d2).exp()
        }
        "idea_35" => {
            let (b, a1, a2, m, k, r, s, h, phi) =
                (th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8]);
            let w1 = wrap(xi - m);
            let w2 = wrap(xi - m - PI);
            b + a1 * (k * (w1.cos() - 1.0)).exp() * (1.0 + r * (w1 / s).tanh())
                + a2 * (k * (w2.cos() - 1.0)).exp() * (1.0 - r * (w2 / s).tanh())
                + h * (xi - phi).cos()
        }
        _ => {
            let (b, a1, a2, mu1, mu2, s, k, h, phi) =
                (th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8]);
            let w1 = wrap(xi - mu1);
            let w2 = wrap(xi - mu2);
            let g1 = w1 / (s * (k * w1.sin()).exp());
            let g2 = w2 / (s * (-k * w2.sin()).exp());
            b + a1 * (-0.5 * g1 * g1).exp() + a2 * (-0.5 * g2 * g2).exp() + h * (xi - phi).cos()
        }
    }
}

fn loss_analytic(eq: &str, x: &[f64], y: &[f64], th: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (i, &xi) in x.iter().enumerate() {
        let r = model_val(eq, xi, th) - y[i];
        acc += r * r;
    }
    acc / x.len() as f64
}

fn var_y(y: &[f64]) -> f64 {
    let n = y.len() as f64;
    let mu = y.iter().sum::<f64>() / n;
    y.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / n
}

// ------------------------------------------------------------- suite given start

/// Exact Rust replica of estimate_peaks (stringer2019.py:92-102) + initial_params (:105-124).
fn suite_given(eq: &str, x: &[f64], y: &[f64]) -> Vec<f64> {
    let bins = 16usize;
    let mut sums = vec![0.0f64; bins];
    let mut cnts = vec![0.0f64; bins];
    for i in 0..x.len() {
        let t = x[i].rem_euclid(TAU);
        let idx = ((t / TAU * bins as f64) as usize).min(bins - 1);
        sums[idx] += y[i];
        cnts[idx] += 1.0;
    }
    let gmean = y.iter().sum::<f64>() / y.len() as f64;
    let means: Vec<f64> = (0..bins).map(|k| if cnts[k] > 0.0 { sums[k] / cnts[k] } else { gmean }).collect();
    let smooth: Vec<f64> = (0..bins)
        .map(|k| (means[(k + bins - 1) % bins] + 2.0 * means[k] + means[(k + 1) % bins]) / 4.0)
        .collect();
    let kk = (0..bins).max_by(|&a, &b| smooth[a].partial_cmp(&smooth[b]).unwrap()).unwrap();
    let b = smooth.iter().cloned().fold(f64::INFINITY, f64::min).max(0.0);
    let a1 = (smooth[kk] - b).max(1e-3);
    let a2 = (smooth[(kk + bins / 2) % bins] - b).max(0.05 * a1);
    let m = (kk as f64 + 0.5) * TAU / bins as f64;
    let s0 = 0.5f64;
    match eq {
        "double_gaussian" => vec![b, a1, a2, m, s0],
        "idea_35" => vec![b, a1, a2, m, 1.0 / (s0 * s0), 0.0, 1.0, 0.05 * a1, m],
        _ => vec![b, a1, a2, m, m + PI, s0, 0.0, 0.05 * a1, m], // idea_138
    }
}

// ---------------------------------------------------------------- peak estimator

struct PeakInfo {
    b: f64,
    a1: f64,
    a2: f64,
    c1: f64, // largest-peak centre in [-pi,pi)
    c2: f64, // second-peak centre
    s1: f64,
    s2: f64,
}

/// Circular moving average over sorted sequences (window ~len/32, odd, >=5).
fn circ_smooth(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let m = ys.len();
    let half = ((m / 64).max(2)).min(m / 4);
    let mut out = vec![0.0f64; m];
    let _ = xs;
    for i in 0..m {
        let mut acc = 0.0;
        for d in -(half as isize)..=(half as isize) {
            acc += ys[(i as isize + d).rem_euclid(m as isize) as usize];
        }
        out[i] = acc / (2 * half + 1) as f64;
    }
    out
}

/// Parabolic sub-sample centre around circular index p (in x units).
fn refine_centre(xs: &[f64], sm: &[f64], p: usize) -> f64 {
    let m = xs.len();
    let ym = sm[(p + m - 1) % m];
    let y0 = sm[p];
    let yp = sm[(p + 1) % m];
    let denom = ym - 2.0 * y0 + yp;
    let dxm = if p == 0 { xs[1] - xs[0] } else { xs[p] - xs[p - 1] };
    let dxp = if p == m - 1 { xs[0] + TAU - xs[m - 1] } else { xs[p + 1] - xs[p] };
    let dx = 0.5 * (dxm + dxp).max(1e-12);
    if denom >= 0.0 || !denom.is_finite() {
        return xs[p];
    }
    let off = 0.5 * (ym - yp) / denom;
    wrap(xs[p] + off.clamp(-1.0, 1.0) * dx)
}

/// Width sigma from circular half-max crossings around peak index p. None if not crossed.
fn halfmax_sigma(xs: &[f64], sm: &[f64], p: usize, level: f64) -> Option<f64> {
    let m = xs.len();
    let gap = |i: usize, j: usize| -> f64 {
        // forward circular distance xs[i] -> xs[j] (j = i+1 mod m)
        if j == 0 {
            xs[0] + TAU - xs[m - 1]
        } else {
            xs[j] - xs[i]
        }
    };
    // left crossing (unwrapped coords, peak at xs[p])
    let mut left = None;
    {
        let mut coord = xs[p];
        let mut prev_coord = xs[p];
        let mut prev_val = sm[p];
        for step in 1..m {
            let idx = (p + m - step) % m;
            let nxt = (idx + 1) % m;
            coord -= gap(idx, nxt);
            let v = sm[idx];
            if v <= level {
                let t = if prev_val > v { (prev_val - level) / (prev_val - v) } else { 0.0 };
                left = Some(prev_coord - t * (prev_coord - coord));
                break;
            }
            prev_coord = coord;
            prev_val = v;
        }
    }
    let mut right = None;
    {
        let mut coord = xs[p];
        let mut prev_coord = xs[p];
        let mut prev_val = sm[p];
        for step in 1..m {
            let idx = (p + step) % m;
            let prv = (idx + m - 1) % m;
            coord += gap(prv, idx);
            let v = sm[idx];
            if v <= level {
                let t = if prev_val > v { (prev_val - level) / (prev_val - v) } else { 0.0 };
                right = Some(prev_coord + t * (coord - prev_coord));
                break;
            }
            prev_coord = coord;
            prev_val = v;
        }
    }
    match (left, right) {
        (Some(l), Some(r)) if r > l => {
            let fwhm = r - l;
            if fwhm > 0.0 && fwhm <= PI {
                Some((fwhm / 2.354820045).clamp(0.08, 1.5))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Peak extraction on (possibly residual) data aligned with x. Returns None if degenerate.
fn extract_peaks(x: &[f64], yv: &[f64]) -> Option<PeakInfo> {
    let m = x.len();
    if m < 16 {
        return None;
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap());
    let xs: Vec<f64> = order.iter().map(|&i| x[i]).collect();
    let ys: Vec<f64> = order.iter().map(|&i| yv[i]).collect();
    let sm = circ_smooth(&xs, &ys);
    // local maxima (circular), sorted by height desc
    let mut loc: Vec<usize> = (0..m)
        .filter(|&i| sm[i] >= sm[(i + m - 1) % m] && sm[i] >= sm[(i + 1) % m])
        .collect();
    loc.sort_by(|&a, &b| sm[b].partial_cmp(&sm[a]).unwrap());
    // greedy: largest, then largest >=0.8 rad away (circular)
    let p1 = *loc.first()?;
    let mut p2 = (0..m).max_by(|&a, &b| sm[a].partial_cmp(&sm[b]).unwrap()).unwrap();
    for &cand in &loc {
        if circ_dist(xs[cand], xs[p1]) >= 0.8 {
            p2 = cand;
            break;
        }
    }
    if circ_dist(xs[p2], xs[p1]) < 0.8 {
        // fallback: argmax outside exclusion zone
        p2 = (0..m)
            .filter(|&i| circ_dist(xs[i], xs[p1]) >= 0.8)
            .max_by(|&a, &b| sm[a].partial_cmp(&sm[b]).unwrap())
            .unwrap_or(p1);
    }
    // baseline: 5% quantile of raw y
    let mut sorted_y = yv.to_vec();
    sorted_y.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let qi = ((0.05 * m as f64) as usize).min(m - 1);
    let b = sorted_y[qi];
    let h1 = (sm[p1] - b).max(1e-6);
    let h2 = (sm[p2] - b).max(1e-6);
    let s1 = halfmax_sigma(&xs, &sm, p1, b + 0.5 * h1).unwrap_or(0.5);
    let s2 = halfmax_sigma(&xs, &sm, p2, b + 0.5 * h2).unwrap_or(s1);
    let c1 = refine_centre(&xs, &sm, p1);
    let c2 = refine_centre(&xs, &sm, p2);
    Some(PeakInfo { b, a1: h1, a2: h2.max(0.02 * h1), c1, c2, s1, s2 })
}

fn shared_s(pk: &PeakInfo) -> f64 {
    ((pk.s1 * pk.a1 + pk.s2 * pk.a2) / (pk.a1 + pk.a2)).clamp(0.08, 1.5)
}

fn peak_init(eq: &str, x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    let pk = extract_peaks(x, y)?;
    let s = shared_s(&pk);
    Some(match eq {
        "double_gaussian" => vec![pk.b, pk.a1, pk.a2, pk.c1, s],
        "idea_35" => vec![pk.b, pk.a1, pk.a2, pk.c1, (1.0 / (s * s)).clamp(0.25, 64.0), 0.0, 1.0, 0.0, pk.c1],
        _ => vec![pk.b, pk.a1, pk.a2, pk.c1, pk.c2, s, 0.0, 0.0, pk.c1], // idea_138
    })
}

/// Centres (c1,c2) implied by a parameter vector, per equation.
fn centres_of(eq: &str, th: &[f64]) -> (f64, f64) {
    match eq {
        "double_gaussian" | "idea_35" => (th[3], wrap(th[3] + PI)),
        _ => (th[3], th[4]),
    }
}

/// Move centre j of th to `target` (antipode-adjusted for DG/35), add `damp` to its amplitude.
fn move_centre(eq: &str, th: &mut [f64], j: usize, target: f64, damp: f64) {
    match eq {
        "double_gaussian" | "idea_35" => {
            th[3] = if j == 0 { wrap(target) } else { wrap(target - PI) };
            if j == 0 {
                th[1] = (th[1] + damp).max(1e-3);
            } else {
                th[2] = (th[2] + damp).max(1e-3);
            }
        }
        _ => {
            if j == 0 {
                th[3] = wrap(target);
                th[1] = (th[1] + damp).max(1e-3);
            } else {
                th[4] = wrap(target);
                th[2] = (th[2] + damp).max(1e-3);
            }
        }
    }
}

/// (b) two refinement rounds: tiny 0.2 ms fit, then re-peak residual -> move nearer centre.
/// Returns (theta, init_ms incl. measured tiny fits). Falls back to plain peak init.
fn refined_init(model: &Model, eq: &str, x: &[f64], y: &[f64], theta0: &[f64], est_ms: f64) -> (Vec<f64>, f64) {
    let mut theta = theta0.to_vec();
    let mut total_ms = est_ms;
    let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = (ymax - ymin).max(1e-12);
    for _round in 0..2 {
        let opts = FitOptions { budget_ms: 0.2, ..Default::default() };
        let data = Data { x: vec![x.to_vec()], y: y.to_vec(), w: None, p0: Some(theta.clone()) };
        let t0 = Instant::now();
        let r = match model.fit(data, &opts) {
            Ok(r) => r,
            Err(_) => break,
        };
        total_ms += t0.elapsed().as_secs_f64() * 1e3;
        let th_fit = if r.loss.is_finite() && r.params.iter().all(|v| v.is_finite()) {
            r.params.clone()
        } else {
            theta.clone()
        };
        // residual in original x order
        let res: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| y[i] - model_val(eq, xi, &th_fit))
            .collect();
        let Some(pk) = extract_peaks(x, &res) else { break };
        // residual "baseline" here is its 5% quantile; peak height over it:
        let hr = pk.a1;
        if !(hr > 0.01 * range) {
            theta = th_fit;
            break;
        }
        let (c1, c2) = centres_of(eq, &th_fit);
        let j = if circ_dist(pk.c1, c1) <= circ_dist(pk.c1, c2) { 0 } else { 1 };
        let mut th_new = th_fit.clone();
        move_centre(eq, &mut th_new, j, pk.c1, hr);
        // accept only if it improves analytic loss (deterministic guard)
        if loss_analytic(eq, x, y, &th_new) < loss_analytic(eq, x, y, &th_fit) {
            theta = th_new;
        } else {
            theta = th_fit;
        }
    }
    (theta, total_ms)
}

// ------------------------------------------------------------------ cases

struct Case {
    x: Vec<f64>,
    y: Vec<f64>,
    truth: Vec<f64>,
    given: Vec<f64>,
    peak: Vec<f64>,
    peak_ms: f64,
    peakref: Vec<f64>,
    peakref_ms: f64,
    adapt: Vec<f64>,
    adapt_ms: f64,
    adapt_trig: bool,
    loss_given: f64,
    loss_peak: f64,
    loss_peakref: f64,
}

fn truth_for(eq: &str, rng: &mut Rng) -> Vec<f64> {
    let b = rng.range(0.05, 0.4);
    let a1 = rng.range(1.2, 3.0);
    let a2 = rng.range(0.4, 2.2);
    match eq {
        "double_gaussian" => {
            let m = rng.range(-2.8, 2.8);
            let s = rng.range(0.25, 0.8);
            vec![b, a1, a2, m, s]
        }
        "idea_35" => {
            let m = rng.range(-2.8, 2.8);
            let st = rng.range(0.25, 0.8);
            let k = 1.0 / (st * st);
            let r = rng.range(-0.6, 0.6);
            let s = rng.range(0.6, 1.4);
            let h = rng.range(-0.25, 0.25);
            let phi = rng.range(-PI, PI);
            vec![b, a1, a2, m, k, r, s, h, phi]
        }
        _ => {
            let mu1 = rng.range(-2.8, 2.8);
            let delta = rng.range(-0.7, 0.7);
            let mu2 = wrap(mu1 + PI + delta);
            let s = rng.range(0.25, 0.8);
            let k = rng.range(-0.8, 0.8);
            let h = rng.range(-0.25, 0.25);
            let phi = rng.range(-PI, PI);
            vec![b, a1, a2, mu1, mu2, s, k, h, phi]
        }
    }
}

fn make_case(model: &Model, eq_idx: usize, j: usize, m_pts: usize) -> Case {
    let eq = EQS[eq_idx];
    let mut rng = Rng(0x5354_5231u64 ^ ((eq_idx as u64 + 1) << 40) ^ ((j as u64 + 1) * 0x9e37_79b9));
    // shuffled angles in [-pi,pi)
    let mut x: Vec<f64> = (0..m_pts).map(|_| rng.range(-PI, PI)).collect();
    rng.shuffle(&mut x);
    let truth = truth_for(eq, &mut rng);
    let y: Vec<f64> = x.iter().map(|&xi| model_val(eq, xi, &truth)).collect();
    let given = suite_given(eq, &x, &y);
    // estimator (a): 30-run average timing (deterministic)
    let t0 = Instant::now();
    let mut pk = None;
    for _ in 0..30 {
        pk = peak_init(eq, &x, &y);
    }
    let peak_ms = t0.elapsed().as_secs_f64() * 1e3 / 30.0;
    let peak = pk.unwrap_or_else(|| given.clone());
    // estimator (b): measured single run (tiny fits inside)
    let (peakref, peakref_ms) = refined_init(model, eq, &x, &y, &peak, peak_ms);
    // (c) adaptive: threshold relative to Var(y)
    let lg = loss_analytic(eq, &x, &y, &given);
    let thresh = 1e-6 * var_y(&y).max(1e-12);
    let (adapt, adapt_ms, adapt_trig) = if lg <= thresh {
        (given.clone(), 0.0, false)
    } else {
        let lp = loss_analytic(eq, &x, &y, &peakref);
        if lp < lg {
            (peakref.clone(), peakref_ms, true)
        } else {
            (given.clone(), peakref_ms, true)
        }
    };
    let loss_peak = loss_analytic(eq, &x, &y, &peak);
    let loss_peakref = loss_analytic(eq, &x, &y, &peakref);
    Case {
        x,
        y,
        truth,
        loss_given: lg,
        loss_peak,
        loss_peakref,
        given,
        peak,
        peak_ms,
        peakref,
        peakref_ms,
        adapt,
        adapt_ms,
        adapt_trig,
    }
}

// ------------------------------------------------------------------ fit harness

#[derive(Clone)]
struct Rec {
    wall_ms: f64, // fit wall + init cost
    fit_wall_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    succ16: bool, // noise-free gate: loss <= 1e-16
    status: String,
}

fn run_fit_med(
    model: &Model,
    x: &[f64],
    y: &[f64],
    start: &[f64],
    budget_ms: f64,
    reps: usize,
    init_ms: f64,
) -> Rec {
    let opts = FitOptions { budget_ms, ..Default::default() };
    let mut timed: Vec<(f64, symbfitrs::FitResult)> = Vec::with_capacity(reps);
    for _ in 0..reps {
        let data = Data { x: vec![x.to_vec()], y: y.to_vec(), w: None, p0: Some(start.to_vec()) };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    let walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
    let med_wall = median(&walls);
    let (fw, r) = timed
        .iter()
        .find(|t| (t.0 - med_wall).abs() < 1e-12)
        .unwrap_or(&timed[timed.len() / 2])
        .clone();
    Rec {
        wall_ms: fw + init_ms,
        fit_wall_ms: fw,
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        succ16: r.loss.is_finite() && r.loss <= 1e-16,
        status: r.status.to_string(),
    }
}

struct Cell {
    label: &'static str,
    recs: Vec<Rec>,
}
impl Cell {
    fn med_wall(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.wall_ms).collect::<Vec<_>>())
    }
    fn med_wall_succ(&self) -> Option<f64> {
        let v: Vec<f64> = self.recs.iter().filter(|r| r.succ16).map(|r| r.wall_ms).collect();
        if v.len() >= 3 { Some(median(&v)) } else { None }
    }
    fn succ(&self) -> usize {
        self.recs.iter().filter(|r| r.succ16).count()
    }
    fn n_deadline(&self) -> usize {
        self.recs.iter().filter(|r| r.status == "deadline").count()
    }
    fn print(&self, budget: f64, noisy: bool) {
        if noisy {
            println!(
                "  B={:>4.0}ms {:<8} medwall(tot) {:9.3} medsteps {:>6.0} mednfev {:>6.0} medloss {:10.3e} deadline {}/{}",
                budget,
                self.label,
                self.med_wall(),
                median(&self.recs.iter().map(|r| r.steps as f64).collect::<Vec<_>>()),
                median(&self.recs.iter().map(|r| r.nfev as f64).collect::<Vec<_>>()),
                median(&self.recs.iter().map(|r| r.loss).collect::<Vec<_>>()),
                self.n_deadline(),
                self.recs.len()
            );
        } else {
            println!(
                "  B={:>4.0}ms {:<8} medwall(tot) {:9.3} medfit {:9.3} medsteps {:>6.0} mednfev {:>6.0} medloss {:10.2e} succ16 {}/{} deadline {}/{}",
                budget,
                self.label,
                self.med_wall(),
                median(&self.recs.iter().map(|r| r.fit_wall_ms).collect::<Vec<_>>()),
                median(&self.recs.iter().map(|r| r.steps as f64).collect::<Vec<_>>()),
                median(&self.recs.iter().map(|r| r.nfev as f64).collect::<Vec<_>>()),
                median(&self.recs.iter().map(|r| r.loss).collect::<Vec<_>>()),
                self.succ(),
                self.recs.len(),
                self.n_deadline(),
                self.recs.len()
            );
        }
    }
}

fn strat_of<'a>(c: &'a Case, label: &str) -> (&'a [f64], f64) {
    match label {
        "given" => (&c.given, 0.0),
        "peak" => (&c.peak, c.peak_ms),
        "peakref" => (&c.peakref, c.peakref_ms),
        _ => (&c.adapt, c.adapt_ms), // adapt
    }
}

fn main() {
    let reps: usize = std::env::var("STRINGERINIT_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(15);
    let n_cases: usize = std::env::var("STRINGERINIT_CASES").ok().and_then(|s| s.parse().ok()).unwrap_or(12);
    let m_pts: usize = std::env::var("STRINGERINIT_M").ok().and_then(|s| s.parse().ok()).unwrap_or(512);
    let noisy_on: bool = std::env::var("STRINGERINIT_NOISY").ok().and_then(|s| s.parse::<u32>().ok()).map(|v| v != 0).unwrap_or(true);

    println!("stringerinit: peak-finding starts for Stringer-style peak models.");
    println!("Audit: given = suite estimate (stringer2019.py:92-124: 16-bin argmax, s=0.5 fixed, antipodal a2); shipped configs n_perturbed=0 (configs/stringer2019_gratings.toml:18) so that IS the start. Gate slack/target: workload.py:191-202.");
    println!("Strategies: given | peak (sorted smooth, 2 local maxima, half-max s, q05 b) | peakref (+2x tiny-fit/residual-repeak) | adapt (loss(given)>1e-6*Var(y) -> peakref if better).");
    println!("Noise-free gate: loss<=1e-16. Budgets 5/25 ms, {reps} reps/case (record=median-wall rep), {n_cases} cases/eq, m={m_pts} shuffled [-pi,pi). Walls include measured init.\n");

    let strategies = ["given", "peak", "peakref", "adapt"];

    for eq_idx in 0..3 {
        let eq = EQS[eq_idx];
        let model = compile(&expr_for(eq), &["x".to_string()], Some(&names_for(eq))).unwrap();
        let cases: Vec<Case> = (0..n_cases).map(|j| make_case(&model, eq_idx, j, m_pts)).collect();
        let trig = cases.iter().filter(|c| c.adapt_trig).count();
        println!(
            "== {eq} (p={}): {} cases | init loss med: given {:.3e} peak {:.3e} peakref {:.3e} | peak_ms med {:.4} peakref_ms med {:.4} | adapt triggers {}/{} ==",
            cases[0].truth.len(),
            cases.len(),
            median(&cases.iter().map(|c| c.loss_given).collect::<Vec<_>>()),
            median(&cases.iter().map(|c| c.loss_peak).collect::<Vec<_>>()),
            median(&cases.iter().map(|c| c.loss_peakref).collect::<Vec<_>>()),
            median(&cases.iter().map(|c| c.peak_ms).collect::<Vec<_>>()),
            median(&cases.iter().map(|c| c.peakref_ms).collect::<Vec<_>>()),
            trig,
            cases.len()
        );
        // ---- noise-free A/B ----
        for &budget in &[5.0f64, 25.0] {
            let mut cells: Vec<Cell> = vec![];
            for &label in &strategies {
                let mut cell = Cell { label, recs: vec![] };
                for c in &cases {
                    let (start, im) = strat_of(c, label);
                    cell.recs.push(run_fit_med(&model, &c.x, &c.y, start, budget, reps, im));
                }
                cell.print(budget, false);
                cells.push(cell);
            }
            let by = |lbl: &str| cells.iter().find(|c| c.label == lbl).unwrap();
            let ratio = |a: &Cell, b: &Cell| match (a.med_wall_succ(), b.med_wall_succ()) {
                (Some(x), Some(y)) => format!("{:.2}x (succ-med {:.3} vs {:.3} ms)", x / y, x, y),
                _ => format!("n/a (<3 succ on a side; medwall ratio {:.2}x)", a.med_wall() / b.med_wall().max(1e-9)),
            };
            println!(
                "  -> B={budget:.0}ms time-to-gate given/peak {} (succ given {}/{} peak {}/{}) | given/peakref {} (succ {}/{}) | given/adapt {} (succ {}/{})",
                ratio(by("given"), by("peak")), by("given").succ(), n_cases, by("peak").succ(), n_cases,
                ratio(by("given"), by("peakref")), by("peakref").succ(), n_cases,
                ratio(by("given"), by("adapt")), by("adapt").succ(), n_cases
            );
        }
        // ---- noisy secondary (real-stringer style) ----
        if noisy_on {
            // deterministic noise per case (fresh rng stream, fixed seed base)
            let noisy: Vec<(Vec<f64>, Vec<f64>)> = cases
                .iter()
                .enumerate()
                .map(|(j, c)| {
                    let mut rng = Rng(0x4e4f_4953u64 ^ ((eq_idx as u64 + 1) << 40) ^ ((j as u64 + 1) * 0x2545_f491));
                    let sig = 0.01 * var_y(&c.y).sqrt();
                    let yn: Vec<f64> = c.y.iter().map(|&v| v + sig * rng.normal()).collect();
                    (c.x.clone(), yn)
                })
                .collect();
            // starts (given/peak/peakref/adapt) recomputed on noisy y would be ideal;
            // here reuse noise-free starts EXCEPT given/peak recomputed cheaply:
            // (peakref/adapt reuse = conservative for peak methods; noted.)
            println!("  -- noisy secondary (sigma=0.01*std(y_true); starts given/peak recomputed on noisy y, peakref/adapt reused from noise-free --");
            // per-case best median loss across strategies for relative success
            let mut medloss: std::collections::HashMap<&str, Vec<f64>> = std::collections::HashMap::new();
            for &budget in &[5.0f64, 25.0] {
                for &label in &strategies {
                    let mut cell = Cell { label, recs: vec![] };
                    let mut per_case_med = vec![];
                    for (j, c) in cases.iter().enumerate() {
                        let (xn, yn) = &noisy[j];
                        let (start_owned, im) = match label {
                            "given" => (suite_given(eq, xn, yn), 0.0),
                            "peak" => (peak_init(eq, xn, yn).unwrap_or_else(|| c.peak.clone()), c.peak_ms),
                            _ => {
                                let (s, i2) = strat_of(c, label);
                                (s.to_vec(), i2)
                            }
                        };
                        let rec = run_fit_med(&model, xn, yn, &start_owned, budget, reps, im);
                        per_case_med.push(rec.loss);
                        cell.recs.push(rec);
                    }
                    cell.print(budget, true);
                    medloss.insert(label, per_case_med);
                }
                // relative 1e-6 success vs per-case best median
                let ng = cases.len();
                let best: Vec<f64> = (0..ng)
                    .map(|j| strategies.iter().map(|s| medloss[*s][j]).fold(f64::INFINITY, f64::min))
                    .collect();
                for &label in &strategies {
                    let ok = (0..ng)
                        .filter(|&j| {
                            let l = medloss[label][j];
                            let r = best[j];
                            l.is_finite() && (l - r) <= 1e-6 * r.max(1e-12)
                        })
                        .count();
                    println!("    noisy B={budget:.0}ms {label:<8} rel1e-6-of-best {ok}/{ng}");
                }
            }
        }
        println!();
    }
    println!("Done. 2x class: Stringer-style peak models (double_gaussian/idea_35/idea_138) from given (suite-estimate) starts; see per-eq time-to-gate ratios above.");
}
