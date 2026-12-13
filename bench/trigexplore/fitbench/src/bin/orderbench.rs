//! Sortedness-policy A/B (`order-policy` prototype): identical problems in
//! the exact build and in the `orderpol` build.
//! Usage: cargo run --release --offline --manifest-path \
//!   bench/trigexplore/fitbench/Cargo.toml --bin orderbench
//!        ... --features orderpol --bin orderbench
//! Sections: (1) raw tape evals at m=5000 — damped fj/f and sinmix fj/sep
//! on sorted vs shuffled x, plus a single-op sin control — printing each
//! bound's `kernel_mode()`; (2) fit-level: Stringer-2019-like shuffled
//! cases (idea_125 / idea_35 / idea_138 forms copied from
//! bench/suites/stringer2019.py EQUATIONS, estimate_peaks /
//! initial_params starts as in stringerprof.rs, m=1712 angles, small
//! Gaussian noise, 5 cases per equation) and the same cases with sorted
//! angles as control. Success = suite relative target (loss <= 0.8*L0,
//! the workload _suite reference at denom=1), status != failure.
//! Env: ORDERBENCH_REPS (fit reps, median wall; default 7),
//! ORDERBENCH_BUDGET_MS (default 2000), ORDERBENCH_SKIP_FITS=1,
//! ORDERBENCH_SKIP_TAPES=1.

use std::hint::black_box;
use std::time::Instant;

use symbfitrs::tape::Bound;
use symbfitrs::{compile, Data, FitOptions};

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
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

fn shuffled(mut v: Vec<f64>, seed: u64) -> Vec<f64> {
    let (mut s, mut i) = (seed, v.len());
    while i > 1 {
        i -= 1;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = (s % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v
}

/// Direction-invariant monotonicity over strict adjacent comparisons.
fn mono(xs: &[f64]) -> f64 {
    let (mut a, mut d) = (0usize, 0usize);
    for w in xs.windows(2) {
        a += usize::from(w[1] > w[0]);
        d += usize::from(w[1] < w[0]);
    }
    if a + d == 0 {
        1.0
    } else {
        a.max(d) as f64 / (a + d) as f64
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

fn timeit(rounds: usize, reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..reps {
            f();
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / reps as f64);
    }
    best
}

// ---------------------------------------------------------------- tapes

fn tape_section() {
    println!("== TAPES m=5000 (best-of-rounds ns/elem of eval) ==");
    // Damped oscillator f / fj.
    let x_sorted: Vec<f64> = (0..5000).map(|i| i as f64 * 10.0 / 4999.0).collect();
    let x_shuf = shuffled(x_sorted.clone(), 0x5eed_0001);
    let c = compile("exp(-a*x)*sin(b*x)+c", &["x".to_string()], None).unwrap();
    for (label, x) in [("sorted", &x_sorted), ("shuffled", &x_shuf)] {
        let mut bf = Bound::new(c.f.clone(), std::slice::from_ref(x), x.len(), 3).unwrap();
        let mut bfj = Bound::new(c.fj.clone(), std::slice::from_ref(x), x.len(), 3).unwrap();
        let mut out = vec![0.0f64; x.len()];
        let th = [0.8, 2.3, 0.4];
        let tf = timeit(7, 200, || {
            bf.eval(&th);
            bf.output_into(0, &mut out);
            black_box(out[0]);
        });
        let tfj = timeit(7, 200, || {
            bfj.eval(&th);
            bfj.output_into(0, &mut out);
            black_box(out[0]);
        });
        println!(
            "damped {label:<9} mono={:.3} kernel={} f {:.0} ns ({:.2} ns/elem) fj {:.0} ns ({:.2} ns/elem)",
            mono(x),
            bf.kernel_mode(),
            tf,
            tf / 5000.0,
            tfj,
            tfj / 5000.0
        );
        // Rotating-theta supplement (LM-like: theta changes every eval, so
        // the branch predictor cannot memorise one fixed argument order).
        let mut bfj_r = Bound::new(c.fj.clone(), std::slice::from_ref(x), x.len(), 3).unwrap();
        let mut k: usize = 0;
        let tr = timeit(7, 200, || {
            let th_r = [0.8, 2.3 + 0.13 * (((k % 17) as f64) - 8.0) / 8.0, 0.4];
            k += 1;
            bfj_r.eval(&th_r);
            bfj_r.output_into(0, &mut out);
            black_box(out[0]);
        });
        println!(
            "damped fj rot-theta {label:<9} mono={:.3} kernel={} fj {:.0} ns ({:.2} ns/elem)",
            mono(x),
            bfj_r.kernel_mode(),
            tr,
            tr / 5000.0
        );
    }
    // Single-op sin control.
    let cs = compile("sin(a*x)", &["x".to_string()], None).unwrap();
    for (label, x) in [("sorted", &x_sorted), ("shuffled", &x_shuf)] {
        let mut b = Bound::new(cs.f.clone(), std::slice::from_ref(x), x.len(), 1).unwrap();
        let mut out = vec![0.0f64; x.len()];
        let t = timeit(7, 400, || {
            b.eval(&[2.3]);
            b.output_into(0, &mut out);
            black_box(out[0]);
        });
        println!(
            "sin(a*x) {label:<9} mono={:.3} kernel={} f {:.0} ns ({:.2} ns/elem)",
            mono(x),
            b.kernel_mode(),
            t,
            t / 5000.0
        );
    }
    // Sin mixture p=50 sep / fj at m=5000.
    let mut expr = String::new();
    for i in 0..25 {
        if i > 0 {
            expr.push('+');
        }
        expr.push_str(&format!("a{i}*sin(b{i}*x)"));
    }
    let xs_sorted: Vec<f64> = (0..5000).map(|i| i as f64 / 4999.0).collect();
    let xs_shuf = shuffled(xs_sorted.clone(), 0x5eed_0002);
    let c2 = compile(&expr, &["x".to_string()], None).unwrap();
    let th2: Vec<f64> = (0..50)
        .map(|j| if j % 2 == 0 { 1.0 } else { 1.0 + j as f64 })
        .collect();
    for (label, x) in [("sorted", &xs_sorted), ("shuffled", &xs_shuf)] {
        let sep = c2.sep.clone().expect("sep tape");
        let mut bs = Bound::new(sep, std::slice::from_ref(x), x.len(), 50).unwrap();
        let mut bfj = Bound::new(c2.fj.clone(), std::slice::from_ref(x), x.len(), 50).unwrap();
        let mut out = vec![0.0f64; x.len()];
        let ts = timeit(5, 50, || {
            bs.eval(&th2);
            bs.output_into(0, &mut out);
            black_box(out[0]);
        });
        let tfj = timeit(5, 50, || {
            bfj.eval(&th2);
            bfj.output_into(0, &mut out);
            black_box(out[0]);
        });
        println!(
            "sinmix50 {label:<9} mono={:.3} kernel={} sep {:.0} ns ({:.2} ns/elem) fj {:.0} ns ({:.2} ns/elem) fjops={}",
            mono(x),
            bs.kernel_mode(),
            ts,
            ts / 5000.0,
            tfj,
            tfj / 5000.0,
            bfj.n_dynamic_ops()
        );
        // Rotating-theta supplement for the fj tape (see damped above).
        let mut bfj_r = Bound::new(c2.fj.clone(), std::slice::from_ref(x), x.len(), 50).unwrap();
        let mut th_r = th2.clone();
        let mut k: usize = 0;
        let tr = timeit(5, 50, || {
            let scale = 1.0 + 0.02 * (((k % 13) as f64) - 6.0) / 6.0;
            k += 1;
            for j in (1..th_r.len()).step_by(2) {
                th_r[j] = th2[j] * scale;
            }
            bfj_r.eval(&th_r);
            bfj_r.output_into(0, &mut out);
            black_box(out[0]);
        });
        println!(
            "sinmix50 fj rot-theta {label:<9} mono={:.3} kernel={} fj {:.0} ns ({:.2} ns/elem)",
            mono(x),
            bfj_r.kernel_mode(),
            tr,
            tr / 5000.0
        );
    }
}

// ---------------------------------------------------------------- fits

fn wrap(d: f64) -> f64 {
    d.sin().atan2(d.cos())
}

#[derive(Clone, Copy, PartialEq)]
enum Eq {
    Idea125,
    Idea35,
    Idea138,
}

impl Eq {
    fn name(self) -> &'static str {
        match self {
            Eq::Idea125 => "idea_125",
            Eq::Idea35 => "idea_35",
            Eq::Idea138 => "idea_138",
        }
    }
    fn params(self) -> Vec<String> {
        // Suite order (stringer2019.py EQUATIONS); compile() without an
        // explicit list would order by first appearance in the string.
        match self {
            Eq::Idea125 => ["b", "a1", "a2", "m", "s", "r1", "g1", "r2", "g2"],
            Eq::Idea35 => ["b", "a1", "a2", "m", "k", "r", "s", "h", "phi"],
            Eq::Idea138 => ["b", "a1", "a2", "mu1", "mu2", "s", "k", "h", "phi"],
        }
        .iter()
        .map(|s| s.to_string())
        .collect()
    }
    fn expr(self) -> String {
        let pi = format!("{PI:.17e}");
        match self {
            Eq::Idea125 => format!(
                "b + a1*exp(-0.5*((wrap(theta-m)/s)^2))*(1 + r1*sin(wrap(theta-m)/s) + g1*sin(2*wrap(theta-m)/s)) \
                 + a2*exp(-0.5*((wrap(theta-m-{pi})/s)^2))*(1 + r2*sin(wrap(theta-m-{pi})/s) + g2*sin(2*wrap(theta-m-{pi})/s))"
            ),
            Eq::Idea35 => format!(
                "b + a1*exp(k*(cos(wrap(theta-m)) - 1))*(1 + r*tanh(wrap(theta-m)/s)) \
                 + a2*exp(k*(cos(wrap(theta-m-{pi})) - 1))*(1 - r*tanh(wrap(theta-m-{pi})/s)) + h*cos(theta-phi)"
            ),
            Eq::Idea138 => format!(
                "b + a1*exp(-0.5*((wrap(theta-mu1)/(s*exp(k*sin(wrap(theta-mu1)))))^2)) \
                 + a2*exp(-0.5*((wrap(theta-mu2)/(s*exp(-k*sin(wrap(theta-mu2)))))^2)) + h*cos(theta-phi)"
            ),
        }
    }
    fn eval(self, p: &[f64], t: f64) -> f64 {
        match self {
            Eq::Idea125 => {
                let (b, a1, a2, m, s, r1, g1, r2, g2) =
                    (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
                let w1 = wrap(t - m) / s;
                let w2 = wrap(t - m - PI) / s;
                b + a1 * (-0.5 * w1 * w1).exp() * (1.0 + r1 * w1.sin() + g1 * (2.0 * w1).sin())
                    + a2 * (-0.5 * w2 * w2).exp() * (1.0 + r2 * w2.sin() + g2 * (2.0 * w2).sin())
            }
            Eq::Idea35 => {
                let (b, a1, a2, m, k, r, s, h, phi) =
                    (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
                b + a1
                    * (k * (wrap(t - m).cos() - 1.0)).exp()
                    * (1.0 + r * (wrap(t - m) / s).tanh())
                    + a2 * (k * (wrap(t - m - PI).cos() - 1.0)).exp()
                        * (1.0 - r * (wrap(t - m - PI) / s).tanh())
                    + h * (t - phi).cos()
            }
            Eq::Idea138 => {
                let (b, a1, a2, mu1, mu2, s, k, h, phi) =
                    (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
                let w1 = wrap(t - mu1);
                let w2 = wrap(t - mu2);
                let d1 = w1 / (s * (k * w1.sin()).exp());
                let d2 = w2 / (s * (-k * w2.sin()).exp());
                b + a1 * (-0.5 * d1 * d1).exp() + a2 * (-0.5 * d2 * d2).exp() + h * (t - phi).cos()
            }
        }
    }
    fn true_params(self, rng: &mut Rng) -> Vec<f64> {
        let b = rng.range(0.0, 2.0);
        let a1 = rng.range(8.0, 15.0);
        let a2 = rng.range(5.0, 12.0);
        let m = rng.range(0.0, TAU);
        match self {
            Eq::Idea125 => vec![
                b,
                a1,
                a2,
                m,
                rng.range(0.4, 0.7),
                rng.range(-0.4, 0.4),
                rng.range(-0.3, 0.3),
                rng.range(-0.4, 0.4),
                rng.range(-0.3, 0.3),
            ],
            Eq::Idea35 => vec![
                b,
                a1,
                a2,
                m,
                rng.range(2.0, 6.0),
                rng.range(-0.4, 0.4),
                rng.range(0.8, 1.3),
                rng.range(0.2, 1.0),
                rng.range(0.0, TAU),
            ],
            Eq::Idea138 => vec![
                b,
                a1,
                a2,
                m,
                m + PI,
                rng.range(0.4, 0.7),
                rng.range(-0.6, 0.6),
                rng.range(0.2, 1.0),
                rng.range(0.0, TAU),
            ],
        }
    }
}

/// estimate_peaks replica (stringer2019.py:92-102; see stringerprof.rs).
fn start_params(eq: Eq, theta: &[f64], y: &[f64]) -> Vec<f64> {
    let bins = 16usize;
    let (mut sums, mut cnts) = (vec![0.0; bins], vec![0.0; bins]);
    for i in 0..theta.len() {
        let idx = ((theta[i].rem_euclid(TAU) / TAU * bins as f64) as usize).min(bins - 1);
        sums[idx] += y[i];
        cnts[idx] += 1.0;
    }
    let present: Vec<f64> = (0..bins)
        .filter(|&k| cnts[k] > 0.0)
        .map(|k| sums[k] / cnts[k])
        .collect();
    let gmean = present.iter().sum::<f64>() / present.len().max(1) as f64;
    let means: Vec<f64> = (0..bins)
        .map(|k| {
            if cnts[k] > 0.0 {
                sums[k] / cnts[k]
            } else {
                gmean
            }
        })
        .collect();
    let smooth: Vec<f64> = (0..bins)
        .map(|k| (means[(k + bins - 1) % bins] + 2.0 * means[k] + means[(k + 1) % bins]) / 4.0)
        .collect();
    let mut kk = 0usize;
    for k in 1..bins {
        if smooth[k] > smooth[kk] {
            kk = k;
        }
    }
    let b = smooth
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min)
        .max(0.0);
    let a1 = (smooth[kk] - b).max(1e-3);
    let a2 = (smooth[(kk + bins / 2) % bins] - b).max(0.05 * a1);
    let m = (kk as f64 + 0.5) * TAU / bins as f64;
    let s = 0.5;
    match eq {
        Eq::Idea125 => vec![b, a1, a2, m, s, 0.0, 0.0, 0.0, 0.0],
        Eq::Idea35 => vec![b, a1, a2, m, 1.0 / (s * s), 0.0, 1.0, 0.05 * a1, m],
        Eq::Idea138 => vec![b, a1, a2, m, m + PI, s, 0.0, 0.05 * a1, m],
    }
}

struct CaseData {
    theta: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    loss0: f64,
}

fn make_case(eq: Eq, idx: usize, shuffled_order: bool) -> CaseData {
    let m = 1712usize;
    let mut rng = Rng(0x57_0000 + (eq as u64) * 1000 + idx as u64 * 77 + 13);
    let truth = eq.true_params(&mut rng);
    let theta_sorted: Vec<f64> = (0..m).map(|i| TAU * i as f64 / (m - 1) as f64).collect();
    let theta = if shuffled_order {
        shuffled(theta_sorted, 0x57_1000 + (eq as u64) * 1000 + idx as u64)
    } else {
        theta_sorted
    };
    // Same noise stream per case in both orders (assigned in row order).
    let mut nrng = Rng(0x57_2000 + (eq as u64) * 1000 + idx as u64 * 131);
    let y: Vec<f64> = theta
        .iter()
        .map(|&t| eq.eval(&truth, t) + 0.15 * nrng.normal())
        .collect();
    let p0 = start_params(eq, &theta, &y);
    let loss0 = theta
        .iter()
        .zip(&y)
        .map(|(&t, &yy)| {
            let r = eq.eval(&p0, t) - yy;
            r * r
        })
        .sum::<f64>()
        / m as f64;
    CaseData {
        theta,
        y,
        p0,
        loss0,
    }
}

fn fit_section() {
    let reps: usize = std::env::var("ORDERBENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let budget_ms: f64 = std::env::var("ORDERBENCH_BUDGET_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000.0);
    println!(
        "== FITS Stringer-like (m=1712, reps={reps}, budget={budget_ms:.0}ms, target=0.8*L0) =="
    );
    for eq in [Eq::Idea125, Eq::Idea35, Eq::Idea138] {
        let model = compile(&eq.expr(), &["theta".to_string()], Some(&eq.params())).unwrap();
        for order in ["shuffled", "sorted"] {
            let (mut walls, mut succ) = (Vec::new(), 0usize);
            for c in 0..5 {
                let case = make_case(eq, c, order == "shuffled");
                let target = 0.8 * case.loss0;
                let opts = FitOptions {
                    budget_ms,
                    ..Default::default()
                };
                let mut timed = Vec::new();
                for _ in 0..reps {
                    let data = Data {
                        x: vec![case.theta.clone()],
                        y: case.y.clone(),
                        w: None,
                        p0: Some(case.p0.clone()),
                    };
                    let t0 = Instant::now();
                    let r = model.fit(data, &opts).unwrap();
                    timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
                }
                timed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let (wall, r) = &timed[timed.len() / 2];
                let ok = r.loss <= target
                    && r.status != "failure"
                    && r.params.iter().all(|v| v.is_finite());
                succ += usize::from(ok);
                walls.push(*wall);
                println!(
                    "{:<10} {} case{} mono={:.3} med {:8.3} ms {:<10} steps {:>4} loss {:12.5e} succ {} (L0 {:.4e})",
                    eq.name(),
                    order,
                    c,
                    mono(&case.theta),
                    wall,
                    r.status,
                    r.steps,
                    r.loss,
                    if ok { "Y" } else { "N" },
                    case.loss0
                );
            }
            println!(
                "  >> {} {}: median-of-cases {:.3} ms, total {:.3} ms, success {}/5",
                eq.name(),
                order,
                median(&walls),
                walls.iter().sum::<f64>(),
                succ
            );
        }
    }
}

fn main() {
    let mode = if cfg!(feature = "orderpol") {
        "order-policy"
    } else {
        "exact"
    };
    println!("== orderbench mode: {mode} ==");
    if std::env::var_os("ORDERBENCH_SKIP_TAPES").is_none() {
        tape_section();
    }
    if std::env::var_os("ORDERBENCH_SKIP_FITS").is_none() {
        fit_section();
    }
}
