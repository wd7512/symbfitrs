//! A/B for the generic in-driver black-box linearisation start
//! (`lin-init` feature, `FitOptions.linear_init`) through the real fit
//! driver, against the bin-only tanh linearisation in `tanhinit.rs`
//! (reported there as 3.0x pooled at p>=32 for coupled_tanh, NE+Cholesky,
//! gate 10/10 per p/budget cell).
//!
//! Families (all single-variable, noiseless):
//! * coupled_tanh: `tanh(sum_k t_k cos(k pi x)/sqrt(p))`, p in {8,32,64,99},
//!   m = max(64,4p), x = linspace(0,1,m), truth and far start both
//!   U[-1.5,1.5]^p draws (seeds 201..=210, same generator order as
//!   `tanhinit.rs`, so far starts match the bin-only experiment).
//! * coupled_sin / coupled_exp / coupled_sigmoid: the same static design
//!   under sin / exp / sigmoid, p in {8,32}, seeds 301../401../501..,
//!   truth U[-0.8,0.8]^p (sin: kept on the principal branch, see the
//!   printed max|z|) resp. U[-1,1]^p, far starts U[-1.5,1.5]^p.
//! * damped control: `exp(-a x) sin(b x) + c`, m=5000 on [0,10], truth
//!   [0.8,2.3,0.4], perturbed starts (seeds 601..610). Not link-affine:
//!   the affinity check must reject every link and keep p0 (identical
//!   steps/nfev/params to the base fit is the receipt).
//!
//! Modes per case: `base` (linear_init off, far start), `lin` (linear_init
//! on, same far start; wall includes probes+solve+guard inside the fit),
//! and for coupled_tanh only `ext` (fit from the analytically computed
//! candidate `D^+ g^{-1}(clip999 y)` with the bin's NE+Cholesky solve,
//! wall = fit-only + per-seed solve time — the `tanhinit.rs` linNE mode
//! modulo the 0.999 vs 0.99 clip; `lin` minus `ext` fit-only wall is the
//! generic probe+solve+guard overhead estimate).
//!
//! Protocol: 10 seeds/case, 15 reps/seed (env LININIT_REPS overrides;
//! per-seed record = median-wall rep), budgets 5/25 ms. Gate: loss
//! <= 1e-16 AND status in {converged,stalled} AND ordered max|dtheta|
//! <= 1e-4. Primary 2x class: coupled_tanh at p>=32 pooled (30 records
//! per budget/mode), success-median speedup base/lin — the same class
//! and statistic as the bin-only 3.0x claim.
//! Build with `--features lininit` (enables `symbfitrs/lin-init`).
#![allow(dead_code)]

use std::collections::HashMap;
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::{compile, Data, FitOptions, Model};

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
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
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

fn max_dtheta(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max)
}

#[derive(Clone)]
struct Rec {
    wall_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    maxd: f64,
    gate: bool,
    params: Vec<f64>,
}

fn run_med(
    model: &Model,
    x: &[f64],
    y: &[f64],
    truth: &[f64],
    start: &[f64],
    budget_ms: f64,
    reps: usize,
    linear_init: bool,
    extra_init_ms: f64,
) -> Rec {
    #[cfg(feature = "lininit")]
    let opts = FitOptions {
        budget_ms,
        linear_init,
        ..Default::default()
    };
    #[cfg(not(feature = "lininit"))]
    let opts = FitOptions {
        budget_ms,
        ..Default::default()
    };
    #[cfg(not(feature = "lininit"))]
    let _ = linear_init;
    let mut timed: Vec<(f64, symbfitrs::FitResult)> = Vec::new();
    for _ in 0..reps {
        let data = Data {
            x: vec![x.to_vec()],
            y: y.to_vec(),
            w: None,
            p0: Some(start.to_vec()),
        };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    let walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
    let med_wall = median(&walls);
    let idx = timed
        .iter()
        .position(|t| t.0 == med_wall)
        .unwrap_or(timed.len() / 2);
    let (fw, r) = timed[idx].clone();
    let maxd = max_dtheta(&r.params, truth);
    let gate = r.loss <= 1e-16
        && (r.status == "converged" || r.status == "stalled")
        && maxd <= 1e-4;
    Rec {
        wall_ms: fw + extra_init_ms,
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        maxd,
        gate,
        params: r.params,
    }
}

struct Cell {
    label: String,
    recs: Vec<Rec>,
}

impl Cell {
    fn new(label: &str) -> Self {
        Cell { label: label.to_string(), recs: vec![] }
    }
    fn med_wall(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.wall_ms).collect::<Vec<_>>())
    }
    fn med_wall_succ(&self) -> Option<f64> {
        let v: Vec<f64> = self.recs.iter().filter(|r| r.gate).map(|r| r.wall_ms).collect();
        if v.len() >= 3 {
            Some(median(&v))
        } else {
            None
        }
    }
    fn succ(&self) -> usize {
        self.recs.iter().filter(|r| r.gate).count()
    }
    fn print(&self, budget: f64) {
        println!(
            "  B={budget:>4.0}ms {:<8} medwall {:9.3} medsteps {:>6.0} mednfev {:>6.0} medloss {:10.2e} medmaxd {:8.1e} gate {}/{}",
            self.label,
            self.med_wall(),
            median(&self.recs.iter().map(|r| r.steps as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.nfev as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.loss).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.maxd).collect::<Vec<_>>()),
            self.succ(),
            self.recs.len()
        );
    }
}

fn speedup(base: &Cell, other: &Cell) -> String {
    match (base.med_wall_succ(), other.med_wall_succ()) {
        (Some(b), Some(o)) => format!(
            "{:.2}x succ-median (base {:.3} ms n={} vs {} {:.3} ms n={})",
            b / o,
            b,
            base.succ(),
            other.label,
            o,
            other.succ()
        ),
        _ => format!(
            "n/a succ-median (medwall ratio {:.2}x; gate base {}/{} vs {} {}/{})",
            base.med_wall() / other.med_wall().max(1e-12),
            base.succ(),
            base.recs.len(),
            other.label,
            other.succ(),
            other.recs.len()
        ),
    }
}

// ------------------------------------------------------------ coupled cases

#[derive(Clone, Copy)]
enum LinkKind {
    Tanh,
    Sin,
    Exp,
    Sigmoid,
}

fn apply_link(kind: LinkKind, z: f64) -> f64 {
    match kind {
        LinkKind::Tanh => z.tanh(),
        LinkKind::Sin => z.sin(),
        LinkKind::Exp => z.exp(),
        LinkKind::Sigmoid => 1.0 / (1.0 + (-z).exp()),
    }
}

/// Same clips as the in-driver links (z0 = g^{-1}(g(0)) = 0 for all four).
fn invert_link(kind: LinkKind, v: f64) -> f64 {
    match kind {
        LinkKind::Tanh => v.clamp(-0.999, 0.999).atanh(),
        LinkKind::Sin => v.clamp(-1.0, 1.0).asin(),
        LinkKind::Exp => v.ln(),
        LinkKind::Sigmoid => {
            let c = v.clamp(0.001, 0.999);
            (c / (1.0 - c)).ln()
        }
    }
}

fn coupled_expr(kind: LinkKind, p: usize) -> (String, Vec<String>) {
    let pi = std::f64::consts::PI;
    let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
    let terms: Vec<String> = (0..p)
        .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
        .collect();
    let inner = format!("({})/{:.17e}", terms.join("+"), (p as f64).sqrt());
    let expr = match kind {
        LinkKind::Tanh => format!("tanh({inner})"),
        LinkKind::Sin => format!("sin({inner})"),
        LinkKind::Exp => format!("exp({inner})"),
        LinkKind::Sigmoid => format!("1/(1+exp(-{inner}))"),
    };
    (expr, names)
}

/// Analytic candidate via NE+Cholesky (SVD fallback), timed — the
/// `tanhinit.rs` linNE solve, reused here as the external proxy for the
/// generic in-driver candidate (identical maths for pure `g(D theta)`).
fn solve_ne_timed(d: &DMatrix<f64>, b: &[f64]) -> (Vec<f64>, f64) {
    let t0 = Instant::now();
    let bv = DVector::from_vec(b.to_vec());
    let gram = d.tr_mul(d);
    let rhs = d.tr_mul(&bv);
    let th = match nalgebra::Cholesky::new(gram) {
        Some(chol) => chol.solve(&rhs).iter().copied().collect::<Vec<f64>>(),
        None => {
            let svd = d.clone().svd(true, true);
            let smax = svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
            match svd.solve(&bv, smax * 1e-12) {
                Ok(x) => x.iter().copied().collect(),
                Err(_) => vec![0.0; b.len()],
            }
        }
    };
    (th, t0.elapsed().as_secs_f64() * 1e3)
}

struct CoupledCase {
    x: Vec<f64>,
    y: Vec<f64>,
    truth: Vec<f64>,
    far: Vec<f64>,
    design: DMatrix<f64>,
    ext_theta: Vec<f64>,
    ext_init_ms: f64,
    ext_loss: f64,
    ext_err: f64,
    far_loss: f64,
    max_abs_z: f64,
}

fn design_loss(kind: LinkKind, c: &CoupledCase, th: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for i in 0..c.x.len() {
        let z: f64 = (0..th.len()).map(|k| c.design[(i, k)] * th[k]).sum();
        let r = apply_link(kind, z) - c.y[i];
        acc += r * r;
    }
    acc / c.x.len() as f64
}

fn coupled_case(kind: LinkKind, p: usize, seed: u64, truth_range: (f64, f64)) -> CoupledCase {
    let m = 64usize.max(4 * p);
    let x = linspace(m, 0.0, 1.0);
    let sqrtp = (p as f64).sqrt();
    let design = DMatrix::<f64>::from_fn(m, p, |i, k| {
        (std::f64::consts::PI * k as f64 * x[i]).cos() / sqrtp
    });
    let mut rng = Rng(seed);
    let truth: Vec<f64> = (0..p).map(|_| rng.range(truth_range.0, truth_range.1)).collect();
    let far: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
    let mut y = Vec::with_capacity(m);
    let mut max_abs_z = 0.0f64;
    for i in 0..m {
        let z: f64 = (0..p).map(|k| design[(i, k)] * truth[k]).sum();
        max_abs_z = max_abs_z.max(z.abs());
        y.push(apply_link(kind, z));
    }
    let b: Vec<f64> = y.iter().map(|&v| invert_link(kind, v)).collect();
    let (ext_theta, ext_init_ms) = solve_ne_timed(&design, &b);
    let ext_err = max_dtheta(&ext_theta, &truth);
    // Placeholder fields filled below (design_loss needs the case shell).
    let mut c = CoupledCase {
        x,
        y,
        truth,
        far,
        design,
        ext_theta,
        ext_init_ms,
        ext_loss: 0.0,
        ext_err,
        far_loss: 0.0,
        max_abs_z,
    };
    c.ext_loss = design_loss(kind, &c, &c.ext_theta.clone());
    c.far_loss = design_loss(kind, &c, &c.far.clone());
    c
}

// ------------------------------------------------------------------- driver

fn run_family(
    label: &str,
    kind: LinkKind,
    ps: &[usize],
    seeds: &[u64],
    truth_range: (f64, f64),
    reps: usize,
    include_ext: bool,
    pooled: Option<&mut HashMap<(u64, String), Vec<Rec>>>,
) {
    let mut pooled = pooled;
    println!("== {label} ==");
    for &p in ps {
        let (expr, names) = coupled_expr(kind, p);
        let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
        let cases: Vec<CoupledCase> = seeds.iter().map(|&s| coupled_case(kind, p, s, truth_range)).collect();
        println!(
            "p={p} m={} | ext candidate (analytic proxy): med loss {:.3e} med max|dtheta| {:.2e} med solve {:.3} ms | far loss med {:.3e} | max|z_true| worst-seed {:.2}",
            cases[0].x.len(),
            median(&cases.iter().map(|c| c.ext_loss).collect::<Vec<_>>()),
            median(&cases.iter().map(|c| c.ext_err).collect::<Vec<_>>()),
            median(&cases.iter().map(|c| c.ext_init_ms).collect::<Vec<_>>()),
            median(&cases.iter().map(|c| c.far_loss).collect::<Vec<_>>()),
            cases.iter().map(|c| c.max_abs_z).fold(0.0f64, f64::max)
        );
        for &budget in &[5.0f64, 25.0] {
            let mut base = Cell::new("base");
            let mut lin = Cell::new("lin");
            let mut ext = Cell::new("ext");
            for c in &cases {
                base.recs.push(run_med(&model, &c.x, &c.y, &c.truth, &c.far, budget, reps, false, 0.0));
                lin.recs.push(run_med(&model, &c.x, &c.y, &c.truth, &c.far, budget, reps, true, 0.0));
                if include_ext {
                    ext.recs.push(run_med(
                        &model,
                        &c.x,
                        &c.y,
                        &c.truth,
                        &c.ext_theta,
                        budget,
                        reps,
                        false,
                        c.ext_init_ms,
                    ));
                }
            }
            base.print(budget);
            lin.print(budget);
            println!("  -> base/lin: {}", speedup(&base, &lin));
            if include_ext {
                ext.print(budget);
                println!("  -> base/ext: {}", speedup(&base, &ext));
                println!(
                    "  -> lin/ext succ-median ratio {:.3} (generic probe+solve+guard overhead proxy; ext wall incl. analytic solve)",
                    lin.med_wall_succ().zip(ext.med_wall_succ()).map(|(l, e)| l / e).unwrap_or(f64::NAN)
                );
            }
            if p >= 32 {
                if let Some(pool) = pooled.as_deref_mut() {
                    pool.entry((budget as u64, "base".to_string())).or_default().extend(base.recs.iter().cloned());
                    pool.entry((budget as u64, "lin".to_string())).or_default().extend(lin.recs.iter().cloned());
                    if include_ext {
                        pool.entry((budget as u64, "ext".to_string())).or_default().extend(ext.recs.iter().cloned());
                    }
                }
            }
        }
        println!();
    }
}

fn print_pooled(pool: &HashMap<(u64, String), Vec<Rec>>) {
    println!("== POOLED coupled_tanh p>=32 (primary 2x class, 30 records/budget/mode) ==");
    for &budget in &[5u64, 25] {
        let get = |label: &str| pool.get(&(budget, label.to_string())).map(|recs| Cell {
            label: label.to_string(),
            recs: recs.clone(),
        });
        let (Some(base), Some(lin)) = (get("base"), get("lin")) else {
            continue;
        };
        println!(
            "B={budget}ms base gate {}/{} medwall {:.3} | lin gate {}/{} medwall {:.3} | base/lin {}",
            base.succ(),
            base.recs.len(),
            base.med_wall(),
            lin.succ(),
            lin.recs.len(),
            lin.med_wall(),
            speedup(&base, &lin)
        );
        if let Some(ext) = get("ext") {
            println!(
                "B={budget}ms ext  gate {}/{} medwall {:.3} | base/ext {} | lin/ext succ ratio {}",
                ext.succ(),
                ext.recs.len(),
                ext.med_wall(),
                speedup(&base, &ext),
                match (lin.med_wall_succ(), ext.med_wall_succ()) {
                    (Some(l), Some(e)) => format!("{:.3}x", l / e),
                    _ => "n/a".to_string(),
                }
            );
        }
    }
    println!();
}

// ------------------------------------------------------------- damped control

struct DampedCase {
    x: Vec<f64>,
    y: Vec<f64>,
    truth: Vec<f64>,
    p0: Vec<f64>,
}

fn run_damped(reps: usize) {
    println!("== damped control (must reject; p0 kept) ==");
    let truth = vec![0.8, 2.3, 0.4];
    let x = linspace(5000, 0.0, 10.0);
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| (-truth[0] * xi).exp() * (truth[1] * xi).sin() + truth[2])
        .collect();
    let model = compile("exp(-a*x)*sin(b*x)+c", &["x".to_string()], None).unwrap();
    let cases: Vec<DampedCase> = (601..=610u64)
        .map(|seed| {
            let mut rng = Rng(seed);
            DampedCase {
                x: x.clone(),
                y: y.clone(),
                truth: truth.clone(),
                p0: vec![rng.range(0.3, 1.2), rng.range(1.2, 3.2), rng.range(-0.5, 0.8)],
            }
        })
        .collect();
    for &budget in &[5.0f64, 25.0] {
        let mut base = Cell::new("base");
        let mut lin = Cell::new("lin");
        for c in &cases {
            base.recs.push(run_med(&model, &c.x, &c.y, &c.truth, &c.p0, budget, reps, false, 0.0));
            lin.recs.push(run_med(&model, &c.x, &c.y, &c.truth, &c.p0, budget, reps, true, 0.0));
        }
        base.print(budget);
        lin.print(budget);
        let identical = base
            .recs
            .iter()
            .zip(&lin.recs)
            .filter(|(b, l)| {
                b.steps == l.steps && b.nfev == l.nfev && max_dtheta(&b.params, &l.params) < 1e-12
            })
            .count();
        println!(
            "  -> identical trajectories (steps+nfev+params) {identical}/10 seeds; med wall diff lin-base {:.3} ms (rejected-probe overhead proxy: f at 0 + Jacobian at 0 + f at random point, no candidate)",
            lin.med_wall() - base.med_wall()
        );
    }
    println!();
}

#[cfg(not(feature = "lininit"))]
fn main() {
    println!("lininit bin needs --features lininit (symbfitrs/lin-init)");
}

#[cfg(feature = "lininit")]
fn main() {
    run();
}

#[cfg(feature = "lininit")]
fn run() {
    let reps: usize = std::env::var("LININIT_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(15);
    println!("lininit: generic in-driver linearisation start (FitOptions.linear_init) A/B.");
    println!("10 seeds/family-p, {reps} reps/seed (record = median-wall rep), budgets 5/25 ms.");
    println!("modes: base=far start, lin on; ext (coupled_tanh only)=analytic candidate start, wall incl. analytic NE solve.");
    println!("gate: loss<=1e-16 AND status in {{converged,stalled}} AND max|dtheta|<=1e-4 (ordered).\n");

    let mut pooled: HashMap<(u64, String), Vec<Rec>> = HashMap::new();
    run_family(
        "coupled_tanh (primary; bin-only claim: 3.0x pooled p>=32 NE+Cholesky, gate 10/10)",
        LinkKind::Tanh,
        &[8, 32, 64, 99],
        &(201..=210u64).collect::<Vec<_>>(),
        (-1.5, 1.5),
        reps,
        true,
        Some(&mut pooled),
    );
    print_pooled(&pooled);
    run_family("coupled_sin (sin of static design)", LinkKind::Sin, &[8, 32], &(301..=310u64).collect::<Vec<_>>(), (-0.8, 0.8), reps, false, None);
    run_family("coupled_exp (exp of static design, y>0)", LinkKind::Exp, &[8, 32], &(401..=410u64).collect::<Vec<_>>(), (-1.0, 1.0), reps, false, None);
    run_family("coupled_sigmoid (sigmoid of static design)", LinkKind::Sigmoid, &[8, 32], &(501..=510u64).collect::<Vec<_>>(), (-1.0, 1.0), reps, false, None);
    run_damped(reps);
    println!("Done. Primary 2x class: coupled_tanh p>=32 pooled base/lin success-median speedup (above).");
}
