//! Linearisation-based starts for tanh-type models: A/B test.
//!
//! coupled_tanh (bench/models/families.py:73-85, bench/fitter/export.py:78-80):
//!   f(x) = tanh( sum_k theta_k cos(k*pi*x) / sqrt(p) ) = tanh(D theta),
//! D static (parameter-independent). Since atanh(tanh(z)) = z,
//!   theta0 = D^+ atanh(clip(y, -c, c))
//! is an exact linear-LS inversion up to clipping/saturation. Primary clip
//! c = 0.99 (task spec), truncated SVD (sigma <= 1e-12*smax dropped).
//! Strategies per case: `far` (bench box draw U[-1.5,1.5], synthetic.py far),
//! `near` (truth + 0.05*3*N(0,1), synthetic.py near; oracle-perturbed bench
//! start, kept as reference), `lin` (theta0 above, truncated SVD),
//! `linNE` (same theta0 via normal equations+Cholesky, SVD fallback;
//! ceiling probe -- D here is full-rank cond~1.4 so NE is exact and far
//! cheaper than a full SVD), `lin0.7` (0.7*theta0, scaled),
//! `blend` (0.5*far + 0.5*theta0).
//!
//! Protocol (coupled_tanh): p in {8,32,64,99}, m = max(64,4p) (synthetic.py:81),
//! x = linspace(0,1,m), truth U[-1.5,1.5]^p, 10 seeds (201..=210), budgets
//! 5 ms and 25 ms, 7 reps/seed (per-seed record = rep with median wall;
//! env TANHINIT_REPS overrides).
//! `lin*` walls include the per-seed init cost (fresh SVD of D + solve,
//! timed per seed); `far`/`near` walls are fit-only. Gate success:
//! loss <= 1e-16 AND status in {converged,stalled} AND max|dtheta| <= 1e-4
//! (scale-suite param_tol, workload.py _suite). Direct ordered dtheta:
//! justified iff D is full rank (reported per p); no permutation symmetry
//! exists for distinct cos(k*pi*x) columns.
//!
//! Secondary (labelled, gate-synthetic shapes workload.py:72,75):
//! sigmoid a/(1+exp(-b(x-c)))+d and gaussian a*exp(-b(x-c)^2)+d, p=4,
//! m=210, truth U[0.3,1.7]^4, given start truth*U[0.87,1.13] (workload.py:68).
//! Cold linearisation inits (a,d resp. d estimated from data, logit resp.
//! log(y-d) linear/quadratic LS, then a,d refit by 2-param linear LS).
//! Gate here: loss <= 1e-16 AND max|dtheta| <= 1e-5 (workload default).
//!
//! Determinism: xorshift RNG with fixed seeds (copied from fitbench
//! main.rs), deterministic nalgebra SVD. No src/ edits; public API only.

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
    fn normal(&mut self) -> f64 {
        let u1 = self.next().max(1e-300);
        let u2 = self.next();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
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

/// Truncated-SVD LS solve: singular values below eps_rel*smax are dropped.
fn svd_solve(svd: &nalgebra::SVD<f64, nalgebra::Dyn, nalgebra::Dyn>, b: &[f64], eps_rel: f64) -> Vec<f64> {
    let smax = svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
    let bv = DVector::from_vec(b.to_vec());
    match svd.solve(&bv, smax * eps_rel) {
        Ok(x) => x.iter().copied().collect(),
        Err(_) => vec![0.0; b.len()],
    }
}

fn rank_at(svals: &[f64], eps_rel: f64) -> usize {
    let smax = svals.iter().cloned().fold(0.0f64, f64::max);
    svals.iter().filter(|&&s| s > eps_rel * smax).count()
}

/// Fresh-SVD truncated solve (the honest per-fit driver cost), timed.
fn lin_solve_timed(d: &DMatrix<f64>, b: &[f64], eps_rel: f64) -> (Vec<f64>, f64) {
    let t0 = Instant::now();
    let svd = d.clone().svd(true, true);
    let th = svd_solve(&svd, b, eps_rel);
    (th, t0.elapsed().as_secs_f64() * 1e3)
}

/// Normal-equations + Cholesky solve (fallback: truncated SVD), timed.
/// Legitimate ceiling probe here: D has cond ~1.4 (Gram cond ~2), full rank,
/// so NE loses nothing vs SVD but costs O(m p^2 + p^3/3) instead of a
/// full SVD. In rank-deficient cases Cholesky fails and we fall back.
fn lin_solve_ne_timed(d: &DMatrix<f64>, b: &[f64], eps_rel: f64) -> (Vec<f64>, f64) {
    let t0 = Instant::now();
    let bv = DVector::from_vec(b.to_vec());
    let gram = d.tr_mul(d);
    let rhs = d.tr_mul(&bv);
    let th = match nalgebra::Cholesky::new(gram.clone()) {
        Some(chol) => chol.solve(&rhs).iter().copied().collect::<Vec<f64>>(),
        None => {
            let svd = d.clone().svd(true, true);
            svd_solve(&svd, b, eps_rel)
        }
    };
    (th, t0.elapsed().as_secs_f64() * 1e3)
}

// ---------------------------------------------------------------- coupled_tanh

struct CTanhCase {
    p: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    design: DMatrix<f64>,
    theta_true: Vec<f64>,
    far: Vec<f64>,
    near: Vec<f64>,
    theta0: Vec<f64>,
    init_ms: f64,
    theta0_ne: Vec<f64>,
    init_ms_ne: f64,
}

fn coupled_expr(p: usize) -> (String, Vec<String>) {
    let pi = std::f64::consts::PI;
    let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
    let terms: Vec<String> = (0..p)
        .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
        .collect();
    let expr = format!("tanh(({terms})/{:.17e})", (p as f64).sqrt(), terms = terms.join("+"));
    (expr, names)
}

fn coupled_tanh_case(p: usize, seed: u64) -> CTanhCase {
    let m = 64.max(4 * p);
    let x = linspace(m, 0.0, 1.0);
    let sqrtp = (p as f64).sqrt();
    let design = DMatrix::<f64>::from_fn(m, p, |i, k| {
        (std::f64::consts::PI * k as f64 * x[i]).cos() / sqrtp
    });
    let mut rng = Rng(seed);
    let theta_true: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
    let far: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
    let near: Vec<f64> = theta_true.iter().map(|&t| t + 0.05 * 3.0 * rng.normal()).collect();
    let y: Vec<f64> = (0..m)
        .map(|i| {
            let z: f64 = (0..p).map(|k| design[(i, k)] * theta_true[k]).sum();
            z.tanh()
        })
        .collect();
    // Primary linearisation: clip 0.99, truncated SVD eps_rel 1e-12, timed fresh.
    let b: Vec<f64> = y.iter().map(|&v| v.clamp(-0.99, 0.99).atanh()).collect();
    let (theta0, init_ms) = lin_solve_timed(&design, &b, 1e-12);
    let (theta0_ne, init_ms_ne) = lin_solve_ne_timed(&design, &b, 1e-12);
    CTanhCase { p, x, y, design, theta_true, far, near, theta0, init_ms, theta0_ne, init_ms_ne }
}

fn ctanh_loss(c: &CTanhCase, th: &[f64]) -> f64 {
    let m = c.x.len();
    let mut acc = 0.0f64;
    for i in 0..m {
        let z: f64 = (0..c.p).map(|k| c.design[(i, k)] * th[k]).sum();
        let r = z.tanh() - c.y[i];
        acc += r * r;
    }
    acc / m as f64
}

fn max_dtheta(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max)
}

struct Rec {
    wall_ms: f64, // total incl. init where applicable
    fit_wall_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    maxd: f64,
    gate: bool,
    loss_ok: bool,
}

fn run_fit_med(
    model: &Model,
    x: &[f64],
    y: &[f64],
    start: &[f64],
    tt: &[f64],
    budget_ms: f64,
    reps: usize,
    init_ms: f64,
    param_tol: f64,
) -> Rec {
    let opts = FitOptions { budget_ms, ..Default::default() };
    let mut timed: Vec<(f64, symbfitrs::FitResult)> = Vec::new();
    for _ in 0..reps {
        let data = Data { x: vec![x.to_vec()], y: y.to_vec(), w: None, p0: Some(start.to_vec()) };
        let t0 = Instant::now();
        let r = model.fit(data, &opts).unwrap();
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    let walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
    let med_wall = median(&walls);
    // Per-seed record = rep whose wall is the median (first such rep).
    let (fw, r) = timed
        .iter()
        .find(|t| (t.0 - med_wall).abs() < 1e-12)
        .unwrap_or(&timed[timed.len() / 2])
        .clone();
    let maxd = max_dtheta(&r.params, tt);
    let loss_ok = r.loss <= 1e-16;
    let gate = loss_ok
        && (r.status == "converged" || r.status == "stalled")
        && maxd <= param_tol;
    Rec {
        wall_ms: fw + init_ms,
        fit_wall_ms: fw,
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        maxd,
        gate,
        loss_ok,
    }
}

struct Cell {
    label: String,
    recs: Vec<Rec>,
}

impl Cell {
    fn med_wall(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.wall_ms).collect::<Vec<_>>())
    }
    fn med_fit_wall(&self) -> f64 {
        median(&self.recs.iter().map(|r| r.fit_wall_ms).collect::<Vec<_>>())
    }
    fn med_wall_succ(&self) -> Option<f64> {
        let v: Vec<f64> = self.recs.iter().filter(|r| r.gate).map(|r| r.wall_ms).collect();
        if v.len() >= 3 { Some(median(&v)) } else { None }
    }
    fn succ(&self) -> usize {
        self.recs.iter().filter(|r| r.gate).count()
    }
    fn loss_ok(&self) -> usize {
        self.recs.iter().filter(|r| r.loss_ok).count()
    }
    fn print(&self, budget: f64) {
        println!(
            "  B={:>4.0}ms {:<8} medwall(tot) {:9.3} medfit {:9.3} medsteps {:>6.0} mednfev {:>6.0} medloss {:10.2e} medmaxd {:8.1e} gate {}/{} lossok {}/{}",
            budget,
            self.label,
            self.med_wall(),
            self.med_fit_wall(),
            median(&self.recs.iter().map(|r| r.steps as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.nfev as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.loss).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.maxd).collect::<Vec<_>>()),
            self.succ(),
            self.recs.len(),
            self.loss_ok(),
            self.recs.len()
        );
    }
}

fn run_coupled_tanh(reps: usize) {
    let seeds: Vec<u64> = (201..=210).collect();
    println!("== coupled_tanh: linearisation starts (primary) ==");
    println!("p in {{8,32,64,99}}, m=max(64,4p), seeds 201..=210 (10), budgets 5/25 ms, {reps} reps/seed (record=median-wall rep)");
    println!("strategies: far=box draw U[-1.5,1.5]; near=truth+0.05*3*N; lin=theta0(atanh clip0.99, truncSVD 1e-12); linNE=same via NE+Cholesky; lin0.7=0.7*theta0; blend=0.5*far+0.5*theta0");
    println!("lin* wall includes fresh-SVD init (per seed, timed); gate: loss<=1e-16 & status in {{converged,stalled}} & max|dtheta|<=1e-4 (ordered)\n");

    // p>=32 pooled records for the 2x class summary: (budget, strategy) -> recs
    let mut pooled: std::collections::HashMap<(u64, String), Vec<Rec>> = std::collections::HashMap::new();

    for &p in &[8usize, 32, 64, 99] {
        let (expr, names) = coupled_expr(p);
        let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
        let cases: Vec<CTanhCase> = seeds.iter().map(|&s| coupled_tanh_case(p, s)).collect();

        // Design conditioning (same D for all seeds at this p).
        let d = &cases[0].design;
        let svd = d.clone().svd(true, true);
        let svals: Vec<f64> = svd.singular_values.iter().copied().collect();
        let smax = svals.iter().cloned().fold(0.0f64, f64::max);
        let smin = svals.iter().cloned().fold(f64::INFINITY, f64::min);
        let rank12 = rank_at(&svals, 1e-12);
        let init_ms_med = median(&cases.iter().map(|c| c.init_ms).collect::<Vec<_>>());
        let init_ms_ne_med = median(&cases.iter().map(|c| c.init_ms_ne).collect::<Vec<_>>());

        // ---- Init quality (pre-LM losses, analytic) ----
        let mut l_far = vec![];
        let mut l_near = vec![];
        let mut l_ones = vec![];
        let mut l_lin = vec![];
        let mut l_lin999 = vec![];
        let mut l_s07 = vec![];
        let mut l_blend = vec![];
        let mut e_lin = vec![];
        let mut sat = vec![];
        for c in &cases {
            l_far.push(ctanh_loss(c, &c.far));
            l_near.push(ctanh_loss(c, &c.near));
            l_ones.push(ctanh_loss(c, &vec![1.0; p]));
            l_lin.push(ctanh_loss(c, &c.theta0));
            e_lin.push(max_dtheta(&c.theta0, &c.theta_true));
            let scaled: Vec<f64> = c.theta0.iter().map(|&v| 0.7 * v).collect();
            l_s07.push(ctanh_loss(c, &scaled));
            let bl: Vec<f64> = c.far.iter().zip(&c.theta0).map(|(&f, &t)| 0.5 * f + 0.5 * t).collect();
            l_blend.push(ctanh_loss(c, &bl));
            let b999: Vec<f64> = c.y.iter().map(|&v| v.clamp(-0.999, 0.999).atanh()).collect();
            let th999 = svd_solve(&svd, &b999, 1e-12);
            l_lin999.push(ctanh_loss(c, &th999));
            let zsat = (0..c.x.len())
                .filter(|&i| {
                    let z: f64 = (0..p).map(|k| c.design[(i, k)] * c.theta_true[k]).sum();
                    z.abs() > 0.99f64.atanh()
                })
                .count() as f64
                / c.x.len() as f64;
            sat.push(zsat);
        }
        let l_lin_ne: Vec<f64> = cases.iter().map(|c| ctanh_loss(c, &c.theta0_ne)).collect();
        println!(
            "p={p} m={} cond={:.3} smin/smax={:.3e} rank@1e-12={rank12}/{p} freshSVD+solve med {:.3} ms NE+Chol med {:.3} ms | sat|z|>atanh(.99) med {:.1}%",
            cases[0].x.len(),
            smax / smin,
            smin / smax,
            init_ms_med,
            init_ms_ne_med,
            100.0 * median(&sat)
        );
        println!("  init loss linNE(clip.99) med {:.3e}", median(&l_lin_ne));
        println!(
            "  init loss(med over seeds): far {:.3e} near {:.3e} ones {:.3e} lin(clip.99) {:.3e} lin(clip.999) {:.3e} lin0.7 {:.3e} blend {:.3e} | med max|theta0-tt| {:.2e}",
            median(&l_far), median(&l_near), median(&l_ones), median(&l_lin),
            median(&l_lin999), median(&l_s07), median(&l_blend), median(&e_lin)
        );

        // ---- Fit A/B ----
        let strat_names = ["far", "near", "lin", "linNE", "lin0.7", "blend"];
        for &budget in &[5.0f64, 25.0] {
            for name in strat_names {
                let mut cell = Cell { label: name.to_string(), recs: vec![] };
                for c in &cases {
                    let (start, ims): (Vec<f64>, f64) = match name {
                        "far" => (c.far.clone(), 0.0),
                        "near" => (c.near.clone(), 0.0),
                        "lin" => (c.theta0.clone(), c.init_ms),
                        "linNE" => (c.theta0_ne.clone(), c.init_ms_ne),
                        "lin0.7" => (c.theta0.iter().map(|&v| 0.7 * v).collect(), c.init_ms),
                        _ => (
                            c.far.iter().zip(&c.theta0).map(|(&f, &t)| 0.5 * f + 0.5 * t).collect(),
                            c.init_ms,
                        ),
                    };
                    let rec = run_fit_med(&model, &c.x, &c.y, &start, &c.theta_true, budget, reps, ims, 1e-4);
                    if p >= 32 {
                        pooled.entry((budget as u64, name.to_string())).or_default();
                        // store a copy without moving rec's fields out below: push via reference clone pattern
                        pooled.get_mut(&(budget as u64, name.to_string())).unwrap().push(Rec {
                            wall_ms: rec.wall_ms,
                            fit_wall_ms: rec.fit_wall_ms,
                            steps: rec.steps,
                            nfev: rec.nfev,
                            loss: rec.loss,
                            maxd: rec.maxd,
                            gate: rec.gate,
                            loss_ok: rec.loss_ok,
                        });
                    }
                    cell.recs.push(rec);
                }
                cell.print(budget);
            }
        }
        println!();
    }

    println!("== 2x class summary: coupled_tanh fits at p>=32 (pooled p=32,64,99; 30 seeds/budget) ==");
    for &budget in &[5u64, 25] {
        for name in ["far", "near", "lin", "linNE", "lin0.7", "blend"] {
            if let Some(recs) = pooled.get(&(budget, name.to_string())) {
                let cell = Cell { label: name.to_string(), recs: recs.iter().map(clone_rec).collect() };
                println!(
                    "  B={budget:>2}ms {:<8} pooled gate {}/{} lossok {}/{} medwall(tot) {:.3} medwall(succ-only) {}",
                    name,
                    cell.succ(),
                    cell.recs.len(),
                    cell.loss_ok(),
                    cell.recs.len(),
                    cell.med_wall(),
                    match cell.med_wall_succ() {
                        Some(v) => format!("{v:.3} ms"),
                        None => "n/a (<3 succ)".to_string(),
                    }
                );
            }
        }
        // explicit far-vs-lin and far-vs-linNE success-median ratios
        let far = pooled.get(&(budget, "far".to_string()));
        if let Some(f) = far {
            let fc = Cell { label: "far".into(), recs: f.iter().map(clone_rec).collect() };
            for name in ["lin", "linNE"] {
                if let Some(l) = pooled.get(&(budget, name.to_string())) {
                    let lc = Cell { label: name.into(), recs: l.iter().map(clone_rec).collect() };
                    match (fc.med_wall_succ(), lc.med_wall_succ()) {
                        (Some(fw), Some(lw)) => println!(
                            "  B={budget:>2}ms SPEEDUP far/{name} on gate-success medians: {:.2}x (far {:.3} ms n={} vs {name} {:.3} ms n={}); gate counts far {}/30 {name} {}/30",
                            fw / lw, fw, fc.succ(), lw, lc.succ(), fc.succ(), lc.succ()
                        ),
                        _ => println!(
                            "  B={budget:>2}ms SPEEDUP far/{name}: n/a (insufficient gate successes for a succ-median); gate counts far {}/30 {name} {}/30",
                            fc.succ(), lc.succ()
                        ),
                    }
                }
            }
        }
    }
    println!();
}

fn clone_rec(r: &Rec) -> Rec {
    Rec {
        wall_ms: r.wall_ms,
        fit_wall_ms: r.fit_wall_ms,
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        maxd: r.maxd,
        gate: r.gate,
        loss_ok: r.loss_ok,
    }
}

// ------------------------------------------------- secondary: sigmoid/gaussian

#[allow(dead_code)]
struct SecCase {
    fam: &'static str,
    expr: &'static str,
    names: Vec<String>,
    x: Vec<f64>,
    y: Vec<f64>,
    given: Vec<f64>,
    tt: Vec<f64>,
    init: Vec<f64>,
    init_ms: f64,
    fallback: bool,
}

fn sec_loss(fam: &str, x: &[f64], y: &[f64], th: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (i, &xi) in x.iter().enumerate() {
        let f = if fam == "sigmoid" {
            th[0] / (1.0 + (-th[1] * (xi - th[2])).exp()) + th[3]
        } else {
            th[0] * (-th[1] * (xi - th[2]).powi(2)).exp() + th[3]
        };
        acc += (f - y[i]).powi(2);
    }
    acc / x.len() as f64
}

fn ls2(cols: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let m = b.len();
    let n = cols.len();
    let a = DMatrix::<f64>::from_fn(m, n, |i, j| cols[j][i]);
    let svd = a.svd(true, true);
    svd_solve(&svd, b, 1e-12)
}

fn sigmoid_case(seed: u64) -> SecCase {
    let m = 210usize;
    let x = linspace(m, 0.05, 2.0);
    let mut rng = Rng(seed ^ 0x51ab);
    let tt: Vec<f64> = (0..4).map(|_| rng.range(0.3, 1.7)).collect();
    let given: Vec<f64> = tt.iter().map(|&t| t * rng.range(0.87, 1.13)).collect();
    let y: Vec<f64> = x.iter().map(|&xi| tt[0] / (1.0 + (-tt[1] * (xi - tt[2])).exp()) + tt[3]).collect();
    let t0 = Instant::now();
    let (mut init, mut fallback) = (given.clone(), false);
    let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (a0, d0) = (ymax - ymin, ymin);
    if a0 > 0.0 {
        let z: Vec<f64> = y.iter().map(|&v| ((v - d0) / a0).clamp(0.01, 0.99)).collect();
        let logit: Vec<f64> = z.iter().map(|&v| (v / (1.0 - v)).ln()).collect();
        let ones = vec![1.0; m];
        let sol = ls2(&[x.clone(), ones], &logit);
        let (slope, inter) = (sol[0], sol[1]);
        if slope > 1e-12 {
            let c0 = -inter / slope;
            let s: Vec<f64> = x.iter().map(|&xi| 1.0 / (1.0 + (-slope * (xi - c0)).exp())).collect();
            let ones2 = vec![1.0; m];
            let ad = ls2(&[s, ones2], &y);
            init = vec![ad[0], slope, c0, ad[1]];
        } else {
            fallback = true;
        }
    } else {
        fallback = true;
    }
    let init_ms = t0.elapsed().as_secs_f64() * 1e3;
    SecCase {
        fam: "sigmoid",
        expr: "a/(1+exp(-b*(x-c)))+d",
        names: ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect(),
        x, y, given, tt, init, init_ms, fallback,
    }
}

fn gaussian_case(seed: u64) -> SecCase {
    let m = 210usize;
    let x = linspace(m, 0.05, 2.0);
    let mut rng = Rng(seed ^ 0x9e37);
    let tt: Vec<f64> = (0..4).map(|_| rng.range(0.3, 1.7)).collect();
    let given: Vec<f64> = tt.iter().map(|&t| t * rng.range(0.87, 1.13)).collect();
    let y: Vec<f64> = x.iter().map(|&xi| tt[0] * (-tt[1] * (xi - tt[2]).powi(2)).exp() + tt[3]).collect();
    let t0 = Instant::now();
    let (mut init, mut fallback) = (given.clone(), false);
    let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let d0 = 0.9 * ymin;
    let yy: Vec<f64> = y.iter().map(|&v| v - d0).collect();
    if ymin > 0.0 && yy.iter().all(|&v| v > 0.0) {
        let logy: Vec<f64> = yy.iter().map(|&v| v.ln()).collect();
        let x2: Vec<f64> = x.iter().map(|&v| v * v).collect();
        let ones = vec![1.0; m];
        let sol = ls2(&[x2, x.clone(), ones], &logy);
        let (qa, qb) = (sol[0], sol[1]);
        if qa < 0.0 {
            let b0 = -qa;
            let c0 = qb / (2.0 * b0);
            let s: Vec<f64> = x.iter().map(|&xi| (-b0 * (xi - c0).powi(2)).exp()).collect();
            let ones2 = vec![1.0; m];
            let ad = ls2(&[s, ones2], &y);
            init = vec![ad[0], b0, c0, ad[1]];
        } else {
            fallback = true;
        }
    } else {
        fallback = true;
    }
    let init_ms = t0.elapsed().as_secs_f64() * 1e3;
    SecCase {
        fam: "gaussian",
        expr: "a*exp(-b*(x-c)^2)+d",
        names: ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect(),
        x, y, given, tt, init, init_ms, fallback,
    }
}

fn run_secondary() {
    println!("== SECONDARY (labelled): gate-synthetic sigmoid / gaussian, p=4, m=210, 10 seeds ==");
    println!("given = truth*U[0.87,1.13] (workload.py:68); init = cold linearisation (see header). Gate: loss<=1e-16 & max|dtheta|<=1e-5.\n");
    for fam in ["sigmoid", "gaussian"] {
        let cases: Vec<SecCase> = (201..=210u64)
            .map(|s| if fam == "sigmoid" { sigmoid_case(s) } else { gaussian_case(s) })
            .collect();
        let model = compile(cases[0].expr, &["x".to_string()], Some(&cases[0].names)).unwrap();
        let fb = cases.iter().filter(|c| c.fallback).count();
        let l_given: Vec<f64> = cases.iter().map(|c| sec_loss(fam, &c.x, &c.y, &c.given)).collect();
        let l_init: Vec<f64> = cases.iter().map(|c| sec_loss(fam, &c.x, &c.y, &c.init)).collect();
        let e_given: Vec<f64> = cases.iter().map(|c| max_dtheta(&c.given, &c.tt)).collect();
        let e_init: Vec<f64> = cases.iter().map(|c| max_dtheta(&c.init, &c.tt)).collect();
        let ims = median(&cases.iter().map(|c| c.init_ms).collect::<Vec<_>>());
        println!(
            "{fam}: fallback {fb}/10 init_ms(med) {ims:.4} | init loss med given {:.3e} -> init {:.3e} | med max|dtheta| given {:.3} -> init {:.3}",
            median(&l_given), median(&l_init), median(&e_given), median(&e_init)
        );
        for &budget in &[5.0f64, 25.0] {
            for (label, use_init) in [("given", false), ("lininit", true)] {
                let mut cell = Cell { label: label.to_string(), recs: vec![] };
                for c in &cases {
                    let (start, im) = if use_init { (c.init.clone(), c.init_ms) } else { (c.given.clone(), 0.0) };
                    cell.recs.push(run_fit_med(&model, &c.x, &c.y, &start, &c.tt, budget, 15, im, 1e-5));
                }
                cell.print(budget);
            }
        }
        println!();
    }
}

fn main() {
    let reps: usize = std::env::var("TANHINIT_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(7);
    println!("tanhinit: linearisation-based starts. Reps/seed (coupled_tanh) = {reps} (env TANHINIT_REPS).\n");
    run_coupled_tanh(reps);
    run_secondary();
    println!("Done. Class for 2x criterion: coupled_tanh fits at p>=32 (see pooled summary above).");
}
