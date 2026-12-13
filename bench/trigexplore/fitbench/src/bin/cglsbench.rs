//! CGLS vs Gram+Cholesky for the lin-init candidate solve (`src/lininit.rs`).
//!
//! Sections:
//! 1. Crossover sweep: cos design `D[i,k] = cos(k*pi*x_i)/sqrt(p)` (the
//!    coupled_tanh design, hence exactly the `A` the in-driver probe builds
//!    for tanh models: `J(0) / tanh'(0) = D`), `m = 4p`, `p = 8..128`,
//!    noiseless `b = D*theta_true`. Times `solve_ls_chol` (Gram + Cholesky
//!    + SVD fallback, the pre-CGLS path) against `solve_ls_cgls` (matrix-free
//!    CG on the normal equations), both called directly — they are
//!    `#[doc(hidden)] pub` in `lininit.rs` for this bin.
//! 2. Solve times at the fit sizes `p = 32/64/99`, `m = 4p`, per seed
//!    `201..=210` with `b = atanh(clip(y, -0.999, 0.999))` (the actual
//!    tanh-link right-hand side): median ms for both helpers, CGLS
//!    iterations / relative normal residual, and agreement of the two
//!    solutions + error vs the known truth.
//! 3. End-to-end coupled_tanh fits (generator copied from `tanhinit.rs`:
//!    truth/far both `U[-1.5,1.5]^p` draws, seeds `201..=210`), far starts,
//!    `p = 8/16/32/64/99` (p=8 sanity: below the driver gate `LIN_INIT_MIN_P`
//!    =16, so `lin` must equal `default`; p=16 in-class at the CGLS dispatch
//!    threshold), budgets 25 ms (primary) and 5 ms, 7 reps/seed (env
//!    `CGLS_REPS` overrides; per-seed record = median-wall rep). Modes:
//!    `default` (linear_init off) and `lin` (on; CGLS dispatch for
//!    `p >= 16`, Cholesky below). Gate: loss <= 1e-16 AND
//!    status in {converged,stalled} AND ordered max|dtheta| <= 1e-4.
//!    Reports pooled (p>=32, 30 cases) paired speedups: geomean/median of
//!    per-case `wall_default/wall_lin` ratios, the both-gate subset, and
//!    the ratio of success-medians. Reference: the previous (all-Cholesky)
//!    lin-init pooled 1.905 geomean / 1.890 median, quoted by the parent
//!    session.
//!
//! Build with `--features lininit` (enables `symbfitrs/lin-init`).
#![allow(dead_code)]

#[cfg(not(feature = "lininit"))]
fn main() {
    println!("cglsbench needs --features lininit (symbfitrs/lin-init)");
}

#[cfg(feature = "lininit")]
fn main() {
    imp::run();
}

#[cfg(feature = "lininit")]
mod imp {
    use std::hint::black_box;
    use std::time::Instant;

    use nalgebra::{DMatrix, DVector};
    use symbfitrs::lininit::{solve_ls_cgls, solve_ls_chol};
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

    fn geomean(v: &[f64]) -> f64 {
        let v: Vec<f64> = v.iter().copied().filter(|x| x.is_finite() && *x > 0.0).collect();
        if v.is_empty() {
            return f64::NAN;
        }
        (v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp()
    }

    fn max_dtheta(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max)
    }

    /// Median over batches of the per-call mean time in ms.
    fn bench_ms<F: FnMut() -> Vec<f64>>(reps: usize, batches: usize, mut f: F) -> f64 {
        for _ in 0..3 {
            black_box(f());
        }
        let mut means = Vec::new();
        for _ in 0..batches {
            let t0 = Instant::now();
            for _ in 0..reps {
                black_box(f());
            }
            means.push(t0.elapsed().as_secs_f64() * 1e3 / reps as f64);
        }
        median(&means)
    }

    fn rel_normal_residual(a: &DMatrix<f64>, theta: &[f64], b: &[f64]) -> f64 {
        let th = DVector::from_row_slice(theta);
        let bv = DVector::from_row_slice(b);
        let r = a * th - &bv;
        let s = a.tr_mul(&r);
        let rhs = a.tr_mul(&bv);
        let sn: f64 = s.iter().map(|v| v * v).sum::<f64>().sqrt();
        let rn: f64 = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
        sn / rn
    }

    fn cos_design(m: usize, p: usize) -> DMatrix<f64> {
        let x = linspace(m, 0.0, 1.0);
        let sqrtp = (p as f64).sqrt();
        DMatrix::<f64>::from_fn(m, p, |i, k| {
            (std::f64::consts::PI * k as f64 * x[i]).cos() / sqrtp
        })
    }

    // ------------------------------------------------------- crossover sweep

    fn crossover_sweep() {
        println!("== crossover sweep: cos design, m=4p, b=A*theta_true (noiseless) ==");
        println!("  p    m  chol_ms  cgls_ms  chol/cgls  cgls_iter  cgls_relres  maxerr_chol  maxerr_cgls");
        for &p in &[8usize, 16, 24, 32, 40, 48, 64, 80, 99, 128] {
            let m = 4 * p;
            let a = cos_design(m, p);
            let mut rng = Rng(9000 + p as u64);
            let truth: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
            let b: Vec<f64> = (0..m).map(|i| (0..p).map(|k| a[(i, k)] * truth[k]).sum()).collect();
            let reps = if p <= 16 {
                300
            } else if p <= 32 {
                200
            } else if p <= 64 {
                100
            } else if p <= 99 {
                60
            } else {
                40
            };
            let chol_ms = bench_ms(reps, 5, || solve_ls_chol(&a, &b).unwrap_or_default());
            let cgls_ms = bench_ms(reps, 5, || {
                solve_ls_cgls(&a, &b).map(|o| o.theta).unwrap_or_default()
            });
            let chol_theta = solve_ls_chol(&a, &b).unwrap_or_default();
            let err_chol = max_dtheta(&chol_theta, &truth);
            match solve_ls_cgls(&a, &b) {
                Some(out) => println!(
                    "  {p:>3} {m:>4}  {chol_ms:8.4}  {cgls_ms:8.4}  {:9.2}  {:>9}  {:12.2e}  {:11.2e}  {:11.2e}",
                    chol_ms / cgls_ms,
                    out.iterations,
                    out.rel_normal_residual,
                    err_chol,
                    max_dtheta(&out.theta, &truth)
                ),
                None => println!(
                    "  {p:>3} {m:>4}  {chol_ms:8.4}  {cgls_ms:8.4}  {:9.2}  CGLS FAILED ({err_chol:.2e} chol err)",
                    chol_ms / cgls_ms
                ),
            }
        }
        println!();
    }

    // ------------------------------------------------------------ coupled_tanh

    struct Case {
        x: Vec<f64>,
        y: Vec<f64>,
        truth: Vec<f64>,
        far: Vec<f64>,
        design: DMatrix<f64>,
    }

    fn coupled_case(p: usize, seed: u64) -> Case {
        let m = 64usize.max(4 * p);
        let x = linspace(m, 0.0, 1.0);
        let design = cos_design(m, p);
        let mut rng = Rng(seed);
        let truth: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
        let far: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
        let y: Vec<f64> = (0..m)
            .map(|i| {
                let z: f64 = (0..p).map(|k| design[(i, k)] * truth[k]).sum();
                z.tanh()
            })
            .collect();
        Case { x, y, truth, far, design }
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

    fn solve_times() -> Vec<(usize, f64)> {
        let mut deltas: Vec<(usize, f64)> = Vec::new();
        println!("== solve times at fit sizes: p=32/64/99, m=4p, b=atanh(clip999 y), seeds 201..=210 ==");
        println!("  p    m  chol_ms  cgls_ms  chol/cgls  cgls_iter(med)  cgls_relres(max)  relres_chol(med)  agree_max  err_cgls_med  err_chol_med");
        for &p in &[32usize, 64, 99] {
            let m = 4 * p;
            let cases: Vec<Case> = (201..=210u64).map(|s| coupled_case(p, s)).collect();
            let reps = if p <= 32 { 100 } else if p <= 64 { 50 } else { 30 };
            let (mut chols, mut cglss, mut iters, mut rels_c, mut rels_h, mut agrees, mut errs_c, mut errs_h) =
                (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            for c in &cases {
                let b: Vec<f64> = c.y.iter().map(|&v| v.clamp(-0.999, 0.999).atanh()).collect();
                let a = &c.design;
                chols.push(bench_ms(reps, 3, || solve_ls_chol(a, &b).unwrap_or_default()));
                cglss.push(bench_ms(reps, 3, || {
                    solve_ls_cgls(a, &b).map(|o| o.theta).unwrap_or_default()
                }));
                let chol_theta = solve_ls_chol(a, &b).unwrap_or_default();
                match solve_ls_cgls(a, &b) {
                    Some(out) => {
                        iters.push(out.iterations as f64);
                        rels_c.push(out.rel_normal_residual);
                        agrees.push(max_dtheta(&out.theta, &chol_theta));
                        errs_c.push(max_dtheta(&out.theta, &c.truth));
                    }
                    None => {
                        iters.push(f64::NAN);
                        rels_c.push(f64::NAN);
                    }
                }
                rels_h.push(rel_normal_residual(a, &chol_theta, &b));
                errs_h.push(max_dtheta(&chol_theta, &c.truth));
            }
            println!(
                "  {p:>3} {m:>4}  {:8.4}  {:8.4}  {:9.2}  {:>14.0}  {:15.2e}  {:15.2e}  {:9.2e}  {:12.2e}  {:12.2e}",
                median(&chols),
                median(&cglss),
                median(&chols) / median(&cglss),
                median(&iters),
                rels_c.iter().cloned().fold(0.0f64, f64::max),
                median(&rels_h),
                agrees.iter().cloned().fold(0.0f64, f64::max),
                median(&errs_c),
                median(&errs_h)
            );
            deltas.push((p, median(&chols) - median(&cglss)));
        }
        println!();
        deltas
    }

    // ------------------------------------------------------------------ fits

    #[derive(Clone)]
    struct Rec {
        wall_ms: f64,
        steps: usize,
        nfev: usize,
        loss: f64,
        maxd: f64,
        gate: bool,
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
    ) -> Rec {
        let opts = FitOptions { budget_ms, linear_init, ..Default::default() };
        let mut timed: Vec<(f64, symbfitrs::FitResult)> = Vec::new();
        for _ in 0..reps {
            let data = Data { x: vec![x.to_vec()], y: y.to_vec(), w: None, p0: Some(start.to_vec()) };
            let t0 = Instant::now();
            let r = model.fit(data, &opts).unwrap();
            timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
        }
        let walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
        let med_wall = median(&walls);
        let idx = timed.iter().position(|t| t.0 == med_wall).unwrap_or(timed.len() / 2);
        let (fw, r) = timed[idx].clone();
        let maxd = max_dtheta(&r.params, truth);
        let gate = r.loss <= 1e-16 && (r.status == "converged" || r.status == "stalled") && maxd <= 1e-4;
        Rec { wall_ms: fw, steps: r.steps, nfev: r.nfev, loss: r.loss, maxd, gate }
    }

    fn med_wall(recs: &[Rec]) -> f64 {
        median(&recs.iter().map(|r| r.wall_ms).collect::<Vec<_>>())
    }
    fn med_steps(recs: &[Rec]) -> f64 {
        median(&recs.iter().map(|r| r.steps as f64).collect::<Vec<_>>())
    }
    fn n_gate(recs: &[Rec]) -> usize {
        recs.iter().filter(|r| r.gate).count()
    }

    fn fit_ab(deltas: &[(usize, f64)]) {
        let reps: usize = std::env::var("CGLS_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(7);
        println!("== coupled_tanh fit A/B: far starts, seeds 201..=210, {reps} reps/seed (median-wall rep) ==");
        println!("modes: default (linear_init off) vs lin (on; CGLS dispatch p>=16; p=8 below driver gate, sanity row)");
        println!("gate: loss<=1e-16 & status in {{converged,stalled}} & ordered max|dtheta|<=1e-4");
        println!("reference (previous all-Cholesky lin-init, parent-quoted): pooled 1.905 geomean / 1.890 median\n");

        for &budget in &[25.0f64, 5.0] {
            let mut pairs: Vec<(usize, Rec, Rec)> = Vec::new();
            for &p in &[8usize, 16, 32, 64, 99] {
                let (expr, names) = coupled_expr(p);
                let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
                let cases: Vec<Case> = (201..=210u64).map(|s| coupled_case(p, s)).collect();
                let (mut defs, mut lins) = (vec![], vec![]);
                for c in &cases {
                    let d = run_med(&model, &c.x, &c.y, &c.truth, &c.far, budget, reps, false);
                    let l = run_med(&model, &c.x, &c.y, &c.truth, &c.far, budget, reps, true);
                    pairs.push((p, d.clone(), l.clone()));
                    defs.push(d);
                    lins.push(l);
                }
                println!(
                    "B={budget:>4.0}ms p={p:<3} default medwall {:8.3} medsteps {:>6.0} gate {}/10 | lin medwall {:8.3} medsteps {:>6.0} gate {}/10 | medwall ratio {:.2}",
                    med_wall(&defs),
                    med_steps(&defs),
                    n_gate(&defs),
                    med_wall(&lins),
                    med_steps(&lins),
                    n_gate(&lins),
                    med_wall(&defs) / med_wall(&lins)
                );
            }
            // Pooled paired stats over p>=32 only (30 cases; the p=8/16
            // sanity rows above are reported per-p but excluded here).
            let pooled: Vec<&(usize, Rec, Rec)> = pairs.iter().filter(|(p, _, _)| *p >= 32).collect();
            let ratios: Vec<f64> = pooled.iter().map(|(_, d, l)| d.wall_ms / l.wall_ms).collect();
            let both: Vec<f64> = pooled
                .iter()
                .filter(|(_, d, l)| d.gate && l.gate)
                .map(|(_, d, l)| d.wall_ms / l.wall_ms)
                .collect();
            let p32_ratios: Vec<f64> = pooled
                .iter()
                .filter(|(p, _, _)| *p == 32)
                .map(|(_, d, l)| d.wall_ms / l.wall_ms)
                .collect();
            let def_succ: Vec<f64> = pooled.iter().filter(|(_, d, _)| d.gate).map(|(_, d, _)| d.wall_ms).collect();
            let lin_succ: Vec<f64> = pooled.iter().filter(|(_, _, l)| l.gate).map(|(_, _, l)| l.wall_ms).collect();
            let succ_ratio = if def_succ.len() >= 3 && lin_succ.len() >= 3 {
                median(&def_succ) / median(&lin_succ)
            } else {
                f64::NAN
            };
            println!(
                "B={budget:>4.0}ms POOLED p=32 only (10 cases): paired geomean {:.3} median {:.3}",
                geomean(&p32_ratios),
                median(&p32_ratios)
            );
            // Same-protocol old-lin estimate: old wall = new wall + the
            // measured (Chol - CGLS) solve-time delta for that p. This is
            // an arithmetic reconstruction, labelled as such.
            let old_ratios: Vec<f64> = pooled
                .iter()
                .map(|(p, d, l)| {
                    let delta = deltas.iter().find(|(dp, _)| dp == p).map(|(_, d)| *d).unwrap_or(0.0);
                    d.wall_ms / (l.wall_ms + delta)
                })
                .collect();
            println!(
                "B={budget:>4.0}ms POOLED p>=32 (30 cases): paired geomean {:.3} median {:.3} | both-gate (n={}) geomean {:.3} median {:.3} | success-median ratio {:.3} | gate default {}/30 lin {}/30",
                geomean(&ratios),
                median(&ratios),
                both.len(),
                geomean(&both),
                median(&both),
                succ_ratio,
                def_succ.len(),
                lin_succ.len()
            );
            println!(
                "B={budget:>4.0}ms POOLED old-lin estimate (new wall + measured solve delta): paired geomean {:.3} median {:.3}",
                geomean(&old_ratios),
                median(&old_ratios)
            );
            println!();
        }
    }

    pub fn run() {
        println!("cglsbench: CGLS vs Gram+Cholesky for the lin-init candidate solve.\n");
        crossover_sweep();
        let deltas = solve_times();
        fit_ab(&deltas);
        println!("Done.");
    }
}
