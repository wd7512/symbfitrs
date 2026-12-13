//! Exact-Hessian (Newton / trust-region) prototype vs crate LM, on hard cases.
//!
//! The Newton solver here is external (public APIs only): `Bound` tapes supply
//! f / grad / Hessian of the model, `nalgebra` does the dense linear algebra.
//! Step rule: exact trust-region subproblem in a diagonally scaled space,
//! solved via the eigendecomposition of the scaled full Hessian
//! `H = JᵀJ + Σ rᵢ·Hessᵢ` — shift μ > −λmin by bisection, hard case handled by
//! appending the negative-curvature eigenvector. Radius adapted by ρ
//! (actual/predicted reduction); acceptance on true loss decrease.
//!
//! Build/run: cargo run --release --offline --features hess --bin hessbench
//! Env: HESSBENCH_ONLY=<substring> runs only matching cases.
#![allow(clippy::too_many_lines)]

#[cfg(not(feature = "hess"))]
fn main() {
    eprintln!("hessbench needs the hessian tape: build with --features hess");
}

#[cfg(feature = "hess")]
mod imp {
    use std::sync::Arc;
    use std::time::Instant;

    use nalgebra::{DMatrix, DVector, SymmetricEigen};
    use symbfitrs::expr::HESSIAN_MAX_PARAMS;
    use symbfitrs::tape::{Bound, Program};
    use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

    const TARGET: f64 = 1e-16;
    const MAX_ACCEPTED: usize = 20_000;
    const WALL_CAP_MS: f64 = 120_000.0;

    // ---- cases (mirroring fitbench/src/main.rs) ------------------------------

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

    /// Verbatim copy of fit-bench's sin_mixture (near start), so p=10 seed 11 is
    /// the same problem as the published 5,361-step crawl.
    fn sin_mixture_near(p: usize, seed: u64) -> (String, Vec<f64>, Vec<f64>, Vec<f64>) {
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
        let p0: Vec<f64> = theta_true
            .iter()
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
            .collect();
        (expr, x, y, p0)
    }

    struct Case {
        name: String,
        expr: String,
        x: Vec<f64>,
        y: Vec<f64>,
        p0: Vec<f64>,
    }

    fn cases() -> Vec<Case> {
        let mut v = Vec::new();
        {
            let (expr, x, y, p0) = sin_mixture_near(10, 11);
            v.push(Case { name: "sinmix p=10 near".into(), expr, x, y, p0 });
        }
        {
            // Far start (fit-bench's near start is [0.5, 1.5, 0]; this one is
            // deliberately well away in frequency, amplitude and offset).
            let x = linspace(5000, 0.0, 10.0);
            let tt = [0.8, 2.3, 0.4];
            let y: Vec<f64> = x.iter().map(|&t| (-tt[0] * t).exp() * (tt[1] * t).sin() + tt[2]).collect();
            let p0: Vec<f64> = std::env::var("HESSBENCH_DAMPED_P0")
                .ok()
                .and_then(|s| s.split(',').map(|v| v.trim().parse().ok()).collect())
                .filter(|v: &Vec<f64>| v.len() == 3)
                .unwrap_or_else(|| vec![1.4, 3.6, -0.8]);
            v.push(Case {
                name: "damped osc far".into(),
                expr: "exp(-a*x)*sin(b*x)+c".into(),
                x, y,
                p0,
            });
        }
        {
            let x = linspace(5000, 0.0, 3.0);
            let tt = [1.0, 8.0, 19.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| (tt[1] * t + tt[2] * t * t + tt[3]).sin()).collect();
            v.push(Case {
                name: "chirp (local min)".into(),
                expr: "a*sin(b*x+c*x^2+d)".into(),
                x, y,
                p0: vec![1.05, 8.3, 19.5, 0.35],
            });
        }
        {
            let x = linspace(2000, 0.05, 3.0);
            let tt = [1.3, 0.7, 0.4, 0.2];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * t.powf(tt[1]) + tt[2] * t + tt[3]).collect();
            v.push(Case {
                name: "pow a*x^b+c*x+d".into(),
                expr: "a*x^b+c*x+d".into(),
                x, y,
                p0: vec![1.0, 1.2, 0.0, 0.0],
            });
        }
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = [1.5, 1.2, 1.0, 0.3, 0.1];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * libm::erf(tt[1] * t - tt[2]) + tt[3] * t + tt[4]).collect();
            v.push(Case {
                name: "erf a*erf(bx-c)+dx+e".into(),
                expr: "a*erf(b*x-c)+d*x+e".into(),
                x, y,
                p0: vec![1.0, 1.0, 0.5, 0.0, 0.0],
            });
        }
        {
            let x = linspace(2000, 0.0, 3.0);
            let tt = [1.2, 0.8, 0.7, 2.0, 0.3];
            let y: Vec<f64> = x.iter().map(|&t| tt[0] * (tt[1] * t).tanh() + tt[2] * (tt[3] * t).tanh() + tt[4]).collect();
            v.push(Case {
                name: "tanh a*tanh(bx)+c*tanh(dx)+e".into(),
                expr: "a*tanh(b*x)+c*tanh(d*x)+e".into(),
                x, y,
                p0: vec![1.0, 0.6, 0.5, 1.5, 0.0],
            });
        }
        v
    }

    // ---- tape helpers ---------------------------------------------------------

    /// Eval + copy every output into flat row-major [output][i] layout.
    fn pull(b: &mut Bound, theta: &[f64], flat: &mut [f64], m: usize) {
        b.eval(theta);
        for k in 0..b.n_outputs() {
            b.output_into(k, &mut flat[k * m..(k + 1) * m]);
        }
    }

    fn loss_of(f: &[f64], y: &[f64]) -> f64 {
        let m = y.len() as f64;
        f.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / m
    }

    fn tape_timing(prog: Arc<Program>, x: &[f64], theta: &[f64], p: usize) -> (f64, usize, usize) {
        let m = x.len();
        let mut b = Bound::new(prog.clone(), &[x.to_vec()], m, p).unwrap();
        let n_out = b.n_outputs();
        let dyn_ops = b.n_dynamic_ops();
        let mut flat = vec![0.0; n_out * m];
        for _ in 0..3 {
            pull(&mut b, theta, &mut flat, m);
        }
        let mut reps: usize = 1;
        let ms_per = loop {
            let t0 = Instant::now();
            for _ in 0..reps {
                pull(&mut b, theta, &mut flat, m);
            }
            let el = t0.elapsed().as_secs_f64() * 1e3;
            if el >= 50.0 || reps > 2_000_000 {
                break el / reps as f64;
            }
            reps *= 4;
        };
        (ms_per, dyn_ops, prog.ops.len())
    }

    // ---- finite-difference self-check -----------------------------------------

    fn fd_check() {
        let model = compile("a*sin(b*x)", &["x".to_string()], None).unwrap();
        let prog = model.hessian_program().expect("p=2 within gate");
        let x = vec![0.3, 0.7, 1.9];
        let th = [1.3, 0.7];
        let m = x.len();
        let mut fhj_b = Bound::new(prog, &[x.clone()], m, 2).unwrap();
        let mut flat = vec![0.0; 6 * m];
        pull(&mut fhj_b, &th, &mut flat, m);
        let mut fj_b = Bound::new(model.fj.clone(), &[x.clone()], m, 2).unwrap();
        let mut worst = 0.0f64;
        let mut idx = 3; // first Hessian output: [f, ga, gb, haa, hab, hbb]
        for j in 0..2 {
            for k in j..2 {
                let h = 1e-6;
                let (mut tp, mut tm) = (th, th);
                tp[k] += h;
                tm[k] -= h;
                let mut gp = vec![0.0; 3 * m];
                let mut gm = vec![0.0; 3 * m];
                pull(&mut fj_b, &tp, &mut gp, m);
                pull(&mut fj_b, &tm, &mut gm, m);
                for i in 0..m {
                    let fd = (gp[(1 + j) * m + i] - gm[(1 + j) * m + i]) / (2.0 * h);
                    let got = flat[idx * m + i];
                    worst = worst.max((got - fd).abs() / (1.0 + fd.abs()));
                }
                idx += 1;
            }
        }
        println!("fd-check a*sin(b*x): max |hess - central FD of grad| / (1+|fd|) = {worst:.3e}");
        assert!(worst < 1e-6, "hessian tape disagrees with finite differences: {worst}");
    }

    // ---- trust-region Newton ---------------------------------------------------

    struct NewtonOut {
        theta: Vec<f64>,
        loss: f64,
        accepted: usize,
        rejected: usize,
        trials: usize,
        fhj_evals: usize,
        time_ms: f64,
        t_target_ms: Option<f64>,
        status: String,
    }

    /// Solve min g'ᵀd + ½dᵀΛd s.t. ‖d‖ ≤ radius in eigencoordinates (Λ diagonal,
    /// g' already rotated). Exact piecewise logarithmic-quadratic root by
    /// bisection on the shift μ; hard case appends the λmin eigenvector.
    fn tr_solve(evals: &DVector<f64>, evecs: &DMatrix<f64>, g_scaled: &DVector<f64>, radius: f64) -> DVector<f64> {
        let p = g_scaled.len();
        let ghat = evecs.tr_mul(g_scaled);
        let coeff = |mu: f64| -> DVector<f64> {
            DVector::from_fn(p, |i, _| -ghat[i] / (evals[i] + mu))
        };
        let lam_min = evals.iter().cloned().fold(f64::INFINITY, f64::min);
        let min_idx = evals.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        if lam_min > 0.0 {
            let c = coeff(0.0);
            if c.norm() <= radius {
                return evecs * &c;
            }
        }
        let eps = 1e-12 * (1.0 + lam_min.abs());
        let mut mu_lo = if lam_min < 0.0 { -lam_min + eps } else { eps };
        let c_lo = coeff(mu_lo);
        if c_lo.norm() <= radius {
            if lam_min < 0.0 {
                // Hard case: the unconstrained shift limit does not reach the
                // boundary; add the negative-curvature direction.
                let mut c = c_lo;
                let add = (radius * radius - c.norm_squared()).max(0.0).sqrt();
                c[min_idx] += if ghat[min_idx] >= 0.0 { -add } else { add };
                return evecs * &c;
            }
            return evecs * &c_lo;
        }
        // invariant: norm(mu_lo) > radius >= norm(mu_hi); grow mu_hi, then bisect.
        let mut mu_hi = mu_lo + (1.0 + lam_min.abs());
        for _ in 0..200 {
            if coeff(mu_hi).norm() <= radius {
                break;
            }
            mu_hi = mu_lo + 2.0 * (mu_hi - mu_lo);
        }
        for _ in 0..100 {
            let mu_mid = 0.5 * (mu_lo + mu_hi);
            if coeff(mu_mid).norm() > radius {
                mu_lo = mu_mid;
            } else {
                mu_hi = mu_mid;
            }
        }
        evecs * &coeff(0.5 * (mu_lo + mu_hi))
    }

    fn newton_fit(model: &Model, x: &[f64], y: &[f64], p0: &[f64]) -> NewtonOut {
        let t0 = Instant::now();
        let m = x.len();
        let p = p0.len();
        let n_hess = p * (p + 1) / 2;
        let n_out = 1 + p + n_hess;
        let mut fhj_b = Bound::new(model.hessian_program().unwrap(), &[x.to_vec()], m, p).unwrap();
        let mut f_b = Bound::new(model.f.clone(), &[x.to_vec()], m, p).unwrap();
        let mut flat = vec![0.0; n_out * m];
        let mut fout = vec![0.0; m];
        let mut theta = p0.to_vec();
        let mut fhj_evals = 0usize;
        let mut trials = 0usize;
        let mut accepted = 0usize;
        let mut rejected = 0usize;

        pull(&mut fhj_b, &theta, &mut flat, m);
        fhj_evals += 1;
        let mut loss = loss_of(&flat[..m], y);
        let mut t_target = if loss <= TARGET { Some(0.0) } else { None };
        let mut radius = 1.0f64;
        let trace = std::env::var("HESSBENCH_TRACE").is_ok();
        let mut status = "max-iter".to_string();
        let mut small = 0usize;

        'outer: for _ in 0..MAX_ACCEPTED {
            if t0.elapsed().as_secs_f64() * 1e3 > WALL_CAP_MS {
                status = "deadline".into();
                break;
            }
            if loss <= 1e-28 {
                status = "converged".into();
                break;
            }
            // Assemble g, H of mean-loss Φ = (1/m)Σr²: g = (2/m)Jᵀr,
            // H = (2/m)(JᵀJ + Σᵢ rᵢ Hessᵢ). Indices: flat[0]=f, flat[1+j]=∂ⱼf,
            // flat[1+p+t]=Hess over upper-triangle (j,k), j≤k row-major.
            let r: Vec<f64> = (0..m).map(|i| flat[i] - y[i]).collect();
            let mut jmat = DMatrix::zeros(m, p);
            for j in 0..p {
                for i in 0..m {
                    jmat[(i, j)] = flat[(1 + j) * m + i];
                }
            }
            let rvec = DVector::from_row_slice(&r);
            let scale2 = 2.0 / m as f64;
            let g = jmat.tr_mul(&rvec) * scale2;
            let mut hmat = jmat.tr_mul(&jmat);
            {
                let mut t = 0;
                for j in 0..p {
                    for k in j..p {
                        let base = (1 + p + t) * m;
                        let mut s = 0.0;
                        for i in 0..m {
                            s += r[i] * flat[base + i];
                        }
                        hmat[(j, k)] += s;
                        hmat[(k, j)] += s;
                        if j == k {
                            hmat[(j, k)] -= s; // added twice above on the diagonal
                        }
                        t += 1;
                    }
                }
            }
            hmat *= scale2;

            // Diagonal scaling S: sᵢ = √max(|Hᵢᵢ|, floor). TR in scaled space.
            let dmax = (0..p).map(|i| hmat[(i, i)].abs()).fold(0.0f64, f64::max).max(1e-300);
            let svec: Vec<f64> = (0..p).map(|i| hmat[(i, i)].abs().max(1e-12 * dmax).sqrt()).collect();
            let mut hs = DMatrix::zeros(p, p);
            for i in 0..p {
                for j in 0..p {
                    hs[(i, j)] = hmat[(i, j)] / (svec[i] * svec[j]);
                }
            }
            let gs = DVector::from_fn(p, |i, _| g[i] / svec[i]);
            let eig = SymmetricEigen::new(hs);
            if gs.iter().map(|v| v.abs()).fold(0.0f64, f64::max) < 1e-15 {
                status = "converged (gradient)".into();
                break;
            }

            let mut stepped = false;
            for _inner in 0..80 {
                let d_scaled = tr_solve(&eig.eigenvalues, &eig.eigenvectors, &gs, radius);
                let d: Vec<f64> = (0..p).map(|i| d_scaled[i] / svec[i]).collect();
                let theta_trial: Vec<f64> = theta.iter().zip(&d).map(|(a, b)| a + b).collect();
                f_b.eval(&theta_trial);
                trials += 1;
                f_b.output_into(0, &mut fout);
                let loss_trial = loss_of(&fout, y);
                let dvec = DVector::from_row_slice(&d);
                let pred = -(g.dot(&dvec) + 0.5 * dvec.dot(&(&hmat * &dvec)));
                if !loss_trial.is_finite() || !(pred > 0.0) {
                    rejected += 1;
                    radius *= 0.25;
                    if radius < 1e-14 {
                        status = "stalled (radius collapse)".into();
                        break 'outer;
                    }
                    continue;
                }
                let ared = loss - loss_trial;
                let rho = ared / pred;
                if rho > 0.1 && loss_trial < loss {
                    theta = theta_trial;
                    accepted += 1;
                    let rel = if loss > 0.0 { ared / loss } else { 0.0 };
                    if t_target.is_none() && loss_trial <= TARGET {
                        t_target = Some(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    if rho > 0.75 && d_scaled.norm() >= 0.9 * radius {
                        radius = (2.0 * radius).min(1e6);
                    } else if rho < 0.25 {
                        radius *= 0.5;
                    }
                    loss = loss_trial;
                    stepped = true;
                    let step_inf = d_scaled.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                    if rel < 1e-14 && step_inf < 1e-10 {
                        small += 1;
                    } else {
                        small = 0;
                    }
                    if trace && (accepted < 5 || accepted % 500 == 0) {
                        eprintln!(
                            "  step {accepted} loss {loss:.3e} rho {rho:.3} radius {radius:.3e} step_inf {step_inf:.3e} trials {trials}"
                        );
                    }
                    if small >= 2 {
                        status = "converged".into();
                        break 'outer;
                    }
                    pull(&mut fhj_b, &theta, &mut flat, m);
                    fhj_evals += 1;
                    loss = loss_of(&flat[..m], y);
                    break;
                }
                rejected += 1;
                radius *= 0.25;
                if radius < 1e-14 {
                    status = "stalled (radius collapse)".into();
                    break 'outer;
                }
            }
            if !stepped {
                status = "stalled (no acceptable step)".into();
                break;
            }
        }

        NewtonOut {
            theta,
            loss,
            accepted,
            rejected,
            trials,
            fhj_evals,
            time_ms: t0.elapsed().as_secs_f64() * 1e3,
            t_target_ms: t_target,
            status,
        }
    }

    // ---- LM baseline -------------------------------------------------------------

    fn lm_run(model: &Model, c: &Case) -> FitResult {
        let opts = FitOptions { budget_ms: 120_000.0, record_history: true, ..Default::default() };
        model
            .fit(
                Data { x: vec![c.x.clone()], y: c.y.clone(), w: None, p0: Some(c.p0.clone()) },
                &opts,
            )
            .unwrap()
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    fn fmt_t(t: Option<f64>) -> String {
        t.map_or_else(|| "—".to_string(), |v| format!("{v:.3}"))
    }

    // ---- main ---------------------------------------------------------------------

    pub fn main() {
        println!("== hessbench: exact-Hessian trust-region Newton vs crate LM ==");
        println!("gate: HESSIAN_MAX_PARAMS = {HESSIAN_MAX_PARAMS}; target loss = {TARGET:e}");
        fd_check();
        let only = std::env::var("HESSBENCH_ONLY").unwrap_or_default();
        let mut rows: Vec<String> = Vec::new();
        for c in cases() {
            if !only.is_empty() && !c.name.contains(&only) {
                continue;
            }
            let model = compile(&c.expr, &["x".to_string()], None).unwrap();
            let p = model.params.len();
            let m = c.x.len();
            assert!(p <= HESSIAN_MAX_PARAMS, "case {} exceeds hessian gate", c.name);

            // LM baseline: median wall over reps (deterministic steps from run 1).
            let first = lm_run(&model, &c);
            let mut lm_times = vec![first.time_ms];
            while lm_times.len() < 5 && lm_times.iter().sum::<f64>() < 20_000.0 {
                lm_times.push(lm_run(&model, &c).time_ms);
            }
            let lm_med = median(lm_times);
            let lm_t_target = first
                .history_loss
                .iter()
                .zip(&first.history_ms)
                .find(|(&l, _)| l <= TARGET)
                .map(|(_, t)| *t);

            // Newton: 1 run for steps, median wall if cheap.
            let n1 = newton_fit(&model, &c.x, &c.y, &c.p0);
            let mut n_times = vec![n1.time_ms];
            while n_times.len() < 3 && n_times.iter().sum::<f64>() < 10_000.0 {
                n_times.push(newton_fit(&model, &c.x, &c.y, &c.p0).time_ms);
            }
            let n_med = median(n_times);

            // Tape costs at p0 (eval + copy-out of every output).
            let (fj_ms, fj_dyn, fj_ops) = tape_timing(model.fj.clone(), &c.x, &c.p0, p);
            let (fhj_ms, fhj_dyn, fhj_ops) =
                tape_timing(model.hessian_program().unwrap(), &c.x, &c.p0, p);
            let hess_bytes = m * (p * (p + 1) / 2) * 8;

            println!("\n--- {} (m={m}, p={p}) ---", c.name);
            println!(
                " LM : steps {:>5} nfev {:>5} loss {:12.5e} status {:<10} med {:9.3} ms  t@1e-16 {} ms",
                first.steps, first.nfev, first.loss, first.status, lm_med, fmt_t(lm_t_target)
            );
            println!(
                " NTN: steps {:>5} trials {:>5} (rej {}) fhj {:>5} loss {:12.5e} status {:<10} med {:9.3} ms  t@1e-16 {} ms",
                n1.accepted, n1.trials, n1.rejected, n1.fhj_evals, n1.loss, n1.status, n_med,
                fmt_t(n1.t_target_ms)
            );
            let theta_str: Vec<String> = n1.theta.iter().map(|v| format!("{v:.6}")).collect();
            println!(" NTN theta: [{}]", theta_str.join(", "));
            println!(
                " tape eval+copy: fj {:.4} ms (dyn ops {}, ops {}) | fhj {:.4} ms (dyn ops {}, ops {}) | ratio {:.2}x | Hess tensor {} B (m*p(p+1)/2 f64)",
                fj_ms, fj_dyn, fj_ops, fhj_ms, fhj_dyn, fhj_ops, fhj_ms / fj_ms, hess_bytes
            );
            rows.push(format!(
                "{:<26} LM {:>5}st {:8.3}ms {:9.2e} | NTN {:>5}st {:8.3}ms {:9.2e} | tape x{:.2}",
                c.name,
                first.steps,
                lm_med,
                first.loss,
                n1.accepted,
                n_med,
                n1.loss,
                fhj_ms / fj_ms
            ));
        }
        println!("\n== summary ==");
        for r in &rows {
            println!("{r}");
        }
    }
}

#[cfg(feature = "hess")]
fn main() {
    imp::main();
}
