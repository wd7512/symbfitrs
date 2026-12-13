//! Gram-share measurement + closed-form Gram prototype (Round 3 probe).
//!
//! Question: in VarPro fits each residual runs `projected_fit(phi, r)`
//! (src/linalg.rs) = gram(Phi) O(m k^2) + Cholesky + Phi^T r + solve (+refine).
//! For mixture models Phi's columns are exp(-b_i x) / sin(b_i x) on a uniform
//! grid, and Phi^T Phi has closed forms (geometric / trig series). Would a
//! closed-form Gram cut O(m k^2) to O(k^2)?
//!
//! PART 1 (decisive): for sinmix p=50 m=200, sinmix p=8 m=64 (VarPro) and
//! coupled_tanh p=99 m=396 (NOT separable -- Full route, no Phi; timed as the
//! LmFactor gram(J) analog), build Phi/J at a typical (near) theta via
//! `Problem::separable` / `Problem::jacobian*` (public API) and time,
//! separately: sep tape (Bound eval + copy-out), gram(Phi) replicating the
//! src/linalg.rs loop verbatim, Cholesky factor+solve (or, when the
//! production pivot gate rejects the Normal path, the discarded attempt +
//! the SVD fallback factorisation actually used), Phi^T r, refinement,
//! fj_nonlin tape (Problem::jacobian_nonlinear), and the other VarPro
//! Jacobian projection algebra (Phi^T D, solve, Phi*X), plus a replicated
//! composite "one residual + one Jacobian iteration" on whichever path
//! production takes at that theta. Shares are vs the composite. Gate: if
//! gram < 20% of the iteration, the idea is dead.
//!
//! PART 2 (only if gram share >= 20%, or GRAMSHARE_FORCE_PROTO=1 for a
//! micro-ceiling): closed-form Gram for exp/sin mixtures. The real code
//! receives only Phi, so b_i must be ESTIMATED from each column (exp: ratio
//! Phi[n+1]/Phi[n] = q_i exactly on noise-free grids; sin: 3-term recurrence
//! s_{n+1} = 2 cos(theta) s_n - s_{n-1}, theta = b_i h, signed via atan2 with
//! s_1 = sin(theta) since x_0 = 0), the closed form verified against the
//! direct Gram, and detection + verification overhead timed honestly
//! (full verification costs a direct Gram -- the thing being avoided).
//!
//! 2x criterion: class = VarPro separable mixture fits on uniform grids
//! (sinmix p=50 m=200 primary, p=8 m=64 secondary). Pass = >=2x on the
//! composite residual+Jacobian iteration with detection+required
//! verification included. Ceiling if gram were free = 1/(1-share).
//!
//! Generators copied from fitbench main.rs (sin/exp mixtures) and
//! tanhinit.rs (coupled_tanh). No src/ edits; public API + nalgebra only.
//! Run: cargo run --release --offline --manifest-path \
//!   bench/trigexplore/fitbench/Cargo.toml --bin gramshare

use std::hint::black_box;
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::problem::Problem;
use symbfitrs::tape::Bound;
use symbfitrs::compile;

// ---------------------------------------------------------------- generators
// (copied from fitbench/src/main.rs and fitbench/src/bin/tanhinit.rs)

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next() as f64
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

struct Case {
    expr: String,
    names: Option<Vec<String>>,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    theta_true: Vec<f64>,
}

/// sin mixture like fitbench main.rs: x in [0,1], m = max(64, 4p),
/// order a0,b0,a1,b1,... (+c if odd). Returns near-start p0 as "typical theta".
fn sin_mixture(p: usize, seed: u64) -> Case {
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
    Case { expr, names: None, x, y, p0, theta_true }
}

/// exp mixture like fitbench main.rs: order a0,b0,a1,b1,... (even p used here).
fn exp_mixture(p: usize, seed: u64) -> Case {
    let k = p / 2;
    let m = 64.max(4 * p);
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
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| (0..k).map(|i| theta_true[2 * i] * (-theta_true[2 * i + 1] * xi).exp()).sum())
        .collect();
    let p0: Vec<f64> = theta_true
        .iter()
        .enumerate()
        .map(|(j, &t)| t + 0.05 * (if j % 2 == 0 { 1.0 } else { 5.7 }) * rng.normal())
        .collect();
    Case { expr, names: None, x, y, p0, theta_true }
}

/// coupled_tanh like tanhinit.rs: tanh((sum_k t_k cos(k pi x))/sqrt(p)),
/// m = 64.max(4p), tt ~ U(-1.5,1.5), near = tt + 0.05*3*N(0,1). Non-separable.
fn coupled_tanh(p: usize, seed: u64) -> Case {
    let m = 64.max(4 * p);
    let x = linspace(m, 0.0, 1.0);
    let pi = std::f64::consts::PI;
    let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
    let terms: Vec<String> = (0..p)
        .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
        .collect();
    let expr = format!("tanh(({terms})/{:.17e})", (p as f64).sqrt(), terms = terms.join("+"));
    let mut rng = Rng(seed);
    let theta_true: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
    let p0: Vec<f64> = theta_true.iter().map(|&t| t + 0.05 * 3.0 * rng.normal()).collect();
    let inv = 1.0 / (p as f64).sqrt();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let z: f64 = (0..p).map(|k| theta_true[k] * (pi * k as f64 * xi).cos()).sum::<f64>() * inv;
            z.tanh()
        })
        .collect();
    Case { expr, names: Some(names), x, y, p0, theta_true }
}

// ------------------------------------------------------------------- harness

/// Verbatim replica of `gram` in src/linalg.rs (lines 714-725 at time of use).
fn gram(a: &DMatrix<f64>) -> DMatrix<f64> {
    let mut g = DMatrix::zeros(a.ncols(), a.ncols());
    for i in 0..a.ncols() {
        for j in i..a.ncols() {
            g[(i, j)] = a.column(i).dot(&a.column(j));
            g[(j, i)] = g[(i, j)];
        }
    }
    g
}

/// Replica of Factor::solve_with_g (src/linalg.rs).
fn solve_with_g(s: &DVector<f64>, v: &DMatrix<f64>, g: &DVector<f64>, tol: f64) -> DVector<f64> {
    let mut out = DVector::zeros(s.len());
    for i in 0..s.len() {
        if s[i] > tol {
            out.axpy(g[i] / s[i], &v.column(i), 1.0);
        }
    }
    out
}

/// Best-of-9 batch timing, calibrated so each batch runs >20 ms. Closure
/// returns a checksum f64 (black-boxed by the harness).
fn bench_best<F: FnMut() -> f64>(mut f: F) -> f64 {
    black_box(f());
    let mut reps = 100usize;
    loop {
        let t0 = Instant::now();
        let mut s = 0.0f64;
        for _ in 0..reps {
            s += f();
        }
        black_box(s);
        let el = t0.elapsed().as_secs_f64() * 1e9;
        if el > 20e6 || reps >= 4_000_000 {
            break;
        }
        reps *= 4;
    }
    let mut best = f64::INFINITY;
    for _ in 0..9 {
        let t0 = Instant::now();
        let mut s = 0.0f64;
        for _ in 0..reps {
            s += f();
        }
        black_box(s);
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / reps as f64);
    }
    best
}

fn row(name: &str, ns: f64, total: f64) {
    println!(
        "  {:<38} {:>12.0} ns {:>6.1}%",
        name,
        ns,
        100.0 * ns / total.max(1e-9)
    );
}

// ------------------------------------------------------------------ PART 1

/// One VarPro residual+Jacobian iteration, replicated with public API pieces
/// (mirrors VarPro::project + VarPro::jacobian and linalg::normal_fit /
/// factor_with). Returns gram share of the composite. On the Normal path
/// rows include chol factor+solve, Phi^T r, refinement and Jacobian
/// projection algebra; on the SVD-fallback path rows instead include the
/// discarded gram+chol attempt, the QR+plain-SVD factor, U formation,
/// U^T D and the U gemm -- whichever production actually pays at this theta.
fn run_varpro(label: &str, case: &Case) -> f64 {
    let model = compile(&case.expr, &["x".to_string()], case.names.as_deref()).unwrap();
    let mut prob = Problem::new(&model, vec![case.x.clone()], case.y.clone(), None).unwrap();
    let (m, p, k) = (prob.m, prob.p, prob.lin.len());
    let nb = p - k;
    let theta = case.p0.clone();
    assert!(k > 0 && nb > 0, "{label}: expected separable with nonlinear params");

    let mut phi = DMatrix::zeros(m, k);
    let mut cvec = vec![0.0f64; m];
    prob.separable(&theta, &mut cvec, &mut phi);
    let target = DVector::from_iterator(m, (0..m).map(|i| prob.y_eff[i] - cvec[i]));
    let gvec = phi.tr_mul(&target);
    let gram0 = gram(&phi);

    // Production path decision (linalg::normal_fit): gram -> Cholesky ->
    // pivot gate pivots.min() > 1e-5 * pivots.max(), else SVD fallback.
    let chol_res = gram0.clone().cholesky();
    let chol_ok = chol_res.is_some();
    let (chol0, pivot_ratio, is_normal) = match chol_res {
        Some(ch) => {
            let piv = ch.l_dirty().diagonal();
            let r = piv.min() / piv.max();
            let ok = r > 1e-5;
            (if ok { Some(ch) } else { None }, r, ok)
        }
        None => (None, f64::NAN, false),
    };
    println!(
        "{label}: m={m} p={p} k={k} nb={nb} chol_exists={chol_ok} \
         pivot_ratio={pivot_ratio:.3e} -> production {} path",
        if is_normal { "Normal" } else { "SVD-fallback" }
    );
    if !is_normal {
        let eig = gram0.clone().symmetric_eigen();
        let ev = &eig.eigenvalues;
        println!(
            "  gram eigenvalues: min {:.3e} max {:.3e} cond {:.3e}; \
             normal_fit rejected => gram+chol attempt discarded every residual, \
             QR+plain-SVD factorisation paid instead",
            ev.min(),
            ev.max(),
            ev.max() / ev.min().max(1e-300)
        );
    }

    let mut dnl = DMatrix::zeros(m, nb);
    prob.jacobian_nonlinear(&theta, &mut dnl);

    // sep tape via Bound (eval + copy-out into phi/c), as in tapebench.
    let mut bsep = Bound::new(
        model.sep.clone().expect("sep tape"),
        std::slice::from_ref(&case.x),
        m,
        p,
    )
    .unwrap();
    let mut phi_b = DMatrix::zeros(m, k);
    let mut c_b = vec![0.0f64; m];
    let t_sep_bound = bench_best(|| {
        bsep.eval(&theta);
        bsep.output_into(0, &mut c_b);
        let s = phi_b.as_mut_slice();
        for kk in 0..k {
            bsep.output_into(1 + kk, &mut s[kk * m..(kk + 1) * m]);
        }
        phi_b[(0, 0)] + c_b[0]
    });
    let t_sep_prob = bench_best(|| {
        prob.separable(&theta, &mut cvec, &mut phi);
        phi[(0, 0)] + cvec[0]
    });
    let t_gram = bench_best(|| {
        let g = gram(&phi);
        g[(0, 0)] + g[(k - 1, k - 1)]
    });
    let t_trmul_r = bench_best(|| {
        let g = phi.tr_mul(&target);
        g[0]
    });
    let t_fjnl = bench_best(|| {
        prob.jacobian_nonlinear(&theta, &mut dnl);
        dnl[(0, 0)]
    });

    let mut rows: Vec<(&'static str, f64, bool)> = vec![
        ("sep tape (Bound eval+copy)", t_sep_bound, true),
        ("sep via Problem::separable (alt)", t_sep_prob, false),
        ("gram(Phi) [replica]", t_gram, true),
        ("Phi^T r", t_trmul_r, true),
        ("fj_nonlin (Problem::jacobian_nonlinear)", t_fjnl, true),
    ];

    let t_comp: f64;
    if is_normal {
        let chol0 = chol0.expect("normal chol");
        let alpha0 = chol0.solve(&gvec);
        let xtd0 = phi.tr_mul(&dnl);
        let xtd_sol = chol0.solve(&xtd0);
        let t_chol_solve = bench_best(|| {
            let ch = gram0.clone().cholesky().expect("chol");
            let x = ch.solve(&gvec);
            x[0]
        });
        let t_refine = bench_best(|| {
            let mut tv = DVector::zeros(m);
            tv.gemv(1.0, &phi, &alpha0, 0.0);
            let mut dr = phi.tr_mul(&tv);
            chol0.solve_mut(&mut dr);
            dr[0] + tv[0]
        });
        let t_resid_gemv = bench_best(|| {
            let mut r = target.clone();
            r.gemv(1.0, &phi, &alpha0, -1.0);
            r[0]
        });
        let t_trmul_d = bench_best(|| {
            let v = phi.tr_mul(&dnl);
            v[(0, 0)]
        });
        let t_solve_xtd = bench_best(|| {
            let s = chol0.solve(&xtd0);
            s[(0, 0)]
        });
        let t_gemm = bench_best(|| {
            let mut j = dnl.clone();
            j.gemm(-1.0, &phi, &xtd_sol, 1.0);
            j[(0, 0)]
        });
        rows.push(("chol factor+solve (incl clone)", t_chol_solve, true));
        rows.push(("refine Phi*a,Phi^T(.),solve", t_refine, true));
        rows.push(("residual gemv Phi*alpha", t_resid_gemv, true));
        rows.push(("Phi^T D (tr_mul mat)", t_trmul_d, true));
        rows.push(("chol solve (Phi^T D rhs)", t_solve_xtd, true));
        rows.push(("gemm Phi*X (incl D copy)", t_gemm, true));

        let mut phi_c = DMatrix::zeros(m, k);
        let mut c_c = vec![0.0f64; m];
        let mut dnl_c = DMatrix::zeros(m, nb);
        t_comp = bench_best(|| {
            bsep.eval(&theta);
            bsep.output_into(0, &mut c_c);
            let s = phi_c.as_mut_slice();
            for kk in 0..k {
                bsep.output_into(1 + kk, &mut s[kk * m..(kk + 1) * m]);
            }
            let tgt = DVector::from_iterator(m, (0..m).map(|i| prob.y_eff[i] - c_c[i]));
            let g = gram(&phi_c);
            let ch = g.cholesky().expect("chol");
            let gg = phi_c.tr_mul(&tgt);
            let mut alpha = ch.solve(&gg);
            let tv = &phi_c * &alpha;
            let mut dr = phi_c.tr_mul(&tv);
            for (e, gr) in dr.iter_mut().zip(gg.iter()) {
                *e = *gr - *e;
            }
            ch.solve_mut(&mut dr);
            alpha += dr;
            let mut r = tgt;
            r.gemv(1.0, &phi_c, &alpha, -1.0);
            prob.jacobian_nonlinear(&theta, &mut dnl_c);
            let xtd = phi_c.tr_mul(&dnl_c);
            let sol = ch.solve(&xtd);
            let mut j = dnl_c.clone();
            j.gemm(-1.0, &phi_c, &sol, 1.0);
            r[0] + j[(0, 0)] + alpha[0]
        });
    } else {
        // SVD fallback pieces (factor_with tall path, verify=false), one-off.
        let qr0 = phi.clone().qr();
        let svd0 = qr0
            .r()
            .try_svd_unordered(true, true, f64::EPSILON, 10_000)
            .expect("svd");
        let ur0 = svd0.u.clone().expect("u");
        let s0 = svd0.singular_values.clone();
        let v0 = svd0.v_t.clone().expect("v_t").transpose();
        let smax = s0.iter().cloned().fold(0.0f64, f64::max);
        let tol = smax * (m.max(k) as f64) * f64::EPSILON;
        let keep_n = s0.iter().filter(|&&x| x > tol).count();
        let mut qtb0 = target.clone();
        qr0.q_tr_mul(&mut qtb0);
        let g0 = ur0.tr_mul(&qtb0.rows(0, k));
        let alpha_s = solve_with_g(&s0, &v0, &g0, tol);
        let u0 = qr0.q() * &ur0;
        let utd0 = u0.tr_mul(&dnl);
        println!(
            "  SVD fallback: smax={smax:.3e} rank_tol={tol:.3e} keep {keep_n}/{k} \
             s_min={:.3e}; U is m x {} (formed fresh in every Jacobian eval)",
            s0.min(),
            u0.ncols()
        );

        let t_chol_attempt = bench_best(|| {
            match gram0.clone().cholesky() {
                Some(ch) => {
                    let piv = ch.l_dirty().diagonal();
                    piv.min() / piv.max().max(1e-300)
                }
                None => -1.0,
            }
        });
        let t_svd_factor = bench_best(|| {
            let qr = phi.clone().qr();
            let svd = qr
                .r()
                .try_svd_unordered(true, true, f64::EPSILON, 10_000)
                .expect("svd");
            let ur = svd.u.expect("u");
            let mut qtb = target.clone();
            qr.q_tr_mul(&mut qtb);
            let g = ur.tr_mul(&qtb.rows(0, k));
            g[0] + svd.singular_values[0]
        });
        let t_u_form = bench_best(|| {
            let u = qr0.q() * &ur0;
            u[(0, 0)]
        });
        let t_solve_g = bench_best(|| {
            let x = solve_with_g(&s0, &v0, &g0, tol);
            x[0]
        });
        let t_resid_gemv = bench_best(|| {
            let mut r = target.clone();
            r.gemv(1.0, &phi, &alpha_s, -1.0);
            r[0]
        });
        let t_utd = bench_best(|| {
            let v = u0.tr_mul(&dnl);
            v[(0, 0)]
        });
        let t_gemm_u = bench_best(|| {
            let mut j = dnl.clone();
            j.gemm(-1.0, &u0, &utd0, 1.0);
            j[(0, 0)]
        });
        rows.push(("chol attempt (discarded, incl clone)", t_chol_attempt, true));
        rows.push(("SVD factor QR+plainSVD+Q^T r (fallback)", t_svd_factor, true));
        rows.push(("solve_with_g (V/G)", t_solve_g, true));
        rows.push(("residual gemv Phi*alpha", t_resid_gemv, true));
        rows.push(("U formation Q*Ur", t_u_form, true));
        rows.push(("U^T D (tr_mul mat)", t_utd, true));
        rows.push(("gemm U*(U^T D) (incl D copy)", t_gemm_u, true));

        let mut phi_c = DMatrix::zeros(m, k);
        let mut c_c = vec![0.0f64; m];
        let mut dnl_c = DMatrix::zeros(m, nb);
        t_comp = bench_best(|| {
            bsep.eval(&theta);
            bsep.output_into(0, &mut c_c);
            let s = phi_c.as_mut_slice();
            for kk in 0..k {
                bsep.output_into(1 + kk, &mut s[kk * m..(kk + 1) * m]);
            }
            let tgt = DVector::from_iterator(m, (0..m).map(|i| prob.y_eff[i] - c_c[i]));
            let _g = gram(&phi_c); // discarded normal attempt (production)
            let _ = _g.clone().cholesky();
            let qr = phi_c.clone().qr();
            let svd = qr
                .r()
                .try_svd_unordered(true, true, f64::EPSILON, 10_000)
                .expect("svd");
            let ur = svd.u.expect("u");
            let sv = svd.singular_values;
            let vv = svd.v_t.expect("v_t").transpose();
            let smx = sv.iter().cloned().fold(0.0f64, f64::max);
            let tl = smx * (m.max(k) as f64) * f64::EPSILON;
            let mut qtb = tgt.clone();
            qr.q_tr_mul(&mut qtb);
            let gg = ur.tr_mul(&qtb.rows(0, k));
            let alpha = solve_with_g(&sv, &vv, &gg, tl);
            let mut r = tgt;
            r.gemv(1.0, &phi_c, &alpha, -1.0);
            prob.jacobian_nonlinear(&theta, &mut dnl_c);
            let u = qr.q() * &ur;
            let utd = u.tr_mul(&dnl_c);
            let mut j = dnl_c.clone();
            j.gemm(-1.0, &u, &utd, 1.0);
            r[0] + j[(0, 0)] + alpha[0]
        });
    }

    let parts: f64 = rows.iter().filter(|r| r.2).map(|r| r.1).sum();
    println!("  {:<38} {:>12.0} ns {:>6.1}%", "COMPOSITE resid+jac", t_comp, 100.0);
    for (name, ns, _) in &rows {
        row(name, *ns, t_comp);
    }
    println!(
        "  sum-of-parts {parts:.0} ns = {:.2}x composite; gram share {:.2}%; \
         free-gram ceiling {:.3}x",
        parts / t_comp,
        100.0 * t_gram / t_comp,
        1.0 / (1.0 - t_gram / t_comp).max(1e-9)
    );
    t_gram / t_comp
}

/// coupled_tanh has no separable form: sep=None, lin empty -> Full LM route.
/// Times the LmFactor analog (gram(J) + chol + J^T r on the m x p Jacobian)
/// plus f/fj Bound tapes, vs a replicated Full iteration composite.
fn run_coupled_full(label: &str, case: &Case) -> f64 {
    let model = compile(&case.expr, &["x".to_string()], case.names.as_deref()).unwrap();
    let mut prob = Problem::new(&model, vec![case.x.clone()], case.y.clone(), None).unwrap();
    let (m, p) = (prob.m, prob.p);
    let theta = case.p0.clone();
    println!(
        "{label}: m={m} p={p} sep={} lin={:?} -> {} route (no VarPro Phi exists)",
        if prob.sep.is_some() { "present" } else { "None" },
        prob.lin,
        if prob.lin.is_empty() { "Full" } else { "other" }
    );
    let mut jmat = DMatrix::zeros(m, p);
    prob.jacobian(&theta, &mut jmat);
    let gramj0 = gram(&jmat);
    let cholj_try = gramj0.clone().cholesky();
    let cholj_ok = cholj_try.is_some();
    let cholj_pivot_ratio = match &cholj_try {
        Some(ch) => {
            let piv = ch.l_dirty().diagonal();
            piv.min() / piv.max()
        }
        None => f64::NAN,
    };
    let mut rvec_buf = vec![0.0f64; m];
    let _ = prob.residual(&theta, &mut rvec_buf);
    let rvec = DVector::from_iterator(m, rvec_buf.iter().copied());
    let jtr = jmat.tr_mul(&rvec);

    let mut bf = Bound::new(model.f.clone(), std::slice::from_ref(&case.x), m, p).unwrap();
    let mut bfj = Bound::new(model.fj.clone(), std::slice::from_ref(&case.x), m, p).unwrap();
    let mut out_f = vec![0.0f64; m];
    let mut jac_b = DMatrix::zeros(m, p);
    let t_f = bench_best(|| {
        bf.eval(&theta);
        bf.output_into(0, &mut out_f);
        out_f[0]
    });
    let t_fj = bench_best(|| {
        bfj.eval(&theta);
        let s = jac_b.as_mut_slice();
        for j in 0..p {
            bfj.output_into(1 + j, &mut s[j * m..(j + 1) * m]);
        }
        jac_b[(0, 0)]
    });
    let t_gramj = bench_best(|| {
        let g = gram(&jmat);
        g[(0, 0)] + g[(p - 1, p - 1)]
    });
    // factor+solve if PD, else the (discarded) attempt; checksum -1 marks fail.
    let t_cholj = bench_best(|| match gramj0.clone().cholesky() {
        Some(ch) => {
            let x = ch.solve(&jtr);
            x[0]
        }
        None => -1.0,
    });
    let t_jtr = bench_best(|| {
        let g = jmat.tr_mul(&rvec);
        g[0]
    });
    println!(
        "  chol(J^T J) exists: {chol_ok}, pivot_ratio={cholpiv:.3e} \
         (LmFactor Normal gate needs >1e-2; below it pays SVD of J instead -- \
         attempt timed above, any SVD cost excluded from composite)",
        chol_ok = cholj_ok,
        cholpiv = cholj_pivot_ratio
    );

    let mut jac_c = DMatrix::zeros(m, p);
    let mut out_c = vec![0.0f64; m];
    let t_comp = bench_best(|| {
        bf.eval(&theta);
        bf.output_into(0, &mut out_c);
        bfj.eval(&theta);
        let s = jac_c.as_mut_slice();
        for j in 0..p {
            bfj.output_into(1 + j, &mut s[j * m..(j + 1) * m]);
        }
        let g = gram(&jac_c);
        let rr = DVector::from_iterator(m, out_c.iter().zip(&case.y).map(|(&f, &yy)| f - yy));
        let gg = jac_c.tr_mul(&rr);
        let mut acc = gg[0] + jac_c[(0, 0)];
        if let Some(ch) = g.cholesky() {
            let x = ch.solve(&gg);
            acc += x[0];
        }
        acc
    });
    println!("  {:<38} {:>12.0} ns {:>6.1}%", "COMPOSITE full iter (f+fj+gramJ+chol+JTr)", t_comp, 100.0);
    row("f tape (Bound)", t_f, t_comp);
    row("fj tape (Bound)", t_fj, t_comp);
    row("gram(J) [LmFactor analog]", t_gramj, t_comp);
    row("chol(J^TJ)+solve/attempt (incl clone)", t_cholj, t_comp);
    row("J^T r", t_jtr, t_comp);
    println!(
        "  gram(J) share {:.2}% of Full composite; free-gram ceiling {:.3}x \
         (NOT a VarPro Phi gram -- closed form would need row weights)",
        100.0 * t_gramj / t_comp,
        1.0 / (1.0 - t_gramj / t_comp).max(1e-9)
    );
    t_gramj / t_comp
}

// -------------------------------------------------------------- PART 2 pieces

/// Detect exp column: constant positive ratio q = phi[n+1]/phi[n].
/// Returns q (1.0 for a constant column). Noise-free grids: exact to ulps.
fn detect_exp_q(col: &[f64]) -> Option<f64> {
    let m = col.len();
    if m < 4 {
        return None;
    }
    let maxabs = col.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    if !(maxabs > 0.0) || col.iter().any(|&v| v < -1e-9 * maxabs) {
        return None;
    }
    // first window with healthy magnitude (avoid underflow tail)
    let start = (0..m - 1).find(|&n| col[n] > 0.05 * maxabs)?;
    let end = (start + 8).min(m - 1);
    if end <= start {
        return None;
    }
    let mut ratios = Vec::new();
    for n in start..end {
        if col[n] == 0.0 {
            return None;
        }
        ratios.push(col[n + 1] / col[n]);
    }
    let q = ratios.iter().sum::<f64>() / ratios.len() as f64;
    if !(q > 0.0 && q < 1.05) {
        return None;
    }
    let maxdev = ratios.iter().map(|&r| (r - q).abs() / q).fold(0.0f64, f64::max);
    if maxdev > 1e-9 {
        return None;
    }
    Some(q)
}

/// Detect sin column on a grid starting at x_0 = 0: s_n = sin(theta*n),
/// theta = b*h (signed). Recurrence LS for cos(theta), sign/angle via
/// atan2(s_1, cos) with s_1 = sin(theta). Rejects nonzero phase (s_0 != 0).
fn detect_sin_theta(col: &[f64]) -> Option<f64> {
    let m = col.len();
    if m < 5 {
        return None;
    }
    let maxabs = col.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    if !(maxabs > 0.0) || col[0].abs() > 1e-9 * maxabs {
        return None;
    }
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for n in 1..m - 1 {
        num += col[n] * (col[n + 1] + col[n - 1]);
        den += col[n] * col[n];
    }
    if den <= 0.0 {
        return None;
    }
    let c = num / (2.0 * den);
    if !(-1.000_001..=1.000_001).contains(&c) {
        return None;
    }
    let c = c.clamp(-1.0, 1.0);
    let mut maxres = 0.0f64;
    for n in 1..m - 1 {
        maxres = maxres.max((col[n + 1] - 2.0 * c * col[n] + col[n - 1]).abs());
    }
    if maxres > 1e-9 * maxabs {
        return None;
    }
    Some(col[1].atan2(c))
}

/// Sum_{n=0}^{m-1} exp(l*n), l <= 0 typical (l could be slightly positive if
/// a fitted b went negative). expm1 form is accurate as l -> 0; l == 0 -> m.
fn geom_sum(l: f64, m: usize) -> f64 {
    if l == 0.0 {
        m as f64
    } else {
        (l * m as f64).exp_m1() / l.exp_m1()
    }
}

/// Sum_{n=0}^{m-1} cos(n*theta). Dirichlet product form, series near 0.
fn cos_sum(theta: f64, m: usize) -> f64 {
    if theta.abs() < 5e-4 {
        let n = (m - 1) as f64;
        let t2 = n * (n + 1.0) * (2.0 * n + 1.0) / 6.0;
        let t4 = n * (n + 1.0) * (2.0 * n + 1.0) * (3.0 * n * n + 3.0 * n - 1.0) / 30.0;
        let t6 = n * (n + 1.0) * (2.0 * n + 1.0)
            * (3.0 * n.powi(4) + 6.0 * n.powi(3) - 3.0 * n - 1.0)
            / 42.0;
        let t2v = theta.powi(2);
        m as f64 - t2v / 2.0 * t2 + t2v.powi(2) / 24.0 * t4 - t2v.powi(3) / 720.0 * t6
    } else {
        ((m as f64 * theta / 2.0).sin() * (((m - 1) as f64 * theta) / 2.0).cos())
            / (theta / 2.0).sin()
    }
}

fn closed_gram_exp(log_q: &[f64], m: usize) -> DMatrix<f64> {
    let k = log_q.len();
    let mut g = DMatrix::zeros(k, k);
    for i in 0..k {
        for j in i..k {
            let v = geom_sum(log_q[i] + log_q[j], m);
            g[(i, j)] = v;
            g[(j, i)] = v;
        }
    }
    g
}

fn closed_gram_sin(thetas: &[f64], m: usize) -> DMatrix<f64> {
    let k = thetas.len();
    let mut g = DMatrix::zeros(k, k);
    for i in 0..k {
        for j in i..k {
            let v = 0.5 * (cos_sum(thetas[i] - thetas[j], m) - cos_sum(thetas[i] + thetas[j], m));
            g[(i, j)] = v;
            g[(j, i)] = v;
        }
    }
    g
}

fn gram_diff(a: &DMatrix<f64>, b: &DMatrix<f64>) -> (f64, f64) {
    let (mut mx, mut mr) = (0.0f64, 0.0f64);
    for x in a.iter().zip(b.iter()) {
        let d = (x.0 - x.1).abs();
        mx = mx.max(d);
        mr = mr.max(d / x.1.abs().max(1.0));
    }
    (mx, mr)
}

fn col_of(phi: &DMatrix<f64>, j: usize) -> &[f64] {
    let m = phi.nrows();
    let s = phi.as_slice();
    &s[j * m..(j + 1) * m]
}

/// PART 2 prototype run for one mixture family (sin or exp), p=50 m=200.
/// `gram_share` = Part-1 gram share of the composite iteration (for ceilings).
fn run_proto(label: &str, case: &Case, is_sin: bool, gram_share: f64) {
    let model = compile(&case.expr, &["x".to_string()], case.names.as_deref()).unwrap();
    let mut prob = Problem::new(&model, vec![case.x.clone()], case.y.clone(), None).unwrap();
    let (m, k) = (prob.m, prob.lin.len());
    let h = case.x[1] - case.x[0];
    let theta = case.p0.clone();
    let mut phi = DMatrix::zeros(m, k);
    let mut cvec = vec![0.0f64; m];
    prob.separable(&theta, &mut cvec, &mut phi);
    let direct = gram(&phi);
    let b_true: Vec<f64> = (0..k).map(|i| theta[2 * i + 1]).collect();
    println!("{label} proto: m={m} k={k} h={h:.6} b range [{:.3},{:.3}]",
        b_true.iter().cloned().fold(f64::INFINITY, f64::min),
        b_true.iter().cloned().fold(0.0f64, f64::max));

    // Oracle closed form (b threaded from theta -- the plumbing alternative).
    let oracle = if is_sin {
        let th: Vec<f64> = b_true.iter().map(|&b| b * h).collect();
        closed_gram_sin(&th, m)
    } else {
        let lq: Vec<f64> = b_true.iter().map(|&b| -b * h).collect();
        closed_gram_exp(&lq, m)
    };
    let (omx, omr) = gram_diff(&oracle, &direct);
    println!("  oracle closed vs direct: max_abs={omx:.3e} max_rel={omr:.3e}");

    // Detection from Phi columns only.
    let det_err;
    let detected = if is_sin {
        let mut ths = Vec::with_capacity(k);
        let mut e = 0.0f64;
        for j in 0..k {
            match detect_sin_theta(col_of(&phi, j)) {
                Some(t) => {
                    e = e.max((t - b_true[j] * h).abs());
                    ths.push(t);
                }
                None => {
                    println!("  DETECT FAIL sin col {j}");
                    ths.push(0.0);
                }
            }
        }
        det_err = e;
        closed_gram_sin(&ths, m)
    } else {
        let mut lq = Vec::with_capacity(k);
        let mut e = 0.0f64;
        for j in 0..k {
            match detect_exp_q(col_of(&phi, j)) {
                Some(q) => {
                    let l = q.ln();
                    e = e.max((l + b_true[j] * h).abs() / h); // implied |db|
                    lq.push(l);
                }
                None => {
                    println!("  DETECT FAIL exp col {j}");
                    lq.push(0.0);
                }
            }
        }
        det_err = e;
        closed_gram_exp(&lq, m)
    };
    let (dmx, dmr) = gram_diff(&detected, &direct);
    println!(
        "  detected closed vs direct: max_abs={dmx:.3e} max_rel={dmr:.3e} \
         param_est_err={det_err:.3e} (b units for exp, theta=bh for sin)"
    );
    let tol_ok = dmx <= 1e-10 && omx <= 1e-10;
    println!("  verify@1e-10_abs: {}", if tol_ok { "PASS" } else { "FAIL (see diffs)" });

    // Timings.
    let t_direct = bench_best(|| {
        let g = gram(&phi);
        g[(0, 0)]
    });
    let (t_closed_oracle, t_detect, t_detect_closed, t_full_verify, t_sampled) = if is_sin {
        let th_or: Vec<f64> = b_true.iter().map(|&b| b * h).collect();
        let co = bench_best(|| {
            let g = closed_gram_sin(&th_or, m);
            g[(0, 0)]
        });
        let td = bench_best(|| {
            let mut s = 0.0;
            for j in 0..k {
                s += detect_sin_theta(col_of(&phi, j)).unwrap_or(0.0);
            }
            s
        });
        let tdc = bench_best(|| {
            let ths: Vec<f64> = (0..k).map(|j| detect_sin_theta(col_of(&phi, j)).unwrap_or(0.0)).collect();
            let g = closed_gram_sin(&ths, m);
            g[(0, 0)]
        });
        let tfv = bench_best(|| {
            let ths: Vec<f64> = (0..k).map(|j| detect_sin_theta(col_of(&phi, j)).unwrap_or(0.0)).collect();
            let g = closed_gram_sin(&ths, m);
            let d = gram(&phi);
            let (mx, _) = gram_diff(&g, &d);
            mx
        });
        let tsp = bench_best(|| {
            let ths: Vec<f64> = (0..k).map(|j| detect_sin_theta(col_of(&phi, j)).unwrap_or(0.0)).collect();
            let g = closed_gram_sin(&ths, m);
            // sampled verification: 4 entries by direct dot
            let mut mx = 0.0f64;
            for &(i, j) in &[(0usize, 0usize), (k - 1, k - 1), (0, k - 1), (k / 2, k / 2)] {
                let d = phi.column(i).dot(&phi.column(j));
                mx = mx.max((d - g[(i, j)]).abs());
            }
            mx
        });
        (co, td, tdc, tfv, tsp)
    } else {
        let lq_or: Vec<f64> = b_true.iter().map(|&b| -b * h).collect();
        let co = bench_best(|| {
            let g = closed_gram_exp(&lq_or, m);
            g[(0, 0)]
        });
        let td = bench_best(|| {
            let mut s = 0.0;
            for j in 0..k {
                s += detect_exp_q(col_of(&phi, j)).map_or(0.0, f64::ln);
            }
            s
        });
        let tdc = bench_best(|| {
            let lq: Vec<f64> = (0..k)
                .map(|j| detect_exp_q(col_of(&phi, j)).map_or(0.0, |q| q.ln()))
                .collect();
            let g = closed_gram_exp(&lq, m);
            g[(0, 0)]
        });
        let tfv = bench_best(|| {
            let lq: Vec<f64> = (0..k)
                .map(|j| detect_exp_q(col_of(&phi, j)).map_or(0.0, |q| q.ln()))
                .collect();
            let g = closed_gram_exp(&lq, m);
            let d = gram(&phi);
            let (mx, _) = gram_diff(&g, &d);
            mx
        });
        let tsp = bench_best(|| {
            let lq: Vec<f64> = (0..k)
                .map(|j| detect_exp_q(col_of(&phi, j)).map_or(0.0, |q| q.ln()))
                .collect();
            let g = closed_gram_exp(&lq, m);
            let mut mx = 0.0f64;
            for &(i, j) in &[(0usize, 0usize), (k - 1, k - 1), (0, k - 1), (k / 2, k / 2)] {
                let d = phi.column(i).dot(&phi.column(j));
                mx = mx.max((d - g[(i, j)]).abs());
            }
            mx
        });
        (co, td, tdc, tfv, tsp)
    };
    println!("  direct gram            {t_direct:>10.0} ns (1.00x)");
    println!("  closed oracle (b given){t_closed_oracle:>10.0} ns ({:.1}x vs direct)", t_direct / t_closed_oracle);
    println!("  detection only         {t_detect:>10.0} ns");
    println!("  detect+closed          {t_detect_closed:>10.0} ns ({:.1}x vs direct)", t_direct / t_detect_closed);
    println!("  detect+closed+FULLVERIFY{t_full_verify:>10.0} ns ({:.2}x vs direct)", t_direct / t_full_verify);
    println!("  detect+closed+sampled  {t_sampled:>10.0} ns ({:.1}x vs direct)", t_direct / t_sampled);
    // Iteration-level ceilings using sinmix gram share (same m/k shape).
    let iter_of = |gram_ns: f64| -> f64 {
        // composite = gram/share; replace gram with gram_ns
        let comp = t_direct / gram_share.max(1e-9);
        comp / (comp - t_direct + gram_ns)
    };
    println!(
        "  iteration ceiling @gram_share={:.1}%: oracle {:.3}x, detect+closed {:.3}x, \
         +sampled-verify {:.3}x, +full-verify {:.3}x (needs >=2x)",
        100.0 * gram_share,
        iter_of(t_closed_oracle),
        iter_of(t_detect_closed),
        iter_of(t_sampled),
        iter_of(t_full_verify)
    );
}

fn main() {
    println!("== gramshare: VarPro gram share + closed-form gram prototype ==");
    println!("timings: best-of-9 calibrated batches (>20ms/batch), ns/op\n");

    let sin50 = sin_mixture(50, 13);
    assert_eq!(sin50.x.len(), 200);
    let s50 = run_varpro("sinmix p=50 m=200", &sin50);
    println!();

    let sin8 = sin_mixture(8, 22);
    assert_eq!(sin8.x.len(), 64);
    let s8 = run_varpro("sinmix p=8 m=64", &sin8);
    println!();

    let ct = coupled_tanh(99, 7);
    assert_eq!(ct.x.len(), 396);
    let sct = run_coupled_full("coupled_tanh p=99 m=396", &ct);
    println!();

    let max_share = s50.max(s8);
    let force = std::env::var_os("GRAMSHARE_FORCE_PROTO").is_some();
    println!("== summary ==");
    println!("gram shares of composite iteration: sinmix p=50 {:.2}%, sinmix p=8 {:.2}%, \
              coupled_tanh gram(J) {:.2}% (Full route, not Phi)",
        100.0 * s50, 100.0 * s8, 100.0 * sct);
    println!("free-gram ceilings (VarPro): p=50 {:.3}x, p=8 {:.3}x (2x needs share>=50% even if gram were free)",
        1.0 / (1.0 - s50).max(1e-9), 1.0 / (1.0 - s8).max(1e-9));

    if max_share >= 0.20 || force {
        println!("\n== PART 2: closed-form gram prototype{} ==",
            if force && max_share < 0.20 { " (forced micro-ceiling; gate failed)" } else { "" });
        run_proto("sinmix p=50", &sin50, true, s50);
        println!();
        let exp50 = exp_mixture(50, 16);
        assert_eq!(exp50.x.len(), 200);
        // expmix gram share ~= sinmix p50 share (same m,k; tape differs slightly)
        run_proto("expmix p=50", &exp50, false, s50);
        if max_share >= 0.20 {
            println!("\nverdict input: compare iteration ceilings above vs 2x bar");
        } else {
            println!("\nVERDICT: gram share <20% -> closed-form gram DEAD as a 2x VarPro lever \
                      (prototype above is the micro-ceiling only)");
        }
    } else {
        println!("\nVERDICT: gram share < 20% of fit work -> closed-form/structured Gram is DEAD \
                  as a 2x lever on VarPro mixture fits. Stopping (no PART 2).\n\
                  Set GRAMSHARE_FORCE_PROTO=1 to measure the closed-form micro-ceiling anyway.");
    }
}
