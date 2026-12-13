//! Square-Jacobian (MGH) measurement for the `square-normal` prototype.
//!
//! Class under test: fits whose LM factorisation in `LmFactor::new` receives
//! a SQUARE Jacobian (rows == cols), the system is well conditioned enough
//! that the Gram/Cholesky pivot ratio passes the production gate
//! (`FAST_PATH_PIVOT_RATIO = 1e-2`, on the column-scaled Jacobian), so the
//! prototype takes the Normal-equations path instead of a direct SVD.
//! 2x bar: >=2x on that class at fit level (factor cost is only one share
//! of an iteration; see the ceiling arithmetic printed in PART 2).
//!
//! PART 1 (kernel): for square n, time the two production factorisation
//! costs with nalgebra only -- (a) the SVD fallback of `factor_with`'s
//! `else` branch (`try_svd_unordered(true, true, SVD_EPS, SVD_MAX_ITERS)`
//! on a clone + `U^T b`, exactly `plain_svd_owned` + gradient) and one
//! spectral `Factor::step`; (b) the Normal attempt (`gram` column dots +
//! clone Cholesky + pivot check + `A^T b`, as in `LmFactor::new` for
//! n > 4; for n <= 4 production uses the stack pivot check, so the n<=4
//! Normal times here are slight overestimates) and one Normal step
//! (damped Cholesky solve, plus the `refine` pass through the original A
//! that the prototype keeps on for square systems). Matrices are
//! well conditioned by construction (singular values log-spaced in
//! [1, 3], random orthogonal factors), so the pivot gate passes.
//!
//! PART 2 (fits): representative MGH residual systems from
//! `bench/suites/mgh.py`, encoded exactly as the shipped bench exports
//! them (`bench/fitter/export.py`): one scalar expression
//! `sum_i _r{i} * (residual_i(x))` over indicator data columns
//! `_r{i} = e_i`, y = 0, fitted through the public `compile`/`fit` API.
//! The Jacobian handed to `LmFactor` then equals the true residual
//! Jacobian, and is square iff #residuals == #params. Tape evaluation
//! is pessimistic vs a hypothetical vector-output tape (every residual
//! is evaluated on every row), so fit-level factor shares here are
//! lower bounds for a native vector model. Per case this prints the
//! route implied by the linear-parameter detection (Full / Separable /
//! Linear, from `Problem::lin`), the column-scaled Gram pivot ratio at
//! x0 and 10*x0 (the gate `LmFactor::new` applies at its first
//! iteration; the cumulative column scaling of later iterations is not
//! reproduced), median fit wall time, and at x0 the fj-tape time vs the
//! SVD/Normal factor times (a factor-share ceiling at the start point).
//!
//! Run (exact = default build, sqnorm = prototype):
//!   cargo run --release --offline --manifest-path \
//!     bench/trigexplore/fitbench/Cargo.toml --bin mghbench
//!   cargo run --release --offline --manifest-path \
//!     bench/trigexplore/fitbench/Cargo.toml --features sqnorm --bin mghbench
//! Env: MGHBENCH_SCALE=<f64> scales every start (panel starts are
//! x0/10*x0/100*x0); MGHBENCH_NO_KERNEL=1 skips PART 1;
//! MGHBENCH_ONLY=sub1,sub2 keeps cases whose name contains a substring.

use std::hint::black_box;
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::constants::{FAST_PATH_PIVOT_RATIO, SVD_EPS, SVD_MAX_ITERS};
use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions};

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

/// Verbatim replica of `gram` in src/linalg.rs.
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

/// Best-of-5 batch timing, calibrated so each batch runs >10 ms.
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
        if t0.elapsed().as_secs_f64() * 1e9 > 10e6 || reps >= 4_000_000 {
            break;
        }
        reps *= 4;
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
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

/// Square matrix with singular values log-spaced in [1, 3] (cond = 3)
/// from deterministic random orthogonal factors.
fn well_conditioned(n: usize, seed: u64) -> DMatrix<f64> {
    let mut rng = Rng(seed);
    let mk_q = |rng: &mut Rng| {
        let r = DMatrix::from_fn(n, n, |_, _| rng.range(-1.0, 1.0));
        r.qr().q()
    };
    let q1 = mk_q(&mut rng);
    let q2 = mk_q(&mut rng);
    let sv: Vec<f64> = (0..n)
        .map(|i| {
            if n == 1 {
                1.0
            } else {
                3.0f64.powf(i as f64 / (n - 1) as f64)
            }
        })
        .collect();
    DMatrix::from_fn(n, n, |i, j| {
        (0..n).map(|k| q1[(i, k)] * sv[k] * q2[(j, k)]).sum()
    })
}

fn pivot_ratio(ata: &DMatrix<f64>) -> Option<f64> {
    let chol = ata.clone().cholesky()?;
    let piv = chol.l_dirty().diagonal();
    let (lo, hi) = (piv.min(), piv.max());
    (hi > 0.0).then(|| lo / hi)
}

// ---------------------------------------------------------------- PART 1

fn kernel_table() {
    println!("== PART 1: square kernel, SVD factor vs Normal factor (ns/op, best) ==");
    println!(
        "{:>3} {:>7} {:>9} {:>5} {:>10} {:>10} {:>6} {:>9} {:>11} {:>11} {:>10} {:>13} {:>13} {:>8}",
        "n", "cond", "pivot", "gate", "svd_fac", "norm_fac", "fac_x", "svd_step",
        "norm_step*", "norm_noref", "step_x", "svd_fac+step", "norm_fac+step", "tot_x"
    );
    for &n in &[2usize, 3, 4, 5, 6, 8, 10, 12, 16, 20, 40] {
        let a = well_conditioned(n, 0x5eed_0000 + n as u64);
        let b = DVector::from_iterator(n, (0..n).map(|i| (i as f64 * 0.37).sin() + 0.3));
        let ata = gram(&a);
        let pr = pivot_ratio(&ata).unwrap_or(f64::NAN);
        let gate = pr > FAST_PATH_PIVOT_RATIO;

        // SVD artefacts for the step timing (Factor::step replica).
        let svd = a
            .clone()
            .try_svd_unordered(true, true, SVD_EPS, SVD_MAX_ITERS)
            .expect("svd");
        let (u, s, v) = (
            svd.u.expect("u"),
            svd.singular_values,
            svd.v_t.expect("v_t").transpose(),
        );
        let smax = s.iter().cloned().fold(0.0f64, f64::max);
        let smin = s.iter().cloned().fold(f64::INFINITY, f64::min);
        let tol = smax * n as f64 * f64::EPSILON;
        let g_svd = u.tr_mul(&b);
        let lam = 1e-3 * smax * smax;

        let t_svd_fac = bench_best(|| {
            let sv = a
                .clone()
                .try_svd_unordered(true, true, SVD_EPS, SVD_MAX_ITERS)
                .expect("svd");
            let g = sv.u.as_ref().expect("u").tr_mul(&b);
            g[0] + sv.singular_values[0]
        });
        let t_norm_fac = bench_best(|| {
            let at = gram(&a);
            let ok = match pivot_ratio(&at) {
                Some(r) => r > FAST_PATH_PIVOT_RATIO,
                None => false,
            };
            let g = if ok { a.tr_mul(&b) } else { DVector::zeros(n) };
            at[(0, 0)] + g[0]
        });
        let t_svd_step = bench_best(|| {
            let mut out = DVector::zeros(n);
            for i in 0..s.len() {
                let si = s[i];
                if si <= tol {
                    continue;
                }
                let coef = si / (si * si + lam);
                out.axpy(-coef * g_svd[i], &v.column(i), 1.0);
            }
            out[0]
        });
        let g_norm = a.tr_mul(&b);
        let t_norm_step = bench_best(|| {
            let mut damped = ata.clone();
            for i in 0..n {
                damped[(i, i)] += lam;
            }
            let Some(chol) = damped.cholesky() else {
                return 0.0;
            };
            let mut out = -&g_norm;
            chol.solve_mut(&mut out);
            // refine pass (production square choice): through the original A.
            let mut r = a.tr_mul(&(&a * &out));
            for ((e, &gr), &st) in r.iter_mut().zip(g_norm.iter()).zip(out.iter()) {
                *e = (-*e - gr) - st * lam;
            }
            chol.solve_mut(&mut r);
            out += r;
            out[0]
        });
        let t_norm_noref = bench_best(|| {
            let mut damped = ata.clone();
            for i in 0..n {
                damped[(i, i)] += lam;
            }
            let Some(chol) = damped.cholesky() else {
                return 0.0;
            };
            let mut out = -&g_norm;
            chol.solve_mut(&mut out);
            out[0]
        });

        let svd_tot = t_svd_fac + t_svd_step;
        let nor_tot = t_norm_fac + t_norm_step;
        println!(
            "{:>3} {:>7.1} {:>9.3e} {:>5} {:>10.0} {:>10.0} {:>6.2} {:>9.0} {:>11.0} {:>11.0} {:>10.2} {:>13.0} {:>13.0} {:>8.2}",
            n,
            smax / smin,
            pr,
            if gate { "pass" } else { "FAIL" },
            t_svd_fac,
            t_norm_fac,
            t_svd_fac / t_norm_fac,
            t_svd_step,
            t_norm_step,
            t_norm_noref,
            t_svd_step / t_norm_noref.max(1e-9),
            svd_tot,
            nor_tot,
            svd_tot / nor_tot,
        );
    }
    println!(
        "* norm_step includes the refine pass (A*x, A^T*, damped solve); norm_noref omits it."
    );
    println!("  fac_x = svd_fac/norm_fac; tot_x = (svd_fac+svd_step)/(norm_fac+norm_step) at 1 accepted trial.");
    println!(
        "  Normal retries re-factor the damped Gram per trial; the SVD factor serves every lambda."
    );
}

// ---------------------------------------------------------------- PART 2

struct MgCase {
    name: String,
    residuals: Vec<String>,
    params: Vec<String>,
    x0: Vec<f64>,
}

fn xs(n: usize) -> Vec<String> {
    (1..=n).map(|i| format!("x{i}")).collect()
}

fn case(name: &str, residuals: Vec<String>, x0: Vec<f64>) -> MgCase {
    let n = x0.len();
    MgCase {
        name: name.into(),
        residuals,
        params: xs(n),
        x0,
    }
}

fn cases() -> Vec<MgCase> {
    let mut out: Vec<MgCase> = Vec::new();
    // Square residual systems (m == p), Full-route candidates.
    out.push(case(
        "03_powell_badly_scaled",
        vec!["10000*x1*x2-1".into(), "exp(-x1)+exp(-x2)-1.0001".into()],
        vec![0.0, 1.0],
    ));
    out.push(case(
        "13_powell_singular",
        vec![
            "x1+10*x2".into(),
            "sqrt(5)*(x3-x4)".into(),
            "(x2-2*x3)^2".into(),
            "sqrt(10)*(x1-x4)^2".into(),
        ],
        vec![3.0, -1.0, 0.0, 1.0],
    ));
    {
        let mut r = Vec::new();
        for i in 0..3 {
            let (a, b, c, d) = (4 * i + 1, 4 * i + 2, 4 * i + 3, 4 * i + 4);
            r.push(format!("x{a}+10*x{b}"));
            r.push(format!("sqrt(5)*(x{c}-x{d})"));
            r.push(format!("(x{b}-2*x{c})^2"));
            r.push(format!("sqrt(10)*(x{a}-x{d})^2"));
        }
        let mut x0 = Vec::new();
        for _ in 0..3 {
            x0.extend([3.0, -1.0, 0.0, 1.0]);
        }
        out.push(case("22_extended_powell_n12", r, x0));
    }
    {
        let cos_sum = xs(10)
            .iter()
            .map(|x| format!("cos({x})"))
            .collect::<Vec<_>>()
            .join("+");
        let r = (1..=10)
            .map(|i| format!("10-({cos_sum})+{i}*(1-cos(x{i}))-sin(x{i})"))
            .collect();
        out.push(case("26_trigonometric_n10", r, vec![0.1; 10]));
    }
    {
        let n = 10;
        let h = 1.0 / (n + 1) as f64;
        let xx = |i: usize| -> String {
            if i == 0 || i == n + 1 {
                "0".into()
            } else {
                format!("x{i}")
            }
        };
        let r = (1..=n)
            .map(|i| {
                format!(
                    "2*{0}-{1}-{2}+{3:.17e}*({0}+{4:.17e}+1)^3/2",
                    xx(i),
                    xx(i - 1),
                    xx(i + 1),
                    h * h,
                    i as f64 * h
                )
            })
            .collect();
        let x0 = (1..=n)
            .map(|i| i as f64 * h * (i as f64 * h - 1.0))
            .collect();
        out.push(case("28_discrete_boundary_value_n10", r, x0));
    }
    {
        let n = 10;
        let h = 1.0 / (n + 1) as f64;
        // mgh.py: t_j = j*h for j = 0..n-1 (python x[j]); 1-based x[j+1] has
        // t = (j)*h here. r_i = x_i + h*((1-t_i)*s1 + t_i*s2)/2.
        let term = |j: usize| -> String {
            let t = (j - 1) as f64 * h;
            format!("({t:.17e})*(x{j}+{:.17e}+1)^3", t)
        };
        let term2 = |j: usize| -> String {
            let t = (j - 1) as f64 * h;
            format!("(1-{t:.17e})*(x{j}+{:.17e}+1)^3", t)
        };
        let r = (1..=n)
            .map(|i| {
                let ti = (i - 1) as f64 * h;
                let s1: Vec<String> = (1..=i).map(term).collect();
                let s2: Vec<String> = (i + 1..=n).map(term2).collect();
                let s2s = if s2.is_empty() {
                    "0".to_string()
                } else {
                    s2.join("+")
                };
                format!(
                    "x{i}+{h:.17e}*((1-{ti:.17e})*({})+{ti:.17e}*({s2s}))/2",
                    s1.join("+")
                )
            })
            .collect();
        let x0 = (1..=n)
            .map(|i| {
                let t = (i - 1) as f64 * h;
                t * (t - 1.0)
            })
            .collect();
        out.push(case("29_discrete_integral_equation_n10", r, x0));
    }
    {
        let n = 10;
        let xx = |i: i32| -> String {
            if i <= 0 || i > n as i32 {
                "0".into()
            } else {
                format!("x{i}")
            }
        };
        let r = (1..=n)
            .map(|i| {
                format!(
                    "(3-2*x{i})*x{i}-{}-2*{}+1",
                    xx(i as i32 - 1),
                    xx(i as i32 + 1)
                )
            })
            .collect();
        out.push(case("30_broyden_tridiagonal_n10", r, vec![-1.0; n]));
    }
    {
        let n = 10usize;
        let r = (1..=n)
            .map(|i| {
                let lo = if i >= 5 { i - 5 } else { 1 }.max(1);
                let hi = (i + 1).min(n);
                let neigh: Vec<String> = (lo..=hi)
                    .filter(|&j| j != i)
                    .map(|j| format!("x{j}*(1+x{j})"))
                    .collect();
                format!("x{i}*(2+5*x{i}^2)+1-({})", neigh.join("+"))
            })
            .collect();
        out.push(case("31_broyden_banded_n10", r, vec![-1.0; n]));
    }
    {
        // Chebyshev T_i(2x-1), i=1..8, expanded in u=2x-1 (coeffs by recurrence).
        let n = 8usize;
        let mut polys: Vec<Vec<f64>> = vec![vec![1.0], vec![0.0, 1.0]];
        for _ in 2..=n {
            let k = polys.len();
            let mut next = vec![0.0; k + 1];
            for (p, &c) in polys[k - 1].iter().enumerate() {
                next[p + 1] += 2.0 * c;
            }
            for (p, &c) in polys[k - 2].iter().enumerate() {
                next[p] -= c;
            }
            polys.push(next);
        }
        let r = (1..=n)
            .map(|i| {
                let terms: Vec<String> = polys[i]
                    .iter()
                    .enumerate()
                    .filter(|(_, &c)| c != 0.0)
                    .map(|(p, &c)| {
                        if p == 0 {
                            format!("{c:.17e}")
                        } else {
                            format!("{c:.17e}*(2*x{{j}}-1)^{p}")
                        }
                    })
                    .collect();
                let per_j: Vec<String> = (1..=n)
                    .map(|j| {
                        let s = terms
                            .iter()
                            .map(|t| t.replace("{j}", &j.to_string()))
                            .collect::<Vec<_>>()
                            .join("+");
                        format!("({s})")
                    })
                    .collect();
                let integral = if i % 2 == 0 {
                    -1.0 / (i * i - 1) as f64
                } else {
                    0.0
                };
                format!("({})/{n}-({integral:.17e})", per_j.join("+"))
            })
            .collect();
        let x0 = (1..=n).map(|j| j as f64 / (n + 1) as f64).collect();
        out.push(case("35_chebyquad_n8", r, x0));
    }
    // Square residual systems that route Separable (controls: the square
    // LmFactor never sees them; reduced Jacobian is tall).
    out.push(case(
        "01_rosenbrock[sep]",
        vec!["10*(x2-x1^2)".into(), "1-x1".into()],
        vec![-1.2, 1.0],
    ));
    {
        let mut r = Vec::new();
        let mut x0 = Vec::new();
        for i in 0..5 {
            r.push(format!("10*(x{}-x{}^2)", 2 * i + 2, 2 * i + 1));
            r.push(format!("1-x{}", 2 * i + 1));
            x0.extend([-1.2, 1.0]);
        }
        out.push(case("21_extended_rosenbrock_n10[sep]", r, x0));
    }
    {
        let n = 10;
        let s: Vec<String> = (1..=n).map(|i| format!("x{i}")).collect();
        let mut r: Vec<String> = (1..n)
            .map(|i| format!("x{i}+({})-11", s.join("+")))
            .collect();
        r.push(format!(
            "({})-1",
            (1..=n)
                .map(|i| format!("x{i}"))
                .collect::<Vec<_>>()
                .join("*")
        ));
        out.push(case("27_brown_almost_linear_n10[mixed]", r, vec![0.5; n]));
    }
    out
}

/// Scaled-Jacobian pivot audit at one theta. Returns pivot ratio of the
/// Gram Cholesky (exactly the `LmFactor::new` gate inputs for a Full-route
/// problem at its first iteration), if computable.
fn audit(prob: &mut Problem, theta: &[f64]) -> (Option<f64>, f64) {
    let (m, p) = (prob.m, prob.p);
    let mut j = DMatrix::zeros(m, p);
    prob.jacobian(theta, &mut j);
    if !j.iter().all(|v| v.is_finite()) {
        return (None, f64::NAN);
    }
    // First-iteration column scaling of solvers/core.rs scale_and_max_cosine
    // (cumulative max over iterations reduces to the column norm here).
    for mut col in j.column_iter_mut() {
        let nrm = col.norm();
        let d = if nrm > 0.0 { nrm } else { 1.0 };
        col.unscale_mut(d);
    }
    let pr = pivot_ratio(&gram(&j));
    let eig = gram(&j).symmetric_eigen();
    let (lo, hi) = (
        eig.eigenvalues
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min),
        eig.eigenvalues.iter().cloned().fold(0.0f64, f64::max),
    );
    let cond = if lo > 0.0 {
        (hi / lo).sqrt()
    } else {
        f64::INFINITY
    };
    (pr, cond)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn fit_table(scale: f64) {
    println!(
        "\n== PART 2: MGH indicator-encoded fits through the public API (start scale {scale}x0) =="
    );
    for c in cases() {
        if let Ok(only) = std::env::var("MGHBENCH_ONLY") {
            if !only.split(',').any(|f| c.name.contains(f)) {
                continue;
            }
        }
        let x0s: Vec<f64> = c.x0.iter().map(|v| v * scale).collect();
        let m = c.residuals.len();
        let p = c.params.len();
        let vars: Vec<String> = (0..m).map(|i| format!("_r{i}")).collect();
        let expr = c
            .residuals
            .iter()
            .enumerate()
            .map(|(i, r)| format!("_r{i}*({r})"))
            .collect::<Vec<_>>()
            .join("+");
        let model = compile(&expr, &vars, Some(&c.params))
            .unwrap_or_else(|e| panic!("compile {}: {e}", c.name));
        // Indicator data columns e_i (bench/fitter/export.py encoding).
        let cols: Vec<Vec<f64>> = (0..m)
            .map(|i| (0..m).map(|r| if r == i { 1.0 } else { 0.0 }).collect())
            .collect();

        let (lin, nonlin, pr0, cond0, pr10, gate0) = {
            let mut prob = Problem::new(&model, cols.clone(), vec![0.0; m], None)
                .unwrap_or_else(|e| panic!("bind {}: {e}", c.name));
            let (a, bnd) = audit(&mut prob, &x0s);
            let theta10: Vec<f64> = x0s.iter().map(|v| 10.0 * v).collect();
            let (a10, _) = audit(&mut prob, &theta10);
            let g0 = a.is_some_and(|r| r > FAST_PATH_PIVOT_RATIO);
            (prob.lin.clone(), prob.nonlin.clone(), a, bnd, a10, g0)
        };
        let route = if lin.is_empty() {
            "Full"
        } else if nonlin.is_empty() {
            "Linear"
        } else {
            "Separable"
        };
        let target_cols = if route == "Full" { p } else { nonlin.len() };
        let square_target = m == target_cols && route != "Linear";

        // fj tape + factor costs at x0 on the (first-iteration) scaled J.
        let (t_fj_us, t_svd_us, t_norm_us) = {
            let mut prob = Problem::new(&model, cols.clone(), vec![0.0; m], None).unwrap();
            let mut j = DMatrix::zeros(m, p);
            prob.jacobian(&x0s, &mut j);
            let finite = j.iter().all(|v| v.is_finite());
            if finite && route == "Full" {
                for mut col in j.column_iter_mut() {
                    let nrm = col.norm();
                    col.unscale_mut(if nrm > 0.0 { nrm } else { 1.0 });
                }
                let b0 = DVector::from_iterator(m, (0..m).map(|i| (i as f64).sin()));
                let tfj = bench_best(|| {
                    prob.jacobian(&x0s, &mut j);
                    j[(0, 0)]
                }) / 1e3;
                let tsvd = bench_best(|| {
                    let sv = j
                        .clone()
                        .try_svd_unordered(true, true, SVD_EPS, SVD_MAX_ITERS)
                        .expect("svd");
                    sv.u.as_ref().expect("u").tr_mul(&b0)[0]
                }) / 1e3;
                let tnorm = bench_best(|| {
                    let at = gram(&j);
                    let ok = pivot_ratio(&at).is_some_and(|r| r > FAST_PATH_PIVOT_RATIO);
                    let g = if ok { j.tr_mul(&b0) } else { DVector::zeros(p) };
                    at[(0, 0)] + g[0]
                }) / 1e3;
                (tfj, tsvd, tnorm)
            } else {
                (f64::NAN, f64::NAN, f64::NAN)
            }
        };

        let data = || Data {
            x: cols.clone(),
            y: vec![0.0; m],
            w: None,
            p0: Some(x0s.clone()),
        };
        let opts = FitOptions {
            budget_ms: 5000.0,
            ..Default::default()
        };
        let probe = model.fit(data(), &opts).unwrap();
        let reps = if probe.time_ms > 100.0 { 7 } else { 15 };
        let mut times = Vec::new();
        let mut last = probe.clone();
        for _ in 0..reps {
            let t0 = Instant::now();
            last = model.fit(data(), &opts).unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let med = median(times);
        let fmt_pr = |o: Option<f64>| match o {
            Some(v) => format!("{v:.3e}"),
            None => "n/a".into(),
        };
        // Pivot/cond audit is the LmFactor gate only on the Full route; on
        // Separable routes LmFactor sees the reduced (tall) Jacobian instead.
        let (pr0d, pr10d, gate_s) = if route == "Full" {
            (pr0, pr10, gate0.to_string())
        } else {
            (None, None, "n/a-red".to_string())
        };
        println!(
            "{:<38} m={} p={} lin={} nonlin={} route={:<9} lm_target={}x{} sq={} \
             pivot@x0={} gate={} cond={:.2e} pivot@10x0={} | med {:8.3} ms {} loss {:.3e} steps {} nfev {} \
             | @x0 fj {:.2}us svd_fac {:.2}us norm_fac {:.2}us (fac-share-of-fj+svd {:.1}%)",
            c.name,
            m,
            p,
            lin.len(),
            nonlin.len(),
            route,
            m,
            target_cols,
            square_target,
            fmt_pr(pr0d),
            gate_s,
            cond0,
            fmt_pr(pr10d),
            med,
            last.status,
            last.loss,
            last.steps,
            last.nfev,
            t_fj_us,
            t_svd_us,
            t_norm_us,
            100.0 * t_svd_us / (t_fj_us + t_svd_us).max(1e-9),
        );
    }
}

fn main() {
    let mode = if cfg!(feature = "sqnorm") {
        "sqnorm (square-normal prototype ON)"
    } else {
        "exact (default build)"
    };
    println!("== mghbench mode: {mode} ==");
    println!("(run twice, with and without --features sqnorm, and A/B the PART 2 medians)");
    if std::env::var_os("MGHBENCH_NO_KERNEL").is_none() {
        kernel_table();
    }
    let scale: f64 = std::env::var("MGHBENCH_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    fit_table(scale);
    println!(
        "\nCeiling arithmetic (per case): fit-level speedup <= \
         1 / (1 - factor_share * (1 - 1/kernel_factor_speedup)), \
         factor_share from the @x0 fj+factor split, kernel speedup from PART 1 \
         at the case's n. A 2x fit needs factor_share >= ~50-70% at these n."
    );
}
