//! Multi-variable A/B for the in-driver black-box linearisation start
//! (`lin-init` feature, `FitOptions.linear_init`) after lifting the
//! single-variable gate in `src/driver.rs` (`data.x.len() == 1` removed;
//! the `p >= LIN_INIT_MIN_P` (16) gate and the loss guard are unchanged).
//! The probe itself (`src/lininit.rs`) only ever called
//! `Problem::residual/jacobian` on the bound problem, which binds every
//! data column, so no probe change was needed.
//!
//! SECTION A — models exactly as authored (protocol below):
//! * power_product  `a*x**b*y**c*z**d`            (shapes.py, p=4)
//! * ridge          `a*tanh(b*x+c*y-d*z+e)+f`      (shapes.py, p=6)
//! * interaction    `a*exp(-b*x*y)+c*sin(d*y*z)`   (shapes.py, p=4)
//! * gate_multi     `a*x+b*y+c*tanh(k*z)`          (gate/workload.py:92-106, p=4)
//! All four have p < 16, so with the unchanged p-gate the probe never
//! runs there: base/lin must be trajectory-identical (the receipt that
//! the p-gate still binds), whatever the variable count.
//!
//! SECTION B — scaled p>=16 multivariate analogues (NOT panel cases;
//! constructed so the lifted gate actually admits the probe):
//! * mv_tanh32     `tanh(sum_k t_k phi_k(x,y,z)/sqrt(32))`, phi_k =
//!   cos(w_k . (x,y,z) + ph_k), w/ph fixed pseudo-random constants:
//!   pure tanh-link-affine multivariate coupled_tanh analogue of ridge.
//! * mv_affine32   same design, identity link (affine model).
//! * mv_powexp20   `exp(sum_k t_k psi_k(x,y,z)/sqrt(20))`, psi = static
//!   log/monomial/trig features of (x,y,z): exp-link power-product
//!   analogue without an outer amplitude parameter (an outer `a*`
//!   would put log(a) in the link space, non-affine, and f(0)=0).
//! * mv_inter16    sum of 4 exp + 4 sin interaction terms, p=16:
//!   deliberately not link-affine; affinity must reject every link
//!   (identical-trajectory receipt) at probe-overhead cost only.
//!
//! SECTION C — coupled_tanh sanity (single variable, p=32, the known
//! lin-init winner class): same generator/protocol as `lininit.rs`
//! (m=128, truth/far U[-1.5,1.5], seeds 201..=210, far starts only),
//! confirming the p>=16 single-var path is unchanged by the lift.
//!
//! Protocol (A/B): m=128, 10 seeds/family, near = truth*U[0.95,1.05]
//! and far = truth*U[0.4,1.6] per element (shapes.py:41-44; section C
//! far = independent U[-1.5,1.5] draw as in lininit.rs), budgets 5/25
//! ms, reps/seed from env MULTIVLIN_REPS (default 7; per-seed record =
//! median-wall rep). xorshift RNG, fixed seeds; numpy streams differ
//! from the Python suites, distributions/draw order match them.
//! Gate: loss <= 1e-16 AND orbit-aware max|dtheta| <= 1e-4 (ridge:
//! global sign flip; interaction: (c,d) sign flip; all else ordered).
//! 2x criterion per cell (family x start x budget): lin success-median
//! wall <= 0.5 * base success-median wall (both medians over >=3 gate
//! successes) with lin gate count >= base gate count.
//! Build with `--features lininit` (enables `symbfitrs/lin-init`).
#![allow(dead_code)]

use std::time::Instant;

use symbfitrs::{compile, Data, FitOptions, Model};

// --------------------------------------------------------------------- RNG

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

fn seed_for(fam: u64, seed_idx: u64) -> u64 {
    (9000 + fam * 100 + seed_idx)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x2545_F491_4F6C_DD1D)
        | 1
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
    a.iter()
        .zip(b)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f64, f64::max)
}

/// Orbit-aware parameter error (min over equivalent truths).
fn param_err(family: &str, est: &[f64], truth: &[f64]) -> f64 {
    if est.iter().any(|v| !v.is_finite()) || est.len() != truth.len() {
        return f64::INFINITY;
    }
    let mut cands: Vec<Vec<f64>> = vec![truth.to_vec()];
    match family {
        // ridge a*tanh(bx+cy-dz+e)+f ~ (-a,-b,-c,-d,-e,f) (tanh odd)
        "ridge" => cands.push(vec![
            -truth[0], -truth[1], -truth[2], -truth[3], -truth[4], truth[5],
        ]),
        // interaction a*exp(-bxy)+c*sin(dyz) ~ (a,b,-c,-d) (sin odd)
        "interaction" => cands.push(vec![truth[0], truth[1], -truth[2], -truth[3]]),
        _ => {}
    }
    cands
        .iter()
        .map(|c| max_dtheta(est, c))
        .fold(f64::INFINITY, f64::min)
}

// ------------------------------------------------------------------- cases

#[derive(Clone, Copy, PartialEq)]
enum StartKind {
    Near,
    Far,
}
impl StartKind {
    fn label(&self) -> &'static str {
        match self {
            StartKind::Near => "near",
            StartKind::Far => "far",
        }
    }
}

struct Case {
    cols: Vec<Vec<f64>>,
    y: Vec<f64>,
    truth: Vec<f64>,
    near: Vec<f64>,
    far: Vec<f64>,
}

struct Family {
    name: &'static str,
    section: char,
    note: &'static str,
    model: Model,
    cases: Vec<Case>,
}

const M: usize = 128;

fn xyz_cols(rng: &mut Rng, lo: f64, hi: f64) -> Vec<Vec<f64>> {
    // rng.uniform(lo,hi,(128,3)) row-major, then column split (shapes.py).
    let mut cols = vec![vec![0.0; M]; 3];
    for i in 0..M {
        for j in 0..3 {
            cols[j][i] = rng.range(lo, hi);
        }
    }
    cols
}

fn starts(rng: &mut Rng, truth: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let near: Vec<f64> = truth.iter().map(|&t| t * rng.range(0.95, 1.05)).collect();
    let far: Vec<f64> = truth.iter().map(|&t| t * rng.range(0.4, 1.6)).collect();
    (near, far)
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| ((b'a' + i as u8) as char).to_string()).collect()
}

fn build_as_authored() -> Vec<Family> {
    let mut out = Vec::new();

    // power_product: a*x^b*y^c*z^d, centre (2,0.5,1.3,0.8)
    {
        let model = compile(
            "a*x**b*y**c*z**d",
            &["x".into(), "y".into(), "z".into()],
            Some(&names(4)),
        )
        .unwrap();
        let centre = [2.0, 0.5, 1.3, 0.8];
        let cases = (0..10u64)
            .map(|s| {
                let mut rng = Rng(seed_for(0, s));
                let cols = xyz_cols(&mut rng, 0.01, 1.0);
                let truth: Vec<f64> = centre.iter().map(|&c| c * rng.range(0.8, 1.2)).collect();
                let (near, far) = starts(&mut rng, &truth);
                let y: Vec<f64> = (0..M)
                    .map(|i| {
                        truth[0]
                            * cols[0][i].powf(truth[1])
                            * cols[1][i].powf(truth[2])
                            * cols[2][i].powf(truth[3])
                    })
                    .collect();
                Case { cols, y, truth, near, far }
            })
            .collect();
        out.push(Family {
            name: "power_product",
            section: 'A',
            note: "shapes.py as authored, p=4 (<16: probe gated off)",
            model,
            cases,
        });
    }

    // ridge: a*tanh(b*x+c*y-d*z+e)+f, centre (2,1.3,2,3,0.2,0.1)
    {
        let model = compile(
            "a*tanh(b*x+c*y-d*z+e)+f",
            &["x".into(), "y".into(), "z".into()],
            Some(&names(6)),
        )
        .unwrap();
        let centre = [2.0, 1.3, 2.0, 3.0, 0.2, 0.1];
        let cases = (0..10u64)
            .map(|s| {
                let mut rng = Rng(seed_for(1, s));
                let cols = xyz_cols(&mut rng, 0.01, 1.0);
                let truth: Vec<f64> = centre.iter().map(|&c| c * rng.range(0.8, 1.2)).collect();
                let (near, far) = starts(&mut rng, &truth);
                let y: Vec<f64> = (0..M)
                    .map(|i| {
                        truth[0]
                            * (truth[1] * cols[0][i] + truth[2] * cols[1][i]
                                - truth[3] * cols[2][i]
                                + truth[4])
                            .tanh()
                            + truth[5]
                    })
                    .collect();
                Case { cols, y, truth, near, far }
            })
            .collect();
        out.push(Family {
            name: "ridge",
            section: 'A',
            note: "shapes.py as authored, p=6 (<16: probe gated off); outer a,f break link-affinity anyway",
            model,
            cases,
        });
    }

    // interaction: a*exp(-b*x*y)+c*sin(d*y*z), centre (2,2,1,4)
    {
        let model = compile(
            "a*exp(-b*x*y)+c*sin(d*y*z)",
            &["x".into(), "y".into(), "z".into()],
            Some(&names(4)),
        )
        .unwrap();
        let centre = [2.0, 2.0, 1.0, 4.0];
        let cases = (0..10u64)
            .map(|s| {
                let mut rng = Rng(seed_for(2, s));
                let cols = xyz_cols(&mut rng, 0.01, 1.0);
                let truth: Vec<f64> = centre.iter().map(|&c| c * rng.range(0.8, 1.2)).collect();
                let (near, far) = starts(&mut rng, &truth);
                let y: Vec<f64> = (0..M)
                    .map(|i| {
                        truth[0] * (-truth[1] * cols[0][i] * cols[1][i]).exp()
                            + truth[2] * (truth[3] * cols[1][i] * cols[2][i]).sin()
                    })
                    .collect();
                Case { cols, y, truth, near, far }
            })
            .collect();
        out.push(Family {
            name: "interaction",
            section: 'A',
            note: "shapes.py as authored, p=4 (<16: probe gated off); sum of exp+sin, not link-affine",
            model,
            cases,
        });
    }

    // gate multivariate (workload.py:92-106): a*x+b*y+c*tanh(k*z),
    // x cols U[-1,1], a,b,c,k ~ U[0.3,1.7]. Starts use this bin's
    // near/far multiplicative protocol (workload's fixed pattern is
    // near-like only).
    {
        let model = compile(
            "a*x+b*y+c*tanh(k*z)",
            &["x".into(), "y".into(), "z".into()],
            Some(&["a".into(), "b".into(), "c".into(), "k".into()]),
        )
        .unwrap();
        let cases = (0..10u64)
            .map(|s| {
                let mut rng = Rng(seed_for(3, s));
                let cols = xyz_cols(&mut rng, -1.0, 1.0);
                let truth: Vec<f64> = (0..4).map(|_| rng.range(0.3, 1.7)).collect();
                let (near, far) = starts(&mut rng, &truth);
                let y: Vec<f64> = (0..M)
                    .map(|i| {
                        truth[0] * cols[0][i] + truth[1] * cols[1][i]
                            + truth[2] * (truth[3] * cols[2][i]).tanh()
                    })
                    .collect();
                Case { cols, y, truth, near, far }
            })
            .collect();
        out.push(Family {
            name: "gate_multi",
            section: 'A',
            note: "workload.py:92-106 as authored, p=4 (<16: probe gated off); additive, not link-affine",
            model,
            cases,
        });
    }

    out
}

/// Fixed projection design for mv_tanh32/mv_affine32: (wx,wy,wz,ph) per k.
fn proj_design(p: usize) -> Vec<(f64, f64, f64, f64)> {
    let mut rng = Rng(0x5EED_1234_5678_9ABC);
    (0..p)
        .map(|_| {
            (
                rng.range(-3.0, 3.0),
                rng.range(-3.0, 3.0),
                rng.range(-3.0, 3.0),
                rng.range(0.0, std::f64::consts::PI),
            )
        })
        .collect()
}

fn proj_phi(spec: &(f64, f64, f64, f64), x: f64, y: f64, z: f64) -> f64 {
    (spec.0 * x + spec.1 * y + spec.2 * z + spec.3).cos()
}

fn proj_terms(_p: usize, design: &[(f64, f64, f64, f64)]) -> String {
    design
        .iter()
        .enumerate()
        .map(|(k, s)| {
            format!(
                "t{k}*cos({:.17e}*x{:+.17e}*y{:+.17e}*z{:+.17e})",
                s.0, s.1, s.2, s.3
            )
        })
        .collect::<Vec<_>>()
        .join("+")
}

fn t_names(p: usize) -> Vec<String> {
    (0..p).map(|k| format!("t{k}")).collect()
}

fn build_scaled() -> Vec<Family> {
    let mut out = Vec::new();
    let p = 32usize;
    let design = proj_design(p);
    let sqrtp = (p as f64).sqrt();
    let vars = vec!["x".to_string(), "y".to_string(), "z".to_string()];

    for (fam_idx, (name, tanh_link, note)) in [
        (
            "mv_tanh32",
            true,
            "scaled ridge analogue: pure tanh(sum t_k phi_k/sqrt(p)), p=32, no outer a,f",
        ),
        (
            "mv_affine32",
            false,
            "scaled gate-linear analogue: affine sum t_k phi_k/sqrt(p), p=32, identity link",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let inner = proj_terms(p, &design);
        let expr = if tanh_link {
            format!("tanh(({inner})/{sqrtp:.17e})")
        } else {
            format!("({inner})/{sqrtp:.17e}")
        };
        let model = compile(&expr, &vars, Some(&t_names(p))).unwrap();
        let cases = (0..10u64)
            .map(|s| {
                let mut rng = Rng(seed_for(10 + fam_idx as u64, s));
                let cols = xyz_cols(&mut rng, -1.0, 1.0);
                let truth: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
                let (near, far) = starts(&mut rng, &truth);
                let y: Vec<f64> = (0..M)
                    .map(|i| {
                        let z: f64 = (0..p)
                            .map(|k| {
                                truth[k] * proj_phi(&design[k], cols[0][i], cols[1][i], cols[2][i])
                            })
                            .sum::<f64>()
                            / sqrtp;
                        if tanh_link { z.tanh() } else { z }
                    })
                    .collect();
                Case { cols, y, truth, near, far }
            })
            .collect();
        out.push(Family { name, section: 'B', note, model, cases });
    }

    // mv_powexp20: exp(sum_k t_k psi_k / sqrt(20)); psi fragments and
    // evaluator are parallel arrays (index-aligned, see header).
    {
        let p = 20usize;
        let sqrtp = (p as f64).sqrt();
        let frags: [&str; 20] = [
            "log(x)", "log(y)", "log(z)",
            "log(x)*log(y)", "log(y)*log(z)", "log(z)*log(x)",
            "log(x)*log(x)", "log(y)*log(y)", "log(z)*log(z)",
            "x*y", "y*z", "z*x", "x*y*z",
            "x*x", "y*y", "z*z", "x", "y", "z", "sin(3.141592653589793*x)",
        ];
        let psi = |k: usize, x: f64, y: f64, z: f64| -> f64 {
            match k {
                0 => x.ln(),
                1 => y.ln(),
                2 => z.ln(),
                3 => x.ln() * y.ln(),
                4 => y.ln() * z.ln(),
                5 => z.ln() * x.ln(),
                6 => x.ln() * x.ln(),
                7 => y.ln() * y.ln(),
                8 => z.ln() * z.ln(),
                9 => x * y,
                10 => y * z,
                11 => z * x,
                12 => x * y * z,
                13 => x * x,
                14 => y * y,
                15 => z * z,
                16 => x,
                17 => y,
                18 => z,
                _ => (std::f64::consts::PI * x).sin(),
            }
        };
        let terms: Vec<String> = (0..p).map(|k| format!("t{k}*{}", frags[k])).collect();
        let expr = format!("exp(({}) / {sqrtp:.17e})", terms.join("+"));
        let model = compile(&expr, &vars, Some(&t_names(p))).unwrap();
        let cases = (0..10u64)
            .map(|s| {
                let mut rng = Rng(seed_for(20, s));
                let cols = xyz_cols(&mut rng, 0.01, 1.0);
                let truth: Vec<f64> = (0..p).map(|_| rng.range(-1.0, 1.0)).collect();
                let (near, far) = starts(&mut rng, &truth);
                let y: Vec<f64> = (0..M)
                    .map(|i| {
                        let z: f64 = (0..p)
                            .map(|k| truth[k] * psi(k, cols[0][i], cols[1][i], cols[2][i]))
                            .sum::<f64>()
                            / sqrtp;
                        z.exp()
                    })
                    .collect();
                Case { cols, y, truth, near, far }
            })
            .collect();
        out.push(Family {
            name: "mv_powexp20",
            section: 'B',
            note: "scaled power analogue: exp(affine in log/monomial features), p=20, exp link",
            model,
            cases,
        });
    }

    // mv_inter16: sum of exp/sin interaction terms, p=16, not link-affine.
    {
        let expr = "a0*exp(-b0*x*y)+a1*exp(-b1*y*z)+a2*exp(-b2*z*x)+a3*exp(-b3*x*y*z)\
                    +c0*sin(d0*x*y)+c1*sin(d1*y*z)+c2*sin(d2*z*x)+c3*sin(d3*x*y*z)";
        let pnames: Vec<String> = [
            "a0", "b0", "a1", "b1", "a2", "b2", "a3", "b3", "c0", "d0", "c1", "d1", "c2", "d2",
            "c3", "d3",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let model = compile(expr, &vars, Some(&pnames)).unwrap();
        let cases = (0..10u64)
            .map(|s| {
                let mut rng = Rng(seed_for(21, s));
                let cols = xyz_cols(&mut rng, 0.01, 1.0);
                // amps a_i,c_i in [0,1] slots 0,2,4,6,8,10,12,14; rates in [0.5,2.5]
                let truth: Vec<f64> = (0..16)
                    .map(|k| {
                        if k % 2 == 0 {
                            rng.range(0.5, 1.5)
                        } else {
                            rng.range(0.5, 2.5)
                        }
                    })
                    .collect();
                let (near, far) = starts(&mut rng, &truth);
                let y: Vec<f64> = (0..M)
                    .map(|i| {
                        let (x, yy, z) = (cols[0][i], cols[1][i], cols[2][i]);
                        truth[0] * (-truth[1] * x * yy).exp()
                            + truth[2] * (-truth[3] * yy * z).exp()
                            + truth[4] * (-truth[5] * z * x).exp()
                            + truth[6] * (-truth[7] * x * yy * z).exp()
                            + truth[8] * (truth[9] * x * yy).sin()
                            + truth[10] * (truth[11] * yy * z).sin()
                            + truth[12] * (truth[13] * z * x).sin()
                            + truth[14] * (truth[15] * x * yy * z).sin()
                    })
                    .collect();
                Case { cols, y, truth, near, far }
            })
            .collect();
        out.push(Family {
            name: "mv_inter16",
            section: 'B',
            note: "scaled interaction: 4 exp + 4 sin terms, p=16, NOT link-affine (rejection test)",
            model,
            cases,
        });
    }

    out
}

fn build_coupled_sanity() -> Family {
    // lininit.rs coupled_tanh, p=32: m=max(64,4p)=128, truth then far
    // both U[-1.5,1.5] from Rng(seed), seeds 201..=210.
    let p = 32usize;
    let m = 64usize.max(4 * p);
    let pi = std::f64::consts::PI;
    let names = t_names(p);
    let terms: Vec<String> = (0..p)
        .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
        .collect();
    let expr = format!("tanh(({}) / {:.17e})", terms.join("+"), (p as f64).sqrt());
    let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
    let sqrtp = (p as f64).sqrt();
    let cases = (201..=210u64)
        .map(|seed| {
            let x: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
            let mut rng = Rng(seed);
            let truth: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
            let far: Vec<f64> = (0..p).map(|_| rng.range(-1.5, 1.5)).collect();
            let y: Vec<f64> = x
                .iter()
                .map(|&xi| {
                    let z: f64 = (0..p)
                        .map(|k| truth[k] * (pi * k as f64 * xi).cos() / sqrtp)
                        .sum();
                    z.tanh()
                })
                .collect();
            Case { cols: vec![x], y, truth, near: far.clone(), far }
        })
        .collect();
    Family {
        name: "coupled_tanh32",
        section: 'C',
        note: "single-var sanity, p=32, lininit.rs protocol (seeds 201..210, far only)",
        model,
        cases,
    }
}

// ----------------------------------------------------------------- fitting

#[derive(Clone)]
struct Rec {
    wall_ms: f64,
    steps: usize,
    nfev: usize,
    loss: f64,
    perr: f64,
    gate: bool,
    status: String,
    params: Vec<f64>,
}

#[derive(Clone)]
struct Cell {
    label: String,
    recs: Vec<Rec>,
}

impl Cell {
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
    fn status_counts(&self) -> String {
        let mut names: Vec<&str> = self.recs.iter().map(|r| r.status.as_str()).collect();
        names.sort();
        names.dedup();
        names
            .iter()
            .map(|n| format!("{n}x{}", self.recs.iter().filter(|r| r.status == *n).count()))
            .collect::<Vec<_>>()
            .join(",")
    }
    fn print(&self, budget: f64) {
        println!(
            "  B={budget:>4.0}ms {:<6} medwall {:9.3} medsteps {:>6.0} mednfev {:>6.0} medloss {:10.2e} medperr {:8.1e} gate {}/{} [{}]",
            self.label,
            self.med_wall(),
            median(&self.recs.iter().map(|r| r.steps as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.nfev as f64).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.loss).collect::<Vec<_>>()),
            median(&self.recs.iter().map(|r| r.perr).collect::<Vec<_>>()),
            self.succ(),
            self.recs.len(),
            self.status_counts()
        );
    }
}

fn run_cell(
    fam: &Family,
    start_kind: StartKind,
    budget_ms: f64,
    reps: usize,
    linear_init: bool,
) -> Cell {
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
    let mut recs = Vec::new();
    for case in &fam.cases {
        let start = match start_kind {
            StartKind::Near => &case.near,
            StartKind::Far => &case.far,
        };
        let mut timed: Vec<(f64, symbfitrs::FitResult)> = Vec::new();
        for _ in 0..reps {
            let data = Data {
                x: case.cols.clone(),
                y: case.y.clone(),
                w: None,
                p0: Some(start.clone()),
            };
            let t0 = Instant::now();
            let r = fam.model.fit(data, &opts).unwrap();
            timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
        }
        let walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
        let med = median(&walls);
        let idx = timed.iter().position(|t| t.0 == med).unwrap_or(timed.len() / 2);
        let (wall, r) = timed[idx].clone();
        let perr = param_err(fam.name, &r.params, &case.truth);
        recs.push(Rec {
            wall_ms: wall,
            steps: r.steps,
            nfev: r.nfev,
            loss: r.loss,
            perr,
            gate: r.loss <= 1e-16 && perr <= 1e-4,
            status: r.status.to_string(),
            params: r.params,
        });
    }
    Cell {
        label: if linear_init { "lin" } else { "base" }.to_string(),
        recs,
    }
}

fn speedup_str(base: &Cell, lin: &Cell) -> String {
    match (base.med_wall_succ(), lin.med_wall_succ()) {
        (Some(b), Some(l)) => format!(
            "{:.2}x succ-median (base {:.3} ms n={} vs lin {:.3} ms n={}){}",
            b / l,
            b,
            base.succ(),
            l,
            lin.succ(),
            if b / l >= 2.0 && lin.succ() >= base.succ() {
                " [2x]"
            } else {
                ""
            }
        ),
        _ => format!(
            "n/a succ-median (medwall ratio {:.2}x; gate base {}/{} vs lin {}/{})",
            base.med_wall() / lin.med_wall().max(1e-12),
            base.succ(),
            base.recs.len(),
            lin.succ(),
            lin.recs.len()
        ),
    }
}

fn identical_count(base: &Cell, lin: &Cell) -> usize {
    base.recs
        .iter()
        .zip(&lin.recs)
        .filter(|(b, l)| {
            b.steps == l.steps && b.nfev == l.nfev && max_dtheta(&b.params, &l.params) < 1e-12
        })
        .count()
}

fn differing_indices(base: &Cell, lin: &Cell) -> Vec<usize> {
    base.recs
        .iter()
        .zip(&lin.recs)
        .enumerate()
        .filter(|(_, (b, l))| {
            !(b.steps == l.steps && b.nfev == l.nfev && max_dtheta(&b.params, &l.params) < 1e-12)
        })
        .map(|(i, _)| i)
        .collect()
}

/// Direct probe diagnostic (bypasses the driver p-gate): does any link
/// pass the affinity check on this family's cases, and would the
/// driver's loss guard (replicated against the far start) accept the
/// resulting candidate? Distinguishes affinity rejection from
/// guard rejection, which fit trajectories alone cannot.
#[cfg(feature = "lininit")]
fn probe_diag(fam: &Family) {
    use symbfitrs::problem::Problem;
    let mut some = 0usize;
    let mut guard_accept = 0usize;
    let mut cand_errs: Vec<f64> = Vec::new();
    let mut cand_losses: Vec<f64> = Vec::new();
    for case in &fam.cases {
        let mut prob = Problem::new(&fam.model, case.cols.clone(), case.y.clone(), None).unwrap();
        if let Some(cand) = symbfitrs::lininit::linearised_start(&mut prob, &case.y, None) {
            some += 1;
            cand_errs.push(param_err(fam.name, &cand, &case.truth));
            let mut buf = vec![0.0; prob.m];
            let sse_c = prob.residual(&cand, &mut buf);
            let lc = prob.loss(sse_c);
            let sse_p = prob.residual(&case.far, &mut buf);
            let lp = prob.loss(sse_p);
            cand_losses.push(lc);
            if cand.iter().all(|v| v.is_finite()) && lc.is_finite() && lc < lp {
                guard_accept += 1;
            }
        }
    }
    println!(
        "  probe-diag {:<16} affinity-pass (Some) {}/{}  guard-would-accept(vs far) {}  cand orbit-err med {}  cand loss med {}",
        fam.name,
        some,
        fam.cases.len(),
        guard_accept,
        match cand_errs.is_empty() {
            true => "n/a".to_string(),
            false => format!("{:.2e}", median(&cand_errs)),
        },
        match cand_losses.is_empty() {
            true => "n/a".to_string(),
            false => format!("{:.2e}", median(&cand_losses)),
        }
    );
}

struct Summary {
    section: char,
    family: &'static str,
    start: &'static str,
    budget: f64,
    ratio: Option<f64>,
    base_wall: Option<f64>,
    lin_wall: Option<f64>,
    base_gate: usize,
    lin_gate: usize,
    identical: usize,
    n: usize,
}

fn run_family(fam: &Family, starts: &[StartKind], reps: usize, summary: &mut Vec<Summary>) {
    println!(
        "== [{}] {} (p={}, {}) ==",
        fam.section,
        fam.name,
        fam.cases[0].truth.len(),
        fam.note
    );
    for &sk in starts {
        for &budget in &[5.0f64, 25.0] {
            let base = run_cell(fam, sk, budget, reps, false);
            let lin = run_cell(fam, sk, budget, reps, true);
            println!("  -- {} start --", sk.label());
            base.print(budget);
            lin.print(budget);
            let id = identical_count(&base, &lin);
            let diff = differing_indices(&base, &lin);
            println!(
                "  -> {} | identical trajectories {}/{} seeds{}",
                speedup_str(&base, &lin),
                id,
                base.recs.len(),
                if diff.is_empty() {
                    String::new()
                } else {
                    format!(" (differing seed idx {:?})", diff)
                }
            );
            let (bw, lw) = (base.med_wall_succ(), lin.med_wall_succ());
            summary.push(Summary {
                section: fam.section,
                family: fam.name,
                start: sk.label(),
                budget,
                ratio: bw.zip(lw).map(|(b, l)| b / l),
                base_wall: bw,
                lin_wall: lw,
                base_gate: base.succ(),
                lin_gate: lin.succ(),
                identical: id,
                n: base.recs.len(),
            });
        }
    }
    println!();
}

#[cfg(not(feature = "lininit"))]
fn main() {
    println!("multivlin bin needs --features lininit (symbfitrs/lin-init)");
}

#[cfg(feature = "lininit")]
fn main() {
    let reps: usize = std::env::var("MULTIVLIN_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    println!("multivlin: lin-init variable-count lift A/B (default vs linear_init).");
    println!("m=128, 10 seeds/family, {reps} reps/seed (record = median-wall rep), budgets 5/25 ms, near/far starts.");
    println!("gate: loss<=1e-16 AND orbit-aware max|dtheta|<=1e-4. 2x criterion: see header.\n");

    let mut summary: Vec<Summary> = Vec::new();
    let authored = build_as_authored();
    let scaled = build_scaled();
    #[cfg(feature = "lininit")]
    {
        println!("== probe diagnostic (direct linearised_start call, driver p-gate bypassed) ==");
        for fam in authored.iter().chain(scaled.iter()) {
            probe_diag(fam);
        }
        println!();
    }
    for fam in &authored {
        run_family(fam, &[StartKind::Near, StartKind::Far], reps, &mut summary);
    }
    for fam in &scaled {
        run_family(fam, &[StartKind::Near, StartKind::Far], reps, &mut summary);
    }
    run_family(&build_coupled_sanity(), &[StartKind::Far], reps, &mut summary);

    println!("== SUMMARY (per cell: family start budget | succ-median walls base->lin (ms) | ratio | gate base->lin | identical) ==");
    for s in &summary {
        let fmt = |v: Option<f64>| match v {
            Some(x) => format!("{x:.3}"),
            None => "n/a".to_string(),
        };
        let ratio = match s.ratio {
            Some(r) => format!("{r:.2}x{}", if r >= 2.0 && s.lin_gate >= s.base_gate { " [2x]" } else { "" }),
            None => "n/a".to_string(),
        };
        println!(
            "[{}] {:<16} {:<4} B={:>2.0}ms  {} -> {}  {}  gate {}/{} -> {}/{}  identical {}/{}",
            s.section,
            s.family,
            s.start,
            s.budget,
            fmt(s.base_wall),
            fmt(s.lin_wall),
            ratio,
            s.base_gate,
            s.n,
            s.lin_gate,
            s.n,
            s.identical,
            s.n
        );
    }
    println!("Done.");
}
