//! Diagnostic for the lin-init false accept on sin_mixture p=32.
//!
//! Recomputes, through the real `Problem` tapes, exactly what the
//! black-box probe in `src/lininit.rs` sees: f(0), J(0), f(theta_probe)
//! for the fixed-seed xorshift probe, and the per-link affinity residual
//! `||z_probe - (z0 + A theta_probe)|| / (1 + ||z_probe||)` with
//! `A[:,j] = J[:,j] / g'(z0)` row-wise, for links
//! identity/tanh/sin/exp/sigmoid (same clamps/inverses as lininit).
//! Also prints the root op of the compiled `f` program (the output
//! register) so the structural shape is on record.
//!
//! No fit is run; the probe quantities are independent of `y` (only the
//! model and `x` matter), so `y = 0` is used throughout.

use nalgebra::DMatrix;
use symbfitrs::expr::Compiled;
use symbfitrs::problem::Problem;
use symbfitrs::tape::{Op, Program};
use symbfitrs::compile;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Link {
    Identity,
    Tanh,
    Sin,
    Exp,
    Sigmoid,
}

fn invert(link: Link, v: f64) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    let z = match link {
        Link::Identity => v,
        Link::Tanh => v.clamp(-0.999, 0.999).atanh(),
        Link::Sin => v.clamp(-1.0, 1.0).asin(),
        Link::Exp => {
            if v <= 0.0 {
                return None;
            }
            v.ln()
        }
        Link::Sigmoid => {
            let c = v.clamp(0.001, 0.999);
            (c / (1.0 - c)).ln()
        }
    };
    z.is_finite().then_some(z)
}

fn link_deriv(link: Link, z: f64) -> f64 {
    match link {
        Link::Identity => 1.0,
        Link::Tanh => {
            let t = z.tanh();
            1.0 - t * t
        }
        Link::Sin => z.cos(),
        Link::Exp => z.exp(),
        Link::Sigmoid => {
            let s = 1.0 / (1.0 + (-z).exp());
            s * (1.0 - s)
        }
    }
}

/// f(theta) from residuals with y = 0 and no weights: f = residual + y.
fn eval_f(prob: &mut Problem, theta: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; prob.m];
    prob.residual(theta, &mut out);
    out
}

fn root_desc(prog: &Program) -> String {
    fn desc(prog: &Program, r: u32, depth: usize) -> String {
        let base = format!("reg{r}={:?}", prog.ops[r as usize]);
        if depth == 0 {
            return base;
        }
        match &prog.ops[r as usize] {
            Op::Un(_, a) => format!("{base}[{}]", desc(prog, *a, depth - 1)),
            Op::Bin(_, a, b) => format!("{base}[{}; {}]", desc(prog, *a, depth - 1), desc(prog, *b, depth - 1)),
            _ => base,
        }
    }
    desc(prog, prog.outputs[0][0], 3)
}

fn probe_case(label: &str, model: &Compiled, x: &[f64], p: usize) {
    let m = x.len();
    let y = vec![0.0; m];
    let mut prob = Problem::new(model, vec![x.to_vec()], y, None).unwrap();
    let zero = vec![0.0; p];
    let f0 = eval_f(&mut prob, &zero);
    let mut jac0 = DMatrix::<f64>::zeros(m, p);
    prob.jacobian(&zero, &mut jac0);
    let jnorm: f64 = jac0.iter().map(|v| v * v).sum::<f64>().sqrt();
    let jmax = jac0.iter().fold(0.0f64, |a, &v| a.max(v.abs()));

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    println!("\n== {label} (p={p}, m={m}) ==");
    println!("  root op: {}", root_desc(&model.f));
    #[cfg(feature = "lininit")]
    println!(
        "  structural gate (lininit): {:?}",
        symbfitrs::lininit::structural_gate(&model.f)
    );
    println!(
        "  f(0): norm={:.6e} max={:.6e} | J(0): fro={:.6e} max={:.6e}",
        f0.iter().map(|v| v * v).sum::<f64>().sqrt(),
        f0.iter().fold(0.0f64, |a, &v| a.max(v.abs())),
        jnorm,
        jmax
    );

    // Sequential probes from the same RNG stream (probe 0 is lininit's).
    for trial in 0..3 {
        let theta: Vec<f64> = (0..p).map(|_| 2.0 * rng.unit() - 1.0).collect();
        let fp = eval_f(&mut prob, &theta);
        let fmin = fp.iter().fold(f64::INFINITY, |a, &v| a.min(v));
        let fmax = fp.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v));
        let fnorm: f64 = fp.iter().map(|v| v * v).sum::<f64>().sqrt();
        println!(
            "  probe{trial}: f(probe) norm={fnorm:.6e} min={fmin:.6e} max={fmax:.6e}",
        );
        for link in [Link::Identity, Link::Tanh, Link::Sin, Link::Exp, Link::Sigmoid] {
            let z0: Option<Vec<f64>> = f0.iter().map(|&v| invert(link, v)).collect();
            let zp: Option<Vec<f64>> = fp.iter().map(|&v| invert(link, v)).collect();
            let (Some(z0), Some(zp)) = (z0, zp) else {
                println!("    {link:?}: invert None (domain) -> rejected");
                continue;
            };
            let mut diff_sq = 0.0f64;
            let mut norm_sq = 0.0f64;
            let mut anorm_sq = 0.0f64;
            for i in 0..m {
                let gp = link_deriv(link, z0[i]);
                let pred: f64 = (0..p).map(|j| jac0[(i, j)] / gp * theta[j]).sum::<f64>() + z0[i];
                if gp.is_finite() && gp != 0.0 {
                    for j in 0..p {
                        let a = jac0[(i, j)] / gp;
                        anorm_sq += a * a;
                    }
                }
                let d = zp[i] - pred;
                diff_sq += d * d;
                norm_sq += zp[i] * zp[i];
            }
            let resid = diff_sq.sqrt() / (1.0 + norm_sq.sqrt());
            println!(
                "    {link:?}: affinity resid={resid:.6e} (|A|_F={:.6e}) {}",
                anorm_sq.sqrt(),
                if resid < 1e-10 { "<-- PASSES 1e-10" } else { "" }
            );
        }
    }
    // Candidate via the library entry point (feature lininit only).
    #[cfg(feature = "lininit")]
    {
        let cand = symbfitrs::lininit::linearised_start(&mut prob, &vec![0.0; m], None);
        println!("  linearised_start(y=0) -> {cand:?}");
    }
}

fn main() {
    let p = 32usize;
    let m = 128usize;
    let x = linspace(m, 0.0, 1.0);
    let pi = std::f64::consts::PI;

    // sin_mixture, suite layout [a0..a15, b0..b15] (params fixed by name).
    {
        let names: Vec<String> = (0..16)
            .map(|k| format!("a{k}"))
            .chain((0..16).map(|k| format!("b{k}")))
            .collect();
        let terms: Vec<String> = (0..16).map(|k| format!("a{k}*sin(b{k}*x)")).collect();
        let model = compile(&terms.join("+"), &["x".to_string()], Some(&names)).unwrap();
        probe_case("sin_mixture p32 (suite shape)", &model, &x, p);
    }
    // coupled_tanh, suite shape.
    {
        let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
        let terms: Vec<String> = (0..p)
            .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
            .collect();
        let expr = format!("tanh(({}) / {:.17e})", terms.join("+"), (p as f64).sqrt());
        let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
        probe_case("coupled_tanh p32 (suite shape)", &model, &x, p);
    }
    // coupled sigmoid: 1/(1+exp(-inner)).
    {
        let names: Vec<String> = (0..p).map(|k| format!("t{k}")).collect();
        let terms: Vec<String> = (0..p)
            .map(|k| format!("t{k}*cos({:.17e}*x)", k as f64 * pi))
            .collect();
        let inner = format!("({}) / {:.17e}", terms.join("+"), (p as f64).sqrt());
        let expr = format!("1/(1+exp(-{inner}))");
        let model = compile(&expr, &["x".to_string()], Some(&names)).unwrap();
        probe_case("coupled_sigmoid p32 (lininit-test shape)", &model, &x, p);
    }
}
