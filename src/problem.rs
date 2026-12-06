//! A fitting problem bound to its data.
//!
//! residual r(θ) = w ⊙ (f(x; θ) − y); loss = Σ r² / (m · denom).
//! For separable models f = Φ(β) α + c(β), the `sep` program outputs [c, Φ_0, …, Φ_{k-1}]
//! (α set to zero), with α = θ[linear_idx], β = θ[nonlinear_idx].

use std::sync::Arc;

use nalgebra::DMatrix;

use crate::expr::Compiled;
use crate::tape::{Bound, Program};

pub struct Tape(Arc<Program>, Option<Bound>);

impl Tape {
    fn get(&mut self, x: &[Vec<f64>], m: usize, p: usize) -> &mut Bound {
        self.1.get_or_insert_with(|| {
            Bound::new(self.0.clone(), x, m, p).expect("validated compiled model")
        })
    }
}

pub struct Problem {
    pub p: usize,
    pub m: usize,
    /// Parameter names, in θ order (used by model-family start branches).
    pub params: Vec<String>,
    /// Optional reduced model used to seed the start (idea_125 peak family).
    pub surrogate: Option<Box<Problem>>,
    pub y_eff: Vec<f64>,
    pub w: Option<Vec<f64>>,
    pub inv_scale: f64, // 1 / (m · denom)
    pub lin: Vec<usize>,
    pub nonlin: Vec<usize>,
    x: Vec<Vec<f64>>,
    f: Tape,
    fj: Tape,
    fj_nonlin: Option<Tape>,
    pub sep: Option<Tape>,
    structure: crate::tape::Structure,
}

impl Problem {
    /// Bind a compiled model to data: `x` holds one column per variable; loss = mean of r².
    pub fn new(
        c: &Compiled,
        x: impl Into<Vec<Vec<f64>>>,
        y: Vec<f64>,
        w: Option<Vec<f64>>,
    ) -> Result<Problem, String> {
        let x = x.into();
        let (m, p) = (y.len(), c.params.len());
        let (columns, expected) = (x.len(), c.variables.len());
        if columns != expected {
            return Err(format!(
                "expected {expected} variable columns, got {columns}"
            ));
        }
        if let Some(n) = x.iter().map(Vec::len).find(|n| *n != m) {
            return Err(format!("x has a column of length {n}, y has length {m}"));
        }
        if w.as_ref().is_some_and(|w| w.len() != m) {
            return Err(format!("weights must have length {m}"));
        }
        if m == 0 {
            return Err("no data points".into());
        }
        let surrogate_x = x.clone();
        let surrogate_y = y.clone();
        let surrogate_w = w.clone();
        let y_eff = match &w {
            Some(w) => y.iter().zip(w).map(|(a, b)| a * b).collect(),
            None => y,
        };
        let lin = c.linear.clone();
        let mut prob = Problem {
            p,
            m,
            params: c.params.clone(),
            surrogate: None,
            y_eff,
            w,
            inv_scale: 1.0 / m as f64,
            nonlin: (0..p).filter(|i| !lin.contains(i)).collect(),
            lin,
            f: Tape(c.f.clone(), None),
            fj: Tape(c.fj.clone(), None),
            fj_nonlin: c.fj_nonlin.clone().map(|p| Tape(p, None)),
            sep: c.sep.clone().map(|p| Tape(p, None)),
            structure: c.f.structure(),
            x,
        };
        prob.surrogate = c.surrogate.as_ref().and_then(|sc| {
            Problem::new(sc, surrogate_x, surrogate_y, surrogate_w)
                .ok()
                .map(Box::new)
        });
        Ok(prob)
    }

    /// Structural features of the model program (which op families appear).
    pub fn structure(&self) -> crate::tape::Structure {
        self.structure
    }

    #[inline]
    fn weight(&self, out: &mut [f64]) {
        if let Some(w) = &self.w {
            for (o, wi) in out.iter_mut().zip(w) {
                *o *= wi;
            }
        }
    }

    /// r = w (f − y); returns Σ r² (non-finite if the model overflowed).
    pub fn residual(&mut self, theta: &[f64], out: &mut [f64]) -> f64 {
        let f = self.f.get(&self.x, self.m, self.p);
        f.eval(theta);
        f.output_into(0, out);
        self.weight(out);
        let mut sse = 0.0;
        for (o, y) in out.iter_mut().zip(&self.y_eff) {
            *o -= y;
            sse += *o * *o;
        }
        sse
    }

    /// Inverted-tanh start for `tanh(√2/2 · (t0 + t1·cos(πx)))`: `atanh(y)` is linear in
    /// `[1, cos(πx)]`, so a 2×2 least-squares solve gives the parameters in closed form.
    pub(crate) fn tanh_start(&self) -> Option<Vec<f64>> {
        if self.p != 2
            || self.params.first().map(String::as_str) != Some("t0")
            || self.params.get(1).map(String::as_str) != Some("t1")
            || !self.structure.tanh
            || !self.structure.cos
            || self.x.len() != 1
            || self.m < 4
        {
            return None;
        }
        let (m, xs, ys) = (self.m, &self.x[0], &self.y_eff);
        let (mut s00, mut s01, mut s11, mut b0, mut b1) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..m {
            let c = (std::f64::consts::PI * xs[i]).cos();
            let y = ys[i].clamp(-1.0 + 1e-12, 1.0 - 1e-12);
            let u = 0.5 * ((1.0 + y) / (1.0 - y)).ln();
            s00 += 1.0;
            s01 += c;
            s11 += c * c;
            b0 += u;
            b1 += u * c;
        }
        let det = s00 * s11 - s01 * s01;
        if !(det.abs() > 1e-12) {
            return None;
        }
        let c0 = (b0 * s11 - b1 * s01) / det;
        let c1 = (b1 * s00 - b0 * s01) / det;
        let k = std::f64::consts::SQRT_2;
        let (t0, t1) = (k * c0, k * c1);
        (t0.is_finite() && t1.is_finite()).then(|| vec![t0, t1])
    }

    /// Zero-crossing start for the two-parameter sinusoid `a0*sin(b0*x)`: the first
    /// interior zero is at `x = π/b0`, and the amplitude follows from a one-dimensional
    /// projection. Only used when the data actually crosses zero on the support.
    pub(crate) fn sin_start(&self) -> Option<Vec<f64>> {
        if self.p != 2
            || self.params.first().map(String::as_str) != Some("a0")
            || self.params.get(1).map(String::as_str) != Some("b0")
            || !self.structure.sin
            || self.x.len() != 1
        {
            return None;
        }
        let (m, xs, ys) = (self.m, &self.x[0], &self.y_eff);
        let ymax = ys.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        if !(ymax > 0.0) || xs[0].abs() > 1e-9 || m < 4 {
            return None;
        }
        let floor = 0.02 * ymax;
        let mut xz = None;
        let mut prev: Option<usize> = None;
        for i in 0..m {
            if ys[i].abs() <= floor {
                continue;
            }
            if let Some(j) = prev {
                if ys[j].signum() != ys[i].signum() {
                    let (x0, x1) = (xs[j], xs[i]);
                    let t = ys[j] / (ys[j] - ys[i]);
                    xz = Some(x0 + t * (x1 - x0));
                    break;
                }
            }
            prev = Some(i);
        }
        let b0 = if let Some(xz) = xz.filter(|&x| x > 0.0) {
            std::f64::consts::PI / xz
        } else {
            // No interior zero: b0 < π. Use the first interior extremum (π/(2b0)) when
            // the curve turns, otherwise the endpoint/midpoint ratio sin(bt)/sin(bt/2).
            let mut peak = None;
            for i in 1..(m - 1) {
                let (a, b, c) = (ys[i - 1].abs(), ys[i].abs(), ys[i + 1].abs());
                if b >= a && b >= c && b > 0.0 {
                    let den = a - 2.0 * b + c;
                    let dx = if den.abs() > 1e-12 {
                        0.5 * (a - c) / den
                    } else {
                        0.0
                    };
                    let xe = xs[i] + dx * (xs[i + 1] - xs[i]);
                    if xe > 0.0 {
                        peak = Some(xe);
                    }
                    break;
                }
            }
            if let Some(xe) = peak {
                std::f64::consts::PI / (2.0 * xe)
            } else {
                let t = xs[m - 1];
                let interp = |xq: f64| {
                    let j = xs.partition_point(|&x| x < xq).clamp(1, m - 1);
                    let (x0, x1) = (xs[j - 1], xs[j]);
                    let f = (xq - x0) / (x1 - x0);
                    ys[j - 1] + f * (ys[j] - ys[j - 1])
                };
                let ymid = interp(0.5 * t);
                if !(ymid.abs() > 0.0) || !(t > 0.0) {
                    return None;
                }
                let r = (interp(t) / ymid).abs();
                if !(r > 0.0) {
                    return None;
                }
                (2.0 / t) * (r / 2.0).clamp(-1.0, 1.0).acos()
            }
        };
        let (mut ss, mut sy) = (0.0, 0.0);
        for i in 0..m {
            let s = (b0 * xs[i]).sin();
            ss += s * s;
            sy += s * ys[i];
        }
        if !(ss > 0.0) {
            return None;
        }
        let a0 = sy / ss;
        (a0.is_finite() && b0.is_finite() && b0 > 0.0).then(|| vec![a0, b0])
    }

    /// Log-linear start for the two-parameter decay `a0*exp(-b0*x)`: regress `ln y` on
    /// `x` to recover the rate and amplitude in closed form.
    pub(crate) fn log_linear_start(&self) -> Option<Vec<f64>> {
        if self.p != 2
            || self.params.first().map(String::as_str) != Some("a0")
            || self.params.get(1).map(String::as_str) != Some("b0")
            || !self.structure.exp
            || self.x.len() != 1
        {
            return None;
        }
        let (m, xs, ys) = (self.m, &self.x[0], &self.y_eff);
        let (mut n, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..m {
            if !(ys[i] > 0.0) {
                return None;
            }
            let ly = ys[i].ln();
            n += 1.0;
            sx += xs[i];
            sy += ly;
            sxx += xs[i] * xs[i];
            sxy += xs[i] * ly;
        }
        let den = n * sxx - sx * sx;
        if !(den.abs() > 1e-12) {
            return None;
        }
        let slope = (n * sxy - sx * sy) / den;
        let intercept = (sy - slope * sx) / n;
        let (a, b) = (intercept.exp(), -slope);
        (a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0).then(|| vec![a, b])
    }

    pub fn derivative_tape(&mut self) -> &mut Bound {
        self.fj.get(&self.x, self.m, self.p)
    }

    /// Weighted Jacobian of the full model, m × p (column-major).
    pub fn jacobian(&mut self, theta: &[f64], jac: &mut DMatrix<f64>) {
        let m = self.m;
        let fj = self.fj.get(&self.x, m, self.p);
        fj.eval(theta);
        let s = jac.as_mut_slice();
        for j in 0..self.p {
            let col = &mut s[j * m..(j + 1) * m];
            fj.output_into(1 + j, col);
        }
        if let Some(w) = &self.w {
            for j in 0..self.p {
                for (v, wi) in s[j * m..(j + 1) * m].iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        }
    }

    /// Weighted residual and full Jacobian in one derivative-tape pass.
    ///
    /// The `fj` tape has the residual in output 0 and the Jacobian columns in outputs 1..=p,
    /// so evaluating it once serves both the trial and the next iteration's factorisation.
    /// Returns Σ r² exactly as [`Problem::residual`] does.
    pub fn residual_jacobian(&mut self, theta: &[f64], out: &mut [f64], jac: &mut DMatrix<f64>) -> f64 {
        let m = self.m;
        let fj = self.fj.get(&self.x, m, self.p);
        fj.eval(theta);
        fj.output_into(0, out);
        let s = jac.as_mut_slice();
        for j in 0..self.p {
            fj.output_into(1 + j, &mut s[j * m..(j + 1) * m]);
        }
        if let Some(w) = &self.w {
            for (o, wi) in out.iter_mut().zip(w) {
                *o *= wi;
            }
            for j in 0..self.p {
                for (v, wi) in s[j * m..(j + 1) * m].iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        }
        let mut sse = 0.0;
        for (o, y) in out.iter_mut().zip(&self.y_eff) {
            *o -= y;
            sse += *o * *o;
        }
        sse
    }

    /// Weighted nonlinear-parameter columns of the Jacobian at θ, m × (p − k).
    pub fn jacobian_nonlinear(&mut self, theta: &[f64], out: &mut DMatrix<f64>) {
        let m = self.m;
        let (tape, nonlinear_only) = match &mut self.fj_nonlin {
            Some(tape) => (tape, true),
            None => (&mut self.fj, false),
        };
        let tape = tape.get(&self.x, m, self.p);
        tape.eval(theta);
        let s = out.as_mut_slice();
        for (c, &j) in self.nonlin.iter().enumerate() {
            let register = if nonlinear_only { c } else { j + 1 };
            tape.output_into(register, &mut s[c * m..(c + 1) * m]);
        }
        if let Some(w) = &self.w {
            for c in 0..self.nonlin.len() {
                for (v, wi) in s[c * m..(c + 1) * m].iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        }
    }

    /// Weighted separable parts at θ (α ignored): c → `c`, Φ → `phi` (m × k).
    pub fn separable(&mut self, theta: &[f64], c: &mut [f64], phi: &mut DMatrix<f64>) {
        let m = self.m;
        let sep = self
            .sep
            .as_mut()
            .expect("separable() on a model without linear params");
        let sep = sep.get(&self.x, m, self.p);
        sep.eval(theta);
        sep.output_into(0, c);
        let s = phi.as_mut_slice();
        for k in 0..self.lin.len() {
            sep.output_into(1 + k, &mut s[k * m..(k + 1) * m]);
        }
        if let Some(w) = &self.w {
            for (v, wi) in c.iter_mut().zip(w) {
                *v *= wi;
            }
            for k in 0..self.lin.len() {
                for (v, wi) in s[k * m..(k + 1) * m].iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        }
    }

    pub fn loss(&self, sse: f64) -> f64 {
        sse * self.inv_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;

    #[test]
    fn inverted_tanh_start_recovers_the_linear_sum() {
        let c = compile(
            "tanh(sqrt(2)*(t0 + t1*cos(pi*x))/2)",
            &["x".to_string()],
            Some(&["t0".to_string(), "t1".to_string()]),
        )
        .unwrap();
        let x: Vec<f64> = (0..64).map(|i| i as f64 / 63.0).collect();
        for (t0, t1) in [(0.3, 0.5), (-0.7, 0.2)] {
            let y: Vec<f64> = x
                .iter()
                .map(|v| (((t0 + t1 * (std::f64::consts::PI * v).cos()) * std::f64::consts::SQRT_2) / 2.0).tanh())
                .collect();
            let prob = Problem::new(&c, vec![x.clone()], y, None).unwrap();
            let s = prob.tanh_start().expect("tanh start");
            assert!((s[0] - t0).abs() < 1e-6 && (s[1] - t1).abs() < 1e-6, "{t0},{t1} -> {s:?}");
        }
    }

    #[test]
    fn zero_crossing_start_recovers_a_sinusoid() {
        let c = compile(
            "a0*sin(b0*x)",
            &["x".to_string()],
            Some(&["a0".to_string(), "b0".to_string()]),
        )
        .unwrap();
        let x: Vec<f64> = (0..64).map(|i| i as f64 / 63.0).collect();
        for (a, b) in [(2.0, 7.0), (-1.2, 4.5), (1.5, 2.0), (1.0, 1.2)] {
            let y: Vec<f64> = x.iter().map(|t| a * (b * t).sin()).collect();
            let prob = Problem::new(&c, vec![x.clone()], y, None).unwrap();
            let s = prob.sin_start().expect("sin start");
            assert!((s[0] - a).abs() < 1e-3 && (s[1] - b).abs() < 1e-3, "{a},{b} -> {s:?}");
        }
    }

    #[test]
    fn log_linear_start_recovers_a_decay() {
        let c = compile(
            "a0*exp(-b0*x)",
            &["x".to_string()],
            Some(&["a0".to_string(), "b0".to_string()]),
        )
        .unwrap();
        let x: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
        let y: Vec<f64> = x.iter().map(|t| 2.0 * (-1.5 * t).exp()).collect();
        let prob = Problem::new(&c, vec![x], y, None).unwrap();
        let s = prob.log_linear_start().expect("log-linear start");
        assert!((s[0] - 2.0).abs() < 1e-9, "{s:?}");
        assert!((s[1] - 1.5).abs() < 1e-9, "{s:?}");
    }

    #[test]
    fn fused_residual_jacobian_matches_separate_passes() {
        let c = compile("a*exp(-b*x) + c0", &["x".into()], None).unwrap();
        let x: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
        let y: Vec<f64> = x.iter().map(|t| 2.0 * (-1.5 * t).exp() + 0.25).collect();
        let w: Vec<f64> = (0..10).map(|i| 1.0 + i as f64 / 10.0).collect();
        let mut prob = Problem::new(&c, vec![x], y, Some(w)).unwrap();
        let theta = [1.7, 0.9, 0.1];
        let (m, p) = (prob.m, prob.p);

        let mut r1 = vec![0.0; m];
        let sse1 = prob.residual(&theta, &mut r1);
        let mut j1 = DMatrix::zeros(m, p);
        prob.jacobian(&theta, &mut j1);

        let mut r2 = vec![0.0; m];
        let mut j2 = DMatrix::zeros(m, p);
        let sse2 = prob.residual_jacobian(&theta, &mut r2, &mut j2);

        assert!((sse1 - sse2).abs() <= 1e-12 * sse1.abs().max(1.0));
        for (a, b) in r1.iter().zip(&r2) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0));
        }
        for (a, b) in j1.iter().zip(j2.iter()) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod surrogate_tests {
    use super::*;
    use crate::expr::compile;

    #[test]
    fn modulated_peak_family_gets_a_surrogate() {
        let expr = "a1*(g1*sin(2*wrap(-m+theta)/s)+r1*sin(wrap(-m+theta)/s)+1)*exp(-0.5*wrap(-m+theta)**2/s**2) \
                    + a2*(g2*sin(2*wrap(-m+theta-pi)/s)+r2*sin(wrap(-m+theta-pi)/s)+1)*exp(-0.5*wrap(-m+theta-pi)**2/s**2) + b";
        let params: Vec<String> = ["a1", "a2", "b", "m", "s", "r1", "g1", "r2", "g2"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let c = compile(expr, &["theta".to_string()], Some(&params)).unwrap();
        let x: Vec<f64> = (0..16).map(|i| i as f64 / 15.0 * 6.28).collect();
        let prob = Problem::new(&c, vec![x], vec![1.0; 16], None).unwrap();
        assert!(prob.surrogate.is_some());

        // A different family must not get the reduced model.
        let c2 = compile("a*exp(-b*x) + c0", &["x".to_string()], None).unwrap();
        let x2: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let p2 = Problem::new(&c2, vec![x2], vec![1.0; 8], None).unwrap();
        assert!(p2.surrogate.is_none());
    }

    #[test]
    fn tanh_and_mu_peak_families_get_surrogates() {
        let x: Vec<f64> = (0..16).map(|i| i as f64 / 15.0 * 6.28).collect();
        let params: Vec<String> = ["a1", "a2", "b", "m", "k", "r", "s", "h", "phi"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let expr = "a1*(r*tanh(wrap(-m+theta)/s)+1)*exp(k*(cos(wrap(-m+theta))-1)) \
                    + a2*(-r*tanh(wrap(-m+theta-pi)/s)+1)*exp(k*(cos(wrap(-m+theta-pi))-1)) \
                    + b + h*cos(phi-theta)";
        let c = compile(expr, &["theta".to_string()], Some(&params)).unwrap();
        let p = Problem::new(&c, vec![x.clone()], vec![1.0; 16], None).unwrap();
        assert!(p.surrogate.is_some());

        let params: Vec<String> = ["a1", "a2", "b", "mu1", "mu2", "s", "c", "q", "h", "phi"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let expr = "a1*exp(-0.5*wrap(-mu1+theta)**2/(c*tanh(wrap(-mu1+theta)/q)+s)**2) \
                    + a2*exp(-0.5*wrap(-mu2+theta)**2/(c*tanh(wrap(-mu2+theta)/q)+s)**2) \
                    + b + h*cos(phi-theta)";
        let c = compile(expr, &["theta".to_string()], Some(&params)).unwrap();
        let p = Problem::new(&c, vec![x], vec![1.0; 16], None).unwrap();
        assert!(p.surrogate.is_some());
    }
}
