//! A fitting problem: a compiled model bound to its data.
//!
//! residual r(θ) = w ⊙ (f(x; θ) − y); loss = Σ r² · inv_scale (1/m unless the caller rescales).
//! For separable models f = Φ(β) α + c(β), the `sep` program outputs [c, Φ_0, …, Φ_{k-1}]
//! (α set to zero), with α = θ[linear_idx], β = θ[nonlinear_idx].
//!
//! Each tape is bound to the data the first time it is evaluated: variable projection never
//! runs the plain `f` tape (and needs `fj` only without an `fj_nonlin` tape), full LM never
//! runs `sep`, and binding is a large share of a small fit.

use std::sync::Arc;

use nalgebra::DMatrix;

use crate::expr::Compiled;
use crate::tape::{check, Bound, Program};

/// A program and, once evaluated, its binding to the problem's data.
pub struct Tape {
    prog: Arc<Program>,
    bound: Option<Bound>,
}

impl Tape {
    fn new(prog: &Arc<Program>, n_vars: usize, m: usize, p: usize) -> Result<Tape, String> {
        check(prog, n_vars, m, p)?;
        Ok(Tape { prog: prog.clone(), bound: None })
    }

    /// The bound tape, binding it on first use (validated by [`Tape::new`]).
    #[inline]
    fn get(&mut self, x: &[Vec<f64>], m: usize, p: usize) -> &mut Bound {
        let prog = &self.prog;
        self.bound.get_or_insert_with(|| Bound::new(prog, x, m, p).expect("tape validated when the problem was built"))
    }
}

pub struct Problem {
    pub p: usize,
    pub m: usize,
    pub y_eff: Vec<f64>,
    pub w: Option<Vec<f64>>,
    pub inv_scale: f64,
    pub lin: Vec<usize>,
    pub nonlin: Vec<usize>,
    /// data columns, kept to bind tapes when first needed
    x: Vec<Vec<f64>>,
    f: Tape,
    fj: Tape,
    fj_nonlin: Option<Tape>,
    pub sep: Option<Tape>,
}

impl Problem {
    /// Bind a compiled model to data: `x` holds one column per variable; loss = mean of r².
    pub fn new(c: &Compiled, x: &[Vec<f64>], y: Vec<f64>, w: Option<Vec<f64>>) -> Result<Problem, String> {
        Problem::from_columns(c, x.to_vec(), y, w)
    }

    /// [`Problem::new`] taking ownership of the data columns.
    pub fn from_columns(c: &Compiled, x: Vec<Vec<f64>>, y: Vec<f64>, w: Option<Vec<f64>>) -> Result<Problem, String> {
        let (m, p) = (y.len(), c.params.len());
        if x.len() != c.variables.len() {
            return Err(format!("expected {} variable columns, got {}", c.variables.len(), x.len()));
        }
        if let Some(col) = x.iter().find(|col| col.len() != m) {
            return Err(format!("x has a column of length {}, y has length {m}", col.len()));
        }
        if w.as_ref().is_some_and(|w| w.len() != m) {
            return Err(format!("weights must have length {m}"));
        }
        if m == 0 {
            return Err("no data points".into());
        }
        let y_eff = match &w {
            Some(w) => y.iter().zip(w).map(|(a, b)| a * b).collect(),
            None => y,
        };
        let lin = c.linear.clone();
        let nv = x.len();
        let tape = |prog: &Arc<Program>| Tape::new(prog, nv, m, p);
        Ok(Problem {
            p,
            m,
            y_eff,
            w,
            inv_scale: 1.0 / m as f64,
            nonlin: (0..p).filter(|i| !lin.contains(i)).collect(),
            lin,
            f: tape(&c.f)?,
            fj: tape(&c.fj)?,
            fj_nonlin: c.fj_nonlin.as_ref().map(tape).transpose()?,
            sep: c.sep.as_ref().map(tape).transpose()?,
            x,
        })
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

    /// r = w (f − y) and the weighted Jacobian from one pass of the derivative tape (whose
    /// output 0 is f); returns Σ r².
    pub fn residual_jacobian(&mut self, theta: &[f64], out: &mut [f64], jac: &mut DMatrix<f64>) -> f64 {
        let m = self.m;
        let fj = self.fj.get(&self.x, m, self.p);
        fj.eval(theta);
        fj.output_into(0, out);
        let s = jac.as_mut_slice();
        for j in 0..self.p {
            fj.output_into(1 + j, &mut s[j * m..(j + 1) * m]);
        }
        self.weight(out);
        let mut sse = 0.0;
        for (o, y) in out.iter_mut().zip(&self.y_eff) {
            *o -= y;
            sse += *o * *o;
        }
        if let Some(w) = &self.w {
            for j in 0..self.p {
                for (v, wi) in s[j * m..(j + 1) * m].iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        }
        sse
    }

    /// Weighted Jacobian of the full model, m × p (column-major).
    pub fn jacobian(&mut self, theta: &[f64], jac: &mut DMatrix<f64>) {
        let m = self.m;
        let fj = self.fj.get(&self.x, m, self.p);
        fj.eval(theta);
        let s = jac.as_mut_slice();
        for j in 0..self.p {
            fj.output_into(1 + j, &mut s[j * m..(j + 1) * m]);
        }
        if let Some(w) = &self.w {
            for j in 0..self.p {
                for (v, wi) in s[j * m..(j + 1) * m].iter_mut().zip(w) {
                    *v *= wi;
                }
            }
        }
    }

    /// Weighted nonlinear-parameter columns of the Jacobian at θ, m × (p − k).
    pub fn jacobian_nonlinear(&mut self, theta: &[f64], out: &mut DMatrix<f64>) {
        let m = self.m;
        let s = out.as_mut_slice();
        if let Some(fjn) = self.fj_nonlin.as_mut() {
            let fjn = fjn.get(&self.x, m, self.p);
            fjn.eval(theta);
            for c in 0..self.nonlin.len() {
                fjn.output_into(c, &mut s[c * m..(c + 1) * m]);
            }
        } else {
            let fj = self.fj.get(&self.x, m, self.p);
            fj.eval(theta);
            for (c, &j) in self.nonlin.iter().enumerate() {
                fj.output_into(1 + j, &mut s[c * m..(c + 1) * m]);
            }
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
        let sep = self.sep.as_mut().expect("separable() on a model without linear params");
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
    use crate::fit::{fit, Path};
    use crate::tracker::Tracker;

    #[test]
    fn tapes_are_bound_on_first_use() {
        let c = compile("a*exp(-b*x) + d", &["x".into()], None).unwrap();
        let x: Vec<f64> = (0..30).map(|i| i as f64 * 0.1).collect();
        let y: Vec<f64> = x.iter().map(|t| 2.0 * (-0.7 * t).exp() + 0.3).collect();
        let mut pb = Problem::new(&c, &[x], y, None).unwrap();
        let bound = |pb: &Problem| (pb.f.bound.is_some(), pb.fj.bound.is_some(), pb.sep.as_ref().unwrap().bound.is_some());
        assert_eq!(bound(&pb), (false, false, false));
        let mut tr = Tracker::new(1000.0, &[], pb.inv_scale);
        let (status, path) = fit(&mut pb, &[1.0, 1.0, 0.0], &mut tr);
        assert_eq!((status.kind(), path), ("converged", Path::VarPro));
        assert!(tr.best_loss < 1e-20);
        // variable projection evaluates the separable and derivative tapes, never plain f
        assert_eq!(bound(&pb), (false, true, true));
        let mut r = vec![0.0; 30];
        let sse = pb.residual(&[2.0, 0.7, 0.3], &mut r);
        assert!(sse < 1e-20 && pb.f.bound.is_some());
    }

    #[test]
    fn tapes_are_validated_up_front() {
        let c = compile("a*x + b*z", &["x".into(), "z".into()], None).unwrap();
        assert!(Problem::new(&c, &[vec![1.0, 2.0]], vec![1.0, 2.0], None).is_err());
        assert!(Problem::new(&c, &[vec![1.0, 2.0], vec![3.0]], vec![1.0, 2.0], None).is_err());
    }
}
