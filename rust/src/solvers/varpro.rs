//! Variable projection for f = Φ(β) α + c(β).
//!
//! Each residual evaluation at β solves the linear least-squares problem for α with a
//! rank-revealing factorisation of Φ and records the full θ = [α, β], so the outer solver is
//! scored on the original residual. Jacobian (Kaufman): J = (I − U Uᵀ) ∂f/∂β at (α(β), β),
//! with U an orthonormal basis of range(Φ).

use nalgebra::{DMatrix, DVector};

use super::Lsq;
use crate::linalg::{factor, Factor, VARPRO_PIVOT_SPREAD};
use crate::problem::Problem;
use crate::tracker::{Res, Tracker};

struct Proj {
    alpha: DVector<f64>,
    /// Φ's factorisation, kept so that the projection basis is formed only if a Jacobian is
    /// taken here (most trial points are rejected or end the fit).
    fac: Factor,
}

pub struct VarPro<'a> {
    pub prob: &'a mut Problem,
    pub tr: &'a mut Tracker,
    theta: Vec<f64>,
    c: DVector<f64>,
    phi: DMatrix<f64>,
    target: DVector<f64>,
    dnl: DMatrix<f64>,
    /// Reusable buffers for Φ's coefficient solve: α itself and the refinement temporaries.
    /// A rejected trial gives its α back to the next residual; an accepted one gives the
    /// superseded iterate's α back, so a fit allocates at most two α vectors in steady state.
    alpha_buf: DVector<f64>,
    ax: DVector<f64>,
    rr: DVector<f64>,
    trial: Option<Proj>,
    current: Option<Proj>,
    /// θ = [α, β] of the current (last accepted) iterate.
    theta_cur: Vec<f64>,
}

impl<'a> VarPro<'a> {
    pub fn new(prob: &'a mut Problem, tr: &'a mut Tracker) -> Self {
        let (m, p, k) = (prob.m, prob.p, prob.lin.len());
        VarPro {
            theta: vec![0.0; p],
            c: DVector::zeros(m),
            phi: DMatrix::zeros(m, k),
            target: DVector::zeros(m),
            dnl: DMatrix::zeros(m, p - k),
            alpha_buf: DVector::zeros(0),
            ax: DVector::zeros(0),
            rr: DVector::zeros(0),
            trial: None,
            current: None,
            theta_cur: vec![0.0; p],
            prob,
            tr,
        }
    }

    pub fn beta_of(&self, theta: &[f64]) -> DVector<f64> {
        DVector::from_iterator(self.prob.nonlin.len(), self.prob.nonlin.iter().map(|&i| theta[i]))
    }

    /// Solve for α at β; residual into r; returns Σ r² (∞ if Φ or c overflowed).
    fn project(&mut self, beta: &DVector<f64>, r: &mut DVector<f64>) -> f64 {
        // Only the last trial is kept, so its α buffer is free for this evaluation.
        if let Some(old) = self.trial.take() {
            self.alpha_buf = old.alpha;
        }
        let prob = &mut *self.prob;
        for (&i, &b) in prob.nonlin.iter().zip(beta.iter()) {
            self.theta[i] = b;
        }
        for &i in &prob.lin {
            self.theta[i] = 0.0;
        }
        prob.separable(&self.theta, self.c.as_mut_slice(), &mut self.phi);
        for i in 0..prob.m {
            self.target[i] = prob.y_eff[i] - self.c[i];
        }
        let Some(fac) = factor(&self.phi, &self.target, true, VARPRO_PIVOT_SPREAD) else {
            self.trial = None;
            r.fill(f64::INFINITY);
            return f64::INFINITY;
        };
        let k = prob.lin.len();
        if self.alpha_buf.len() != k {
            self.alpha_buf = DVector::zeros(k);
        }
        if self.ax.len() != prob.m {
            self.ax = DVector::zeros(prob.m);
        }
        if self.rr.len() != k {
            self.rr = DVector::zeros(k);
        }
        fac.solve_with_g_into(&self.phi, &mut self.alpha_buf, &mut self.ax, &mut self.rr);
        // r = Φ α − target
        r.copy_from(&self.target);
        r.gemv(1.0, &self.phi, &self.alpha_buf, -1.0);
        for (&i, &a) in prob.lin.iter().zip(self.alpha_buf.iter()) {
            self.theta[i] = a;
        }
        let alpha = std::mem::replace(&mut self.alpha_buf, DVector::zeros(0));
        self.trial = Some(Proj { alpha, fac });
        r.norm_squared()
    }
}

impl VarPro<'_> {
    /// Where the full problem should take over when the current iterate's basis Φ(β) is
    /// rank-deficient (numerical rank below min(m, k)); `None` when Φ has full rank.
    ///
    /// The projected problem assumes Φ has constant rank near β. Where the rank drops, the
    /// reduced residual jumps (the projection onto range(Φ) loses a direction that every
    /// nearby β has) and the Kaufman Jacobian, built from the minimum-norm α, misses the
    /// dependence of f on β through the lost column: in `a*(1 - b**i)` at b = 1, Φ = 0, α = 0
    /// and the projected Jacobian is zero, so a stationarity test on it means nothing. The
    /// minimum-norm α also sits on a saddle of the full problem (α = 0 there), so the full
    /// problem restarts from the same β and the α nearest `theta0`'s among those with the same
    /// fitted values: α = α_mn + (I − V Vᵀ) α₀, V the right singular vectors of Φ kept by the
    /// rank truncation. The loss is unchanged, and the full Jacobian is a valid certificate.
    pub fn rank_deficient_restart(&self, theta0: &[f64]) -> Option<Vec<f64>> {
        let cur = self.current.as_ref()?;
        let fac = &cur.fac;
        let k = self.prob.lin.len();
        if fac.is_normal() || fac.rank() >= self.prob.m.min(k) {
            return None;
        }
        let alpha0 = DVector::from_iterator(k, self.prob.lin.iter().map(|&i| theta0[i]));
        let mut alpha = &cur.alpha + &alpha0;
        for i in 0..fac.s.len() {
            if fac.s[i] > fac.tol {
                let vi = fac.v.column(i);
                alpha.axpy(-vi.dot(&alpha0), &vi, 1.0);
            }
        }
        let mut theta = self.theta_cur.clone();
        for (&i, &a) in self.prob.lin.iter().zip(alpha.iter()) {
            theta[i] = a;
        }
        theta.iter().all(|v| v.is_finite()).then_some(theta)
    }
}

impl Lsq for VarPro<'_> {
    fn n(&self) -> usize {
        self.prob.nonlin.len()
    }
    fn m(&self) -> usize {
        self.prob.m
    }
    fn tracker(&mut self) -> &mut Tracker {
        self.tr
    }
    fn residual(&mut self, beta: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
        self.tr.check()?;
        let t = std::time::Instant::now();
        let sse = self.project(beta, r);
        self.tr.nfev += 1;
        self.tr.fev_ns += t.elapsed().as_nanos() as u64;
        if self.trial.is_some() {
            let theta = std::mem::take(&mut self.theta);
            self.tr.record(&theta, sse);
            self.theta = theta;
        } else {
            self.tr.n_nonfinite += 1;
        }
        Ok(sse)
    }
    fn accept(&mut self) {
        if let Some(new) = self.trial.take() {
            if let Some(old) = self.current.replace(new) {
                // The superseded iterate's α is free for the next trial's solve.
                self.alpha_buf = old.alpha;
            }
            self.theta_cur.copy_from_slice(&self.theta);
        }
    }
    fn jacobian(&mut self, beta: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        self.tr.check()?;
        let cur = self.current.as_mut().expect("jacobian before an accepted residual");
        let prob = &mut *self.prob;
        // nonlin and lin indices partition theta, so every entry is overwritten
        let theta = &mut self.theta;
        for (&i, &b) in prob.nonlin.iter().zip(beta.iter()) {
            theta[i] = b;
        }
        for (&i, &a) in prob.lin.iter().zip(cur.alpha.iter()) {
            theta[i] = a;
        }
        prob.jacobian_nonlinear(theta, &mut self.dnl);
        Ok(cur.fac.project(&self.phi, &self.dnl, j))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::factor;

    #[derive(Clone, Copy, Debug)]
    enum Defect {
        None,
        /// last column duplicates the first: range(R) stays spanned by leading unit vectors
        DupLast,
        /// a middle column is a combination of others: a near-zero diagonal of R mid-matrix
        DupMiddle,
        /// an all-zero column: a zero Householder axis
        ZeroColumn,
    }

    fn check_projection(m: usize, k: usize, defect: Defect, sign: f64) {
        let mut phi = DMatrix::from_fn(m, k, |i, j| {
            sign * (((i * 17 + j * 13) % 23) as f64 - 11.0
                + 0.01 * i as f64
                + 0.37 * ((i * j) as f64).sin())
        });
        match defect {
            Defect::None => {}
            Defect::DupLast => {
                let c = phi.column(0).into_owned();
                phi.set_column(k - 1, &c);
            }
            Defect::DupMiddle => {
                let c = phi.column(2) - phi.column(3);
                phi.set_column(1, &c);
            }
            Defect::ZeroColumn => phi.column_mut(2).fill(0.0),
        }
        let target = DVector::from_iterator(m, (0..m).map(|i| (i as f64 * 0.3).sin()));
        let fac = factor(&phi, &target, true, VARPRO_PIVOT_SPREAD).unwrap();
        let dnl = DMatrix::from_fn(m, 3, |i, j| ((i * 7 + j * 11) % 19) as f64 - 9.0);
        let mut j = DMatrix::zeros(m, 3);
        assert!(fac.project(&phi, &dnl, &mut j));

        // Reference: the factor's own basis when it has one (the normal path has none and is
        // well conditioned enough for an independent SVD), restricted to the numerical range.
        let expected = match fac.u() {
            Some(full) => {
                let keep: Vec<usize> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
                let u = full.select_columns(&keep);
                &dnl - &(&u * &u.tr_mul(&dnl))
            }
            None => {
                let svd = phi.clone().try_svd_unordered(true, false, f64::EPSILON, 10_000).unwrap();
                let s = svd.singular_values;
                let tol = s.max() * (m.max(k) as f64) * f64::EPSILON;
                let keep: Vec<usize> = (0..s.len()).filter(|&i| s[i] > tol).collect();
                let u = svd.u.unwrap().select_columns(&keep);
                &dnl - &(&u * &u.tr_mul(&dnl))
            }
        };
        let err = (&j - &expected).norm() / (1.0 + expected.norm());
        assert!(err < 1e-10, "m={m} k={k} {defect:?} sign={sign}: rel err {err:e}");
        // A sign-dropping basis still spans range(Φ) but yields a J with a Φ component.
        let leak = (phi.tr_mul(&j)).norm() / (1.0 + phi.norm() * j.norm());
        assert!(leak < 1e-10, "m={m} k={k} {defect:?} sign={sign}: Φᵀ J = {leak:e}");
    }

    #[test]
    fn projected_jacobian_matches_explicit_basis() {
        for &(m, k) in &[(24, 4), (24, 7), (24, 8), (40, 12), (64, 20), (4, 8)] {
            for defect in [Defect::None, Defect::DupLast, Defect::DupMiddle, Defect::ZeroColumn] {
                for sign in [1.0, -1.0] {
                    check_projection(m, k, defect, sign);
                }
            }
        }
    }
}

#[cfg(test)]
mod buffer_tests {
    use super::*;
    use crate::expr::compile;
    use crate::problem::Problem;
    use crate::solvers::Lsq;
    use crate::tracker::Tracker;

    #[test]
    fn alpha_buffer_is_recycled_across_trials() {
        let c = compile("a*exp(-b*x) + d", &["x".into()], None).unwrap();
        let x: Vec<f64> = (0..24).map(|i| 0.05 * i as f64).collect();
        let y: Vec<f64> = x.iter().map(|&t| 2.0 * (-0.7 * t).exp() + 0.3).collect();
        let mut pb = Problem::new(&c, &[x], y, None).unwrap();
        let mut tr = Tracker::new(1000.0, &[], pb.inv_scale);
        let mut vp = VarPro::new(&mut pb, &mut tr);
        let k = vp.prob.lin.len();
        let mut r = DVector::zeros(vp.m());
        let mut beta = vp.beta_of(&[1.0, 1.0, 0.0]);
        let mut buffers = std::collections::HashSet::new();
        for step in 0..6 {
            beta[0] = 1.0 + 0.05 * step as f64;
            assert!(vp.residual(&beta, &mut r).unwrap().is_finite());
            vp.accept();
            buffers.insert(vp.current.as_ref().unwrap().alpha.as_ptr());
        }
        assert!(buffers.len() <= 2, "α was reallocated: {} distinct buffers", buffers.len());

        // The accepted α must still agree with a fresh solve of the same Φ and target
        // (i.e. the recycled buffer was not left stale). Bit-level parity of the refinement
        // itself is checked against `refine` in the linalg tests.
        let mut expected = DVector::zeros(k);
        let fac = factor(&vp.phi, &vp.target, true, VARPRO_PIVOT_SPREAD).unwrap();
        fac.solve_with_g(&vp.phi, &mut expected);
        let got = &vp.current.as_ref().unwrap().alpha;
        for (a, e) in got.iter().zip(&expected) {
            assert_eq!(a.to_bits(), e.to_bits());
        }
    }
}
