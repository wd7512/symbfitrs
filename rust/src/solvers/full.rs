//! The model's own residual and Jacobian over all p parameters, optionally with a Gaussian prior.
//!
//! With a prior N(μ, Σ) the residual gains p rows L (θ − μ), where Lᵀ L = Σ⁻¹, so that
//! Σ r² = Σ (w (f − y))² + (θ − μ)ᵀ Σ⁻¹ (θ − μ): least squares finds the MAP estimate (the
//! data rows are expected to be weighted by 1/σ for this to be a posterior).

use nalgebra::{DMatrix, DVector};

use super::Lsq;
use crate::problem::Problem;
use crate::tracker::{Res, Tracker};

/// A Gaussian prior on the parameters as extra residual rows L (θ − μ), Lᵀ L = Σ⁻¹ (p × p).
#[derive(Debug, Clone)]
pub struct Prior {
    pub mu: DVector<f64>,
    pub l: DMatrix<f64>,
}

pub struct FullLsq<'a> {
    pub prob: &'a mut Problem,
    pub tr: &'a mut Tracker,
    pub prior: Option<&'a Prior>,
    buf: DMatrix<f64>, // the data Jacobian (m × p) when a prior adds rows below it
}

impl<'a> FullLsq<'a> {
    pub fn new(prob: &'a mut Problem, tr: &'a mut Tracker, prior: Option<&'a Prior>) -> Self {
        let buf = if prior.is_some() { DMatrix::zeros(prob.m, prob.p) } else { DMatrix::zeros(0, 0) };
        FullLsq { prob, tr, prior, buf }
    }

    /// Prior rows of the residual (into r[m..]); returns their sum of squares.
    fn prior_rows(&self, x: &DVector<f64>, r: &mut DVector<f64>) -> f64 {
        let Some(pr) = self.prior else { return 0.0 };
        let m = self.prob.m;
        let d = x - &pr.mu;
        let rows = &pr.l * d;
        r.rows_mut(m, rows.len()).copy_from(&rows);
        rows.norm_squared()
    }

    fn eval(&mut self, x: &DVector<f64>, r: &mut DVector<f64>, j: Option<&mut DMatrix<f64>>) -> Res<f64> {
        let m = self.prob.m;
        let prob = &mut *self.prob;
        let buf = &mut self.buf;
        let has_prior = self.prior.is_some();
        let data = &mut r.as_mut_slice()[..m];
        // `timed_at` ends with the model evaluation. Without a prior that *is* the end of
        // the trial, so its timestamp can be passed to `record_at` (2 clock reads total).
        // With a prior, the Jacobian block copies and `prior_rows` are part of the trial too:
        // discard the early timestamp and take a fresh one after them (3 reads, down from 4),
        // so history/checkpoint crossings keep their original "after all evaluation work"
        // semantics even for large p.
        let (sse, record_t) = if has_prior {
            let sse = match j {
                None => {
                    // The model end timestamp is deliberately dropped: prior rows follow.
                    let (sse, _) = self.tr.timed_at(|| prob.residual(x.as_slice(), data))?;
                    sse
                }
                Some(j) => {
                    let (sse, _) = self.tr.timed_at(|| prob.residual_jacobian(x.as_slice(), data, buf))?;
                    j.rows_mut(0, m).copy_from(buf);
                    j.rows_mut(m, self.prob.p).copy_from(&self.prior.unwrap().l);
                    sse
                }
            };
            let sse = sse + self.prior_rows(x, r);
            (sse, self.tr.elapsed_ns())
        } else {
            match j {
                None => self.tr.timed_at(|| prob.residual(x.as_slice(), data))?,
                Some(j) => self.tr.timed_at(|| prob.residual_jacobian(x.as_slice(), data, j))?,
            }
        };
        self.tr.record_at(x.as_slice(), sse, record_t);
        Ok(sse)
    }
}

impl Lsq for FullLsq<'_> {
    fn n(&self) -> usize {
        self.prob.p
    }
    fn m(&self) -> usize {
        self.prob.m + if self.prior.is_some() { self.prob.p } else { 0 }
    }
    fn tracker(&mut self) -> &mut Tracker {
        self.tr
    }
    fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
        self.eval(x, r, None)
    }
    fn residual_jacobian(&mut self, x: &DVector<f64>, r: &mut DVector<f64>, j: &mut DMatrix<f64>) -> Res<(f64, bool)> {
        let sse = self.eval(x, r, Some(j))?;
        Ok((sse, sse.is_finite() && j.iter().all(|v| v.is_finite())))
    }
    fn jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        self.fill_jacobian(x, j)?;
        Ok(j.iter().all(|v| v.is_finite()))
    }
    fn jacobian_unchecked(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        // The LM scaling pass checks every column norm, which is non-finite exactly when the
        // column contains a non-finite value; the separate m × p scan is redundant.
        self.fill_jacobian(x, j)?;
        Ok(true)
    }
}

impl FullLsq<'_> {
    fn fill_jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<()> {
        let m = self.prob.m;
        let prob = &mut *self.prob;
        self.tr.check()?;
        match self.prior {
            None => prob.jacobian(x.as_slice(), j),
            Some(pr) => {
                prob.jacobian(x.as_slice(), &mut self.buf);
                j.rows_mut(0, m).copy_from(&self.buf);
                j.rows_mut(m, pr.l.nrows()).copy_from(&pr.l);
            }
        }
        Ok(())
    }
}
