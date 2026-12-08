//! The model's own residual and Jacobian over all p parameters.

use nalgebra::{DMatrix, DVector};

use super::Lsq;
use crate::problem::Problem;
use crate::tracker::{Res, Tracker};

pub struct FullLsq<'a> {
    pub prob: &'a mut Problem,
    pub tr: &'a mut Tracker,
}

impl Lsq for FullLsq<'_> {
    fn dims(&self) -> (usize, usize) {
        let k = self.prob.prior.as_ref().map_or(0, |(mean, _)| mean.len());
        (self.prob.p, self.prob.m + k)
    }
    fn tracker(&mut self) -> &mut Tracker {
        self.tr
    }
    fn residual(&mut self, x: &DVector<f64>, r: &mut DVector<f64>) -> Res<f64> {
        let prob = &mut *self.prob;
        let m = prob.m;
        let mut sse = self
            .tr
            .timed(|| prob.residual(x.as_slice(), &mut r.as_mut_slice()[..m]))?;
        if let Some((mean, l)) = &prob.prior {
            let d = l * (x - DVector::from_column_slice(mean));
            sse += d.norm_squared();
            r.rows_mut(m, d.len()).copy_from(&d);
        }
        self.tr.record(x.as_slice(), sse);
        Ok(sse)
    }
    fn jacobian(&mut self, x: &DVector<f64>, j: &mut DMatrix<f64>) -> Res<bool> {
        let prob = &mut *self.prob;
        self.tr.check()?;
        prob.jacobian(x.as_slice(), j);
        if let Some((_, l)) = &prob.prior {
            j.rows_mut(prob.m, l.nrows()).copy_from(l);
        }
        Ok(true)
    }
}
