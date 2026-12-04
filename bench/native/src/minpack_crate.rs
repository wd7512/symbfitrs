//! Baseline: the `levenberg-marquardt` crate (a port of MINPACK's `lmder`) on the same model
//! tapes as symbfitrs, with the exact Jacobian from the derivative tape, at the crate's
//! defaults (`minpack_rs`) or with patience raised so it is not cut off early
//! (`minpack_rs_patient`).
//!
//! Every residual and Jacobian evaluation is timed through the tracker and recorded, as for
//! the other native baselines; at the deadline the evaluation reports failure, so the solve
//! stops.

use std::cell::RefCell;

use nalgebra034::{storage::Owned, DMatrix, DVector, Dyn};
use levenberg_marquardt::{LeastSquaresProblem, LevenbergMarquardt};

use nalgebra::DMatrix as Mat35;
use symbfitrs_native::residual_jacobian;
use symbfitrs::problem::Problem;
use symbfitrs::solvers::Status;
use symbfitrs::tracker::Tracker;

pub const NAME: &str = "minpack_rs";
pub const NAME_PATIENT: &str = "minpack_rs_patient";

struct State<'a> {
    pb: &'a mut Problem,
    tr: &'a mut Tracker,
    deadline: bool,
}

struct Lsq<'s, 'a> {
    s: &'s RefCell<State<'a>>,
    theta: DVector<f64>,
}

impl LeastSquaresProblem<f64, Dyn, Dyn> for Lsq<'_, '_> {
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Dyn>;
    type ParameterStorage = Owned<f64, Dyn>;

    fn set_params(&mut self, x: &DVector<f64>) {
        self.theta.copy_from(x);
    }

    fn params(&self) -> DVector<f64> {
        self.theta.clone()
    }

    fn residuals(&self) -> Option<DVector<f64>> {
        let mut s = self.s.borrow_mut();
        let State { pb, tr, deadline } = &mut *s;
        let mut r = vec![0.0; pb.m];
        let th = self.theta.as_slice();
        match tr.timed(|| pb.residual(th, &mut r)) {
            Ok(sse) => {
                tr.record(th, sse);
                sse.is_finite().then(|| DVector::from_vec(r))
            }
            Err(_) => {
                *deadline = true;
                None
            }
        }
    }

    fn jacobian(&self) -> Option<DMatrix<f64>> {
        let mut s = self.s.borrow_mut();
        let State { pb, tr, deadline } = &mut *s;
        let (m, p) = (pb.m, pb.p);
        let mut r = vec![0.0; m];
        let mut j = Mat35::zeros(m, p);
        let th = self.theta.as_slice();
        match tr.timed(|| residual_jacobian(pb, th, &mut r, &mut j)) {
            Ok(sse) => {
                tr.record(th, sse);
                let ok = j.iter().all(|v| v.is_finite());
                ok.then(|| DMatrix::from_column_slice(m, p, j.as_slice()))
            }
            Err(_) => {
                *deadline = true;
                None
            }
        }
    }
}

pub fn fit(pb: &mut Problem, theta0: &[f64], patient: bool, tr: &mut Tracker) -> Status {
    let state = RefCell::new(State { pb, tr, deadline: false });
    let lsq = Lsq { s: &state, theta: DVector::from_column_slice(theta0) };
    let mut lm = LevenbergMarquardt::new();
    if patient {
        lm = lm.with_patience(1000);
    }
    let (_, report) = lm.minimize(lsq);
    let st = state.into_inner();
    if st.deadline {
        Status::Deadline
    } else if report.termination.was_successful() {
        Status::Converged
    } else {
        Status::Stalled
    }
}
