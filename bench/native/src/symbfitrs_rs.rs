//! The library's own routing/solver, run by the native harness so its evaluation counts
//! and timings can be compared with the baseline adapters on identical records.

use symbfitrs::problem::Problem;
use symbfitrs::solvers::Status;
use symbfitrs::tracker::Tracker;

pub const NAME: &str = "symbfitrs_rs";

pub fn fit(pb: &mut Problem, theta0: &[f64], tr: &mut Tracker) -> Status {
    symbfitrs::fit::fit(pb, theta0, tr)
}
