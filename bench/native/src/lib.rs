//! Helpers shared by the native benchmark adapters.

pub mod tracker;
pub use tracker::Tracker;

use nalgebra::DMatrix;
use symbfitrs::problem::Problem;

/// Evaluate the weighted residual and Jacobian in one derivative tape pass.
pub fn residual_jacobian(
    problem: &mut Problem,
    theta: &[f64],
    residual: &mut [f64],
    jacobian: &mut DMatrix<f64>,
) -> f64 {
    let m = problem.m;
    let tape = problem.derivative_tape();
    tape.eval(theta);
    tape.output_into(0, residual);
    for (j, column) in jacobian.as_mut_slice().chunks_exact_mut(m).enumerate() {
        tape.output_into(j + 1, column);
    }
    if let Some(weights) = &problem.w {
        for column in jacobian.as_mut_slice().chunks_exact_mut(m) {
            for (v, w) in column.iter_mut().zip(weights) {
                *v *= w;
            }
        }
        for (r, w) in residual.iter_mut().zip(weights) {
            *r *= w;
        }
    }
    residual
        .iter_mut()
        .zip(&problem.y_eff)
        .map(|(r, y)| {
            *r -= y;
            *r * *r
        })
        .sum()
}
