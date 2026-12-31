//! Large allocations of the dense solve, so that a fit too big for memory ends with a message and
//! not with the process (issue 427).

use std::any::Any;
use std::hint::black_box;
use std::panic::resume_unwind;

use nalgebra::DMatrix;

use crate::solvers::Status;

/// Doubles below which an allocation is not looked into.
const CHECK_FROM: usize = 1 << 24;

/// How the message of a refused allocation starts.
const REFUSED: &str = "not enough memory";

/// Call just before allocating `doubles`. If the system refuses that very size, unwind to the
/// fit, which reports it, instead of letting the allocation end the process. No allocation that
/// would have been granted is refused.
pub(crate) fn require(doubles: usize) {
    if doubles < CHECK_FROM {
        return;
    }
    let mut room = Vec::<f64>::new();
    let refused = room.try_reserve_exact(doubles).is_err();
    // Or the compiler may drop an allocation that nothing reads, and its failure with it.
    black_box(&room);
    if refused {
        let gigabytes = doubles as f64 * 8e-9;
        // Not a panic: it prints nothing.
        resume_unwind(Box::new(format!(
            "{REFUSED}: the fit needs a further {gigabytes:.1} GB for its dense solve"
        )));
    }
}

/// The status of a fit that unwound: a refused allocation's message, else a panic's.
pub(crate) fn failed(cause: Box<dyn Any + Send>) -> Status {
    let msg = cause
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| cause.downcast_ref::<&str>().copied())
        .unwrap_or_default();
    Status::Failure(if msg.starts_with(REFUSED) {
        msg.into()
    } else {
        format!("panicked: {msg}")
    })
}

/// `DMatrix::zeros` of a size that data can make too large.
pub(crate) fn zeros(rows: usize, columns: usize) -> DMatrix<f64> {
    require(rows.saturating_mul(columns));
    DMatrix::zeros(rows, columns)
}
