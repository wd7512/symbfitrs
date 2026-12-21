//! Opt-in split of the solve time (`FitOptions::timing`): model evaluation and linear algebra
//! are timed on the fitting thread only between [`start`] and [`take`]. Otherwise a [`phase`]
//! guard reads one thread-local and no clock.

use std::cell::Cell;
use std::time::Instant;

pub(crate) const MODEL: usize = 0;
pub(crate) const LINALG: usize = 1;

thread_local!(static SPLIT: Cell<Option<[f64; 2]>> = const { Cell::new(None) });

pub(crate) fn start() {
    SPLIT.set(Some([0.0; 2]));
}

/// Milliseconds per phase since [`start`], which this ends.
pub(crate) fn take() -> [f64; 2] {
    SPLIT.take().unwrap_or_default()
}

/// Adds the time until it is dropped to one phase.
pub(crate) struct Phase(Option<(usize, Instant)>);

#[inline]
pub(crate) fn phase(index: usize) -> Phase {
    Phase(SPLIT.get().map(|_| (index, Instant::now())))
}

impl Drop for Phase {
    #[inline]
    fn drop(&mut self) {
        if let (Some((index, since)), Some(mut ms)) = (self.0, SPLIT.get()) {
            ms[index] += since.elapsed().as_secs_f64() * 1e3;
            SPLIT.set(Some(ms));
        }
    }
}
