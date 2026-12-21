//! Opt-in split of the solve time (`FitOptions::timing`): model evaluation and linear algebra
//! are timed on the fitting thread only between [`start`] and [`take`]. While no thread is
//! splitting, a [`phase`] guard is one load and a branch: a thread-local lookup on every
//! evaluation cost small fits about 1% more instructions in the Python extension.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

pub(crate) const MODEL: usize = 0;
pub(crate) const LINALG: usize = 1;

/// Threads between [`start`] and [`take`].
static ACTIVE: AtomicUsize = AtomicUsize::new(0);
thread_local!(static SPLIT: Cell<Option<[f64; 2]>> = const { Cell::new(None) });

pub(crate) fn start() {
    ACTIVE.fetch_add(1, Relaxed);
    SPLIT.set(Some([0.0; 2]));
}

/// Milliseconds per phase since [`start`], which this ends.
pub(crate) fn take() -> [f64; 2] {
    ACTIVE.fetch_sub(1, Relaxed);
    SPLIT.take().unwrap_or_default()
}

/// Adds the time until it is dropped to one phase.
pub(crate) struct Phase(Option<(usize, Instant)>);

#[inline]
pub(crate) fn phase(index: usize) -> Phase {
    let split = ACTIVE.load(Relaxed) > 0 && SPLIT.get().is_some();
    Phase(split.then(|| (index, Instant::now())))
}

impl Drop for Phase {
    #[inline]
    fn drop(&mut self) {
        let Some((index, since)) = self.0 else {
            return;
        };
        if let Some(mut ms) = SPLIT.get() {
            ms[index] += since.elapsed().as_secs_f64() * 1e3;
            SPLIT.set(Some(ms));
        }
    }
}
