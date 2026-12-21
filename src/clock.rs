//! Split of the solve time (`FitOptions::timing = 2`), compiled in only with the `split`
//! feature. Without it a [`phase`] guard is empty and vanishes: run-time guards, even switched
//! off, made the Python package about 1% slower in the speed gate.

#[cfg(feature = "split")]
pub(crate) use on::{phase, start, take};

#[cfg(not(feature = "split"))]
pub(crate) use off::{phase, start, take};

pub(crate) const MODEL: usize = 0;
pub(crate) const LINALG: usize = 1;

#[cfg(not(feature = "split"))]
mod off {
    pub(crate) struct Phase;

    #[inline(always)]
    pub(crate) fn phase(_: usize) -> Phase {
        Phase
    }

    pub(crate) fn start(_: bool) {}

    /// NaN: not measured.
    pub(crate) fn take() -> [f64; 2] {
        [f64::NAN; 2]
    }
}

#[cfg(feature = "split")]
mod on {
    use std::cell::Cell;
    use std::time::Instant;

    thread_local!(static SPLIT: Cell<Option<[f64; 2]>> = const { Cell::new(None) });

    /// Times the phases from here to [`take`] if `split`.
    pub(crate) fn start(split: bool) {
        SPLIT.set(split.then_some([0.0; 2]));
    }

    /// Milliseconds per phase since [`start`], which this ends; NaN if it did not split.
    pub(crate) fn take() -> [f64; 2] {
        SPLIT.take().unwrap_or([f64::NAN; 2])
    }

    /// Adds the time until it is dropped to one phase.
    pub(crate) struct Phase(Option<(usize, Instant)>);

    pub(crate) fn phase(index: usize) -> Phase {
        Phase(SPLIT.get().map(|_| (index, Instant::now())))
    }

    impl Drop for Phase {
        fn drop(&mut self) {
            if let (Some((index, since)), Some(mut ms)) = (self.0, SPLIT.get()) {
                ms[index] += since.elapsed().as_secs_f64() * 1e3;
                SPLIT.set(Some(ms));
            }
        }
    }
}
