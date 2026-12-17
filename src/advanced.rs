//! Extended fitting API with multiple starts, work limits, transforms and traces.
//! Use [`CompiledModel::fit_advanced`] for one job or [`fit_many`] for a batch.
//! The crate-root types keep the original struct layouts for existing callers.
//!
//! The code lives in the private `engine` module: symbol names set the release
//! binary's function order, and this name keeps the hot code at the same
//! alignment as before the 0.3.6 split (another name measured ~0.4% slower).

pub use crate::engine::*;
