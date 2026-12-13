//! Every numerical tolerance and threshold the solvers use, in one place. Each value is
//! used exactly where the literal used to be, so changing one here changes that test only.

// Levenberg–Marquardt (`solvers::core`, the `Opts::default()` values).

/// Relative reduction in loss below which a step counts as converged (`ftol`).
pub const FTOL: f64 = 1e-12;
/// Relative step size below which the iterate counts as converged (`xtol`).
pub const XTOL: f64 = 1e-12;
/// Largest scaled gradient cosine at which the iterate counts as converged (`gtol`).
pub const GTOL: f64 = 1e-15;
/// Initial damping, as a fraction of the largest squared singular value (`tau`).
pub const TAU: f64 = 1e-3;
/// Loss at or below which a fit stops as an exact solution (`loss_floor`).
pub const LOSS_FLOOR: f64 = 1e-32;
/// Damping above this multiple of the largest squared singular value means no step helps.
pub const LAMBDA_CEIL: f64 = 1e32;

/// Linearisation-start gate: the probe runs only when the parameter count
/// is at least `LIN_INIT_MIN_P`. Measured on panel v3 (25 ms, ungated
/// equal-weight geomean 0.705x): the probe cost dominates sub-0.2 ms fits
/// (e.g. synthetic linear 0.363x, most small-p families 0.5-0.7x), while
/// coupled_tanh at p>=32 is the measured winner (panel detail geomeans
/// p32 1.833x, p64 1.770x, p99 2.033x; group total-wall 1.947x) because the
/// LM steps it saves on large models outweigh the probes. Gating at p>=16
/// keeps the probe only where that trade pays and leaves smaller models'
/// starts untouched (the loss guard below the gate is unchanged for
/// gated-in candidates). Independently of `p`, a purely linear model
/// (every parameter linear, i.e. no nonlinear parameters) never probes:
/// the linear route solves it exactly from any start, and probing
/// measured 3.62x slower on purely linear PSTR problems (panel v4) —
/// the structural gate passes such a program as `Identity`, so the
/// skip is applied before the probe in the driver (`lin_init_eligible`).
pub const LIN_INIT_MIN_P: usize = 16;

/// Linearisation-start loss guard: a candidate replaces the caller's start
/// only when its initial loss is at most this fraction of the start's loss
/// (and strictly below it). Calibrated on the compact synthetic suite
/// (seed 42): genuine coupled_tanh p>=32 candidates (analytic atanh-LS
/// proxy for the CGLS candidate, 60 near+far cases) have initial-loss
/// ratios <= 9.0e-28, while the measured false accept (sigmoid clamp
/// collapse on sin_mixture p32 far starts, candidate = zero vector) had
/// ratios 0.123..0.912 on the 9 lost cases. 1e-6 sits ~22 orders of
/// magnitude above the genuine worst case and ~5 below the false-accept
/// best case; the structural gate in `lininit` is the primary defence and
/// this ratio is defence in depth for any candidate shape that reaches
/// the guard.
pub const LIN_INIT_ACCEPT_RATIO: f64 = 1e-6;

/// Linearisation-start affinity-probe counts: a structurally gated fit
/// (`Only(link)`, the driver path) checks affinity at `LIN_INIT_PROBES_LOW`
/// pseudo-random probe below `LIN_INIT_PROBES_FULL_P` parameters and at
/// `LIN_INIT_PROBES_FULL` probes at/above it; the legacy black-box `Any`
/// path (no structural information) always uses the full count. Rationale:
/// the structural gate rejects every non-link-shaped program before any
/// probe is spent, so within the gated path extra probes are defence in
/// depth only — and fixed-count 3-probe hardening measured a p=32 cost
/// (panel v3 coupled_tanh p32 dropped from 2.012x/1.990x geomean/median to
/// 1.809x/1.788x, share>=2x 50% -> 10%, while the pooled p>=32 class held
/// at 2.18x/2.09x): two extra tape evaluations are a larger fraction of a
/// p=32 fit than of a p>=64 fit, whose LM steps saved are correspondingly
/// more expensive. Local paired-ratio sweep (`lininit2x` bin, coupled_tanh
/// p=32, 25 ms budget): forced 1/2/3 probes gave geomean
/// 2.50x/2.35x/2.21x (median 2.45x/2.31x/2.18x, share>=2x 100%/90%/90%), so
/// the low count is 1. The degenerate-design guard and the
/// `LIN_INIT_ACCEPT_RATIO` loss guard above are unchanged at every p.
pub const LIN_INIT_PROBES_FULL_P: usize = 64;
pub const LIN_INIT_PROBES_LOW: usize = 1;
pub const LIN_INIT_PROBES_FULL: usize = 3;

// Linear algebra (`linalg`).

/// Singular values below this × σ_max × max(m, n) count as zero (rank cut-off).
pub const RANK_RTOL: f64 = f64::EPSILON;
/// Convergence tolerance passed to nalgebra's SVD.
pub const SVD_EPS: f64 = f64::EPSILON;
/// Iteration cap passed to nalgebra's SVD.
pub const SVD_MAX_ITERS: usize = 10_000;
/// An SVD is accepted if A·V = U·Σ holds to this many ε × max(m, n) × max|A|.
pub const SVD_CHECK_EPS: f64 = 32.0;
/// Sweep cap of the one-sided Jacobi SVD fallback.
pub const JACOBI_MAX_SWEEPS: i32 = 60;
/// Jacobi skips a column pair whose dot product is within this many ε of orthogonal.
pub const JACOBI_ORTHO_EPS: f64 = 8.0;
/// The normal-equations fast path needs min/max Cholesky pivot above this ratio.
pub const FAST_PATH_PIVOT_RATIO: f64 = 1e-2;
/// The normal-equations linear fit needs min/max Cholesky pivot above this ratio.
pub const NORMAL_PIVOT_RATIO: f64 = 1e-5;

// Expressions and special functions (`expr`, `special`).

/// Constant integer exponents up to this magnitude become repeated multiplication (powi).
pub const POWI_MAX: f64 = 64.0;
/// erfcx(x) switches from exp(x²)·erfc(x) to the continued fraction at this x.
pub const ERFCX_CF_FROM: f64 = 2.0;
/// Terms of the erfcx continued fraction (full precision for x ≥ `ERFCX_CF_FROM`).
pub const ERFCX_CF_TERMS: i32 = 80;
/// From this x the erfcx continued fraction converges in `ERFCX_CF_SHORT_TERMS` terms.
pub const ERFCX_CF_SHORT_FROM: f64 = 8.0;
/// Terms of the erfcx continued fraction for x ≥ `ERFCX_CF_SHORT_FROM`.
pub const ERFCX_CF_SHORT_TERMS: i32 = 12;
