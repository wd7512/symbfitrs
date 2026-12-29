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
/// When every y is below this, the `exact` and `xtol` limits scale with the largest.
pub const SMALL_Y: f64 = 1e-8;
/// Share of the loss a restart must remove before its status replaces the first one.
pub const REAL_GAIN: f64 = 1e-6;
/// Two losses this close, as a difference in RMS residual over the spread of y, are the same.
pub const SAME_FIT: f64 = 1e-10;
/// Share of the variance of y a model with jumps may leave unexplained before more starts are tried.
pub const GOOD_FIT: f64 = 0.1;
/// Residuals this small, over the RMS of y, are rounding.
pub const Y_ROUNDING: f64 = 1e-14;
/// A parameter past this times 1 + the RMS of y can hide rounding in the linear solve. Smaller
/// ones are not checked. With y near 1 their rounding is about 1e-12 of it, but data near 1e-12
/// can still get a loss that is somewhat too low.
pub const HUGE: f64 = 1e4;
/// A reported RMS residual this close to the true one, relatively, needs no new fit. Rounding
/// alone moves it by 4e-4 at huge parameters, which must not start one on some CPUs only.
pub const CLOSE: f64 = 1e-2;
/// One this close was no false claim, so the status stands unless the new fit is better.
pub const NEAR: f64 = 0.1;
/// Evaluations per parameter for that new fit.
pub const PARTS_NFEV: usize = 100;
/// Relative step for asking whether a parameter of a converged square root fit changes any prediction.
pub const NUDGE: f64 = 0.01;
/// Damping above this multiple of the largest squared singular value means no step helps.
pub const LAMBDA_CEIL: f64 = 1e32;

// Linear algebra (`linalg`).

/// Singular values below this × σ_max × max(m, n) count as zero (rank cut-off).
pub const RANK_RTOL: f64 = f64::EPSILON;
/// A rank-deficient linear fit is solved again on scaled columns if one is shorter than this
/// share of the largest singular value.
pub const SCALE_GAP: f64 = 1e-3;
/// That answer must cut the residual to this fraction, or its huge parameters buy nothing.
pub const SCALE_GAIN: f64 = 0.99;
/// It must also be ahead by this share of the data's size, so that rounding can't decide.
pub const SCALE_NOISE: f64 = 1e-15;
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
/// Columns from which a factorisation uses the large-matrix kernels (`blocked`).
pub const LARGE_COLUMNS: usize = 64;
/// Columns from which the matrix multiply forms JᵀJ faster than a dot product per pair.
pub const GEMM_COLUMNS: usize = 36;
/// Rows copied out at a time for that multiply below [`LARGE_COLUMNS`], to hold no second J.
pub const GEMM_ROWS: usize = 256;
/// Parameters from which Jacobian tails that would underflow are zeroed: below, looking costs
/// more than it saves.
pub const ZERO_TAILS_PARAMS: usize = 32;
/// Rows of a column looked at for such a tail.
pub const ZERO_TAILS_SAMPLES: usize = 16;
/// Rank compression stops once every remaining column is this small next to the largest.
/// Near machine precision, so the rank cut-off of the SVD that follows still decides.
pub const COMPRESS_RTOL: f64 = 8.0 * f64::EPSILON;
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
