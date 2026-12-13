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
/// Phase-stop loss floor (`phase-stop` feature only, ignored otherwise): stop once the
/// reported loss is at or below this, instead of polishing to `LOSS_FLOOR`. Set 100x below
/// the strictest audited gate ref-0 target (`target_loss` 1e-16, bench/gate/workload.py),
/// leaving margin for denom conversion; bench strict is 1e-10.
pub const PHASE_LOSS_FLOOR: f64 = 1e-18;
/// Phase-stop relative tolerances (`phase-stop` only): looser ftol/xtol than `FTOL`/`XTOL`
/// (precedent: PR #200 loosened 1e-15 -> 1e-12 with S unchanged). Scale-free: stops when
/// steps/improvements are relatively tiny, irrespective of absolute loss scale.
pub const PHASE_FTOL: f64 = 1e-9;
/// Phase-stop `xtol` counterpart; see `PHASE_FTOL`.
pub const PHASE_XTOL: f64 = 1e-10;
/// Damping above this multiple of the largest squared singular value means no step helps.
pub const LAMBDA_CEIL: f64 = 1e32;

/// Lagged/inexact Jacobian (`lag-jac` only): after an exact Jacobian +
/// factorisation, up to `LAG_MAX` chord iterations reuse it with a fresh
/// gradient `J_old^T r_new` each time (acceptance always on true residuals).
/// Refreshed exactly when `sse <= floor * LAG_NEAR_MULT` (loss ~1e-18 at the
/// default floor, 100x below the 1e-16 gate target), the last accepted step
/// was relatively tiny, or the last step's actual/predicted reduction `rho`
/// was poor; a lagged trial that exhausts damping retries exact instead of
/// stalling.
#[cfg(feature = "lag-jac")]
pub const LAG_MAX: usize = 3;
#[cfg(feature = "lag-jac")]
pub const LAG_NEAR_MULT: f64 = 1e14;
#[cfg(feature = "lag-jac")]
pub const LAG_NEAR_STEP_REL: f64 = 1e-6;
#[cfg(feature = "lag-jac")]
pub const LAG_MIN_RHO: f64 = 0.1;
/// Minimum `m*n` work for lagging: below it the Jacobian tape is cheaper
/// than the fresh-gradient matvec bookkeeping around it.
#[cfg(feature = "lag-jac")]
pub const LAG_MIN_WORK: usize = 64;

/// Powell dogleg trust region (`dogleg` only): replaces LM damping with a
/// radius `Delta` in the column-scaled step space. The trial step follows
/// the dogleg path Cauchy point -> Gauss-Newton point, truncated at
/// `||step|| = Delta`; acceptance is still true residual decrease, and
/// `rho = actual / predicted reduction` drives the radius: grow 2x when
/// `rho > DOGLEG_RHO_HIGH` at the boundary, halve on a poor accepted step
/// (`rho < DOGLEG_RHO_LOW`), shrink 4x on a rejected trial. Radius collapse
/// itself is not the exhaustion test: the loop's existing tiny-step check
/// (`xtol * (xtol + ||x_scaled||)`, at least `XTOL^2`) terminates a collapsed
/// radius as converged exactly as it terminates a huge-`lambda` LM step, so
/// a radius counts as exhausted (stalled) only if it underflows or goes
/// non-finite; an absolute floor would stall essentially-exact fits whose
/// scaled iterate norm makes the tiny-step threshold far smaller.
#[cfg(feature = "dogleg")]
pub const DOGLEG_RHO_LOW: f64 = 0.25;
#[cfg(feature = "dogleg")]
pub const DOGLEG_RHO_HIGH: f64 = 0.75;
#[cfg(feature = "dogleg")]
pub const DOGLEG_SHRINK: f64 = 0.25;
#[cfg(feature = "dogleg")]
pub const DOGLEG_GROW: f64 = 2.0;
#[cfg(feature = "dogleg")]
pub const DOGLEG_RADIUS_MAX: f64 = 1e12;

/// Row-sketch screening (`sketch-trial` feature only): trial residuals are first
/// evaluated on every `SKETCH_STRIDE`-th row (offset 0, no RNG) and a trial is
/// rejected without a full evaluation only when the scaled subset SSE exceeds
/// the current full SSE by more than `SKETCH_MARGIN`. For Gaussian residuals
/// the subset-SSE estimator has relative std ~sqrt(2/m_sub) (0.04 at
/// m=5000/q=4, 0.09 at m=1024); smooth-residual correlation shrinks the
/// effective sample further, hence the deliberately coarse margin of 2x.
/// Only problems with at least `SKETCH_MIN_M` rows get a subset tape (the
/// one-off bind must be amortised over enough full evaluations).
#[cfg(feature = "sketch-trial")]
pub const SKETCH_STRIDE: usize = 4;
#[cfg(feature = "sketch-trial")]
pub const SKETCH_MIN_M: usize = 1024;
#[cfg(feature = "sketch-trial")]
pub const SKETCH_MARGIN: f64 = 1.0;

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
