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

/// Structural-start loss pre-gate: the estimator runs
/// only when the caller's start is likely bad, i.e. when
/// `loss(theta0) > STRUCT_INIT_PREGATE_RATIO * var(y_eff)` (one residual
/// eval, reused by the loss guard). Calibrated on the XPS suite (72
/// k<=3 pairs, strict target 1e-6): with the variance scale the rescued
/// cases (struct-only strict successes, 47) have `loss/var` min 0.0237,
/// median 1.01, while already-solved (base strict successes, 25) have
/// min 0.0022, median 0.88 (bothOK) / 0.58 (base-only) — the tails
/// overlap heavily, because the XPS floor sits at the noise level so a
/// start can be loss-mediocre yet LM-convergent. The mean(y^2) scale is
/// worse than useless there (rescued median 0.017 < bothOK median 0.047:
/// high-offset spectra compress every ratio to the floor ratio ~6e-4).
/// Ratio 0.01 sits 2.4x below the smallest rescued XPS ratio and 84x
/// below the smallest shapes-frontier rescued ratio (0.84, all far
/// starts), so no measured rescue is skipped; it does skip the estimator
/// on noise-free near starts (57/100 panel-shapes near cases have
/// ratio <= 0.01, 0/64 far). Raising it to 0.1 measured strictly worse
/// (skips 3/47 rescued XPS pairs, strict successes 61 -> 59, total wall
/// up because the skipped rescues crawl from the caller's start) —
/// rejected: no lost case outranks the estimator floor. A non-finite
/// loss at theta0 always runs the estimator.
pub const STRUCT_INIT_PREGATE_RATIO: f64 = 0.01;

/// Structural-start work gate: skip the estimator
/// when `m * p < STRUCT_INIT_MIN_WORK`. Measured on the bench sets
/// (work ranges: panel/frontier shapes 384-768, XPS k<=3 1405-31994,
/// Stringer DG 8560): any threshold that bites on the shapes sets
/// (>=384) skips far-start frontier rescues indistinguishably from
/// panel fits, because estimator cost is driven by pattern-search
/// evaluations on a 256-point subsample, not by m*p. Shipped disabled
/// (0 = never skip on work alone); the loss pre-gate above is the
/// mechanism that separates already-good starts.
pub const STRUCT_INIT_MIN_WORK: usize = 0;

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
