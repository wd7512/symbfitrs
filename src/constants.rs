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

/// Structural-start loss pre-gate for the proven kinds (single bare peak,
/// am_carrier, chirp): the estimator runs only when the caller's start is
/// likely bad, i.e. when `loss(theta0) > STRUCT_INIT_PREGATE_RATIO *
/// var(y_eff)` (one residual eval, reused by the loss guard). Calibrated
/// on the panel-v4 workload: shapes-frontier rescued cases (34, all far
/// starts) have `loss/var` min 0.843 (chirp/6/far; next 0.856, 0.871),
/// while panel near starts of the proven families sit mostly below 0.6
/// (lorentzian/pseudo_voigt/chirp near cases are all ≤0.25 by ratio
/// except chirp/7/far at 0.639; am_carrier near median 0.48, and the two
/// am_carrier STC cases sit at 0.478/0.549). Ratio 0.75 sits 1.12x below
/// the smallest frontier rescue, so no measured rescue is skipped, and
/// it spares the estimator where 0.6 did not: chirp/7/far (panel, ratio
/// 0.639) paid a 1.4x hosted-STC tax for an estimator run whose LM
/// trajectory (5 steps) only matched the 7-step plain fit. At 0.01
/// those near fits paid a ~5x estimator tax (0.014 ms base vs 0.08 ms
/// with the estimator run; hosted STC at ratio 0.25 measured
/// M=0.97314, a timing-gate fail, driven by the two am_carrier STC
/// cases at 2.4-2.7x).
/// The earlier XPS-based calibration of 0.01 no longer applies here: XPS
/// sums are multi-peak kinds and use `STRUCT_INIT_MULTIPEAK_RATIO`
/// instead (their rescued/already-solved `loss/var` tails overlap
/// heavily at the noise floor). A non-finite loss at theta0 always runs
/// the estimator (above the work floor in [`STRUCT_INIT_MIN_WORK`]).
pub const STRUCT_INIT_PREGATE_RATIO: f64 = 0.75;

/// Work floor for staging at all, applied to every kind before any
/// clone, residual eval or estimator run: fits with `m * p` below this
/// never stage structural starts. The estimator carries a fixed cost
/// (smoothing/grid searches plus candidate evals, ~25 µs measured on
/// gauss-exact-fba at m=100, p=3, work 300 — against an 18 µs whole
/// base fit converging in 9 steps, a 2.4x hosted-STC tax) while a
/// converging LM fit at this work costs at most ~20 µs, so the
/// estimator cannot pay for itself there; below the floor the fit follows
/// the plain trajectory exactly. Panel v4 sets the bounds: every
/// measured frontier rescue (34 shapes cases, work 512-640) clears the
/// floor, gauss-exact (work 300) does not, and synthetic-gaussian
/// shapes (work 384) sit exactly on it. The floor separates estimator
/// *cost* from fit *value* only where the two no longer overlap: shapes
/// near and far starts share work 512-640, so within that band the loss
/// pre-gate above (and the subsample skip below) decides instead.
pub const STRUCT_INIT_MIN_WORK: usize = 384;

/// Subsampled cheap pre-check: if the strided-subsample (~32 points)
/// `loss(theta0) / var(y_eff_sub)` is below this ratio, skip the full
/// residual eval and the estimator entirely. At 0.25 (one third of the
/// proven pre-gate) a frontier rescue (full ratio ≥0.843 measured) would
/// need a >3.4x subsample underestimate to be skipped; near panel starts
/// (lorentzian/pseudo_voigt/chirp near ratios ≤0.05 typical) are covered
/// and save the ~5% full-eval tax, while am_carrier near starts (median
/// 0.48) fall through to the unchanged full eval path.
pub const STRUCT_INIT_SUBSAMPLE_SKIP_RATIO: f64 = 0.25;

/// Extended-pattern staging gate, stage 2 (only auto-applied under
/// feature `struct-init-extended`): growth kinds (gompertz/logistic)
/// require `loss(theta0) > STRUCT_INIT_EXTENDED_RATIO * var(y_eff)`
/// (start worse than the mean predictor). On panel v4 this runs the
/// estimator on 7% of soil cases and 0% of ecoli cases (max ratio 0.81),
/// suites where it measured no quality gain. See also
/// [`STRUCT_INIT_MULTIPEAK_RATIO`] and [`STRUCT_INIT_MIN_WORK`].
pub const STRUCT_INIT_EXTENDED_RATIO: f64 = 1.0;
/// Multi-peak kinds require a catastrophic start,
/// `loss(theta0) > STRUCT_INIT_MULTIPEAK_RATIO * var(y_eff)`. On panel
/// v4 no XPS case exceeds 1.55 and no Stringer double-gaussian case
/// exceeds 0.95, matching the measurement that the multi-peak estimator
/// gained no frontier case there (XPS 0/22, Stringer DG 0/81) while
/// taxing several panel fits by >10x to the budget deadline.
pub const STRUCT_INIT_MULTIPEAK_RATIO: f64 = 2.0;
/// Extended kinds accept the estimator candidate only on a strong
/// initial-loss improvement, `loss(candidate) <
/// STRUCT_INIT_EXTENDED_ACCEPT_RATIO * loss(theta0)` (proven kinds keep
/// the plain `<` guard): a marginal candidate can steer LM into a worse
/// basin even when its initial loss is lower.
pub const STRUCT_INIT_EXTENDED_ACCEPT_RATIO: f64 = 0.5;
/// Width guard: reject an estimator candidate whose any fitted peak
/// width (effective width: `exp(theta_w)` for log-widths) exceeds this
/// fraction of the data range. Measured on panel-v4 XPS: without the
/// guard, degenerate broad candidates cost 4 panel cases at 25 ms and
/// 2 at 500 ms to deadline crawls; with it panel S is preserved. Applies
/// to every peak kind, proven or extended.
pub const STRUCT_INIT_MAX_WIDTH_FRAC: f64 = 0.25;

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
