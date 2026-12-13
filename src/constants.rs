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

// Spectral starts (`spectral`).

/// Spectral start gate (default-on, structural): the ESPRIT/Prony
/// estimator runs only for compile-time-detected mixture programs
/// (`spectral::detect_mixture`) whose parameter count is in
/// [SPECTRAL_MIN_P, SPECTRAL_MAX_P]. Non-mixtures (incl. XPS widths)
/// are rejected at compile time and pay nothing per fit.
/// Measured on the compact synthetic suite (25 ms): p=8 mixtures gain
/// 6.5-28x and rescue wrong-basin starts; p=2 uses the cheap K=1 estimators
/// (~2 us, vs ~0.02 ms for the full Hankel path that measured a 0.20x
/// median wall ratio) and keeps its wrong-basin rescues at ~unit wall
/// ratio; estimator cost grows sharply with the number of declared
/// frequencies/rates above the window (p=99 median wall ~72 ms with the
/// full path, budget blown, 0/20 solved). The upper bound is 10, not 16: a
/// window sweep (p=2..16, sin/exp mixtures) measured p8/p10 as strong 2x
/// classes but p12 as a clean wall regression (ratio of medians 0.68-0.77,
/// zero rescues, estimator freq error median 1.28) and p14/p16 as zero
/// gate benefit (error > 1.2, p16 estimator refusals). Models outside the
/// window keep the caller's start unchanged.
pub const SPECTRAL_MIN_P: usize = 2;
pub const SPECTRAL_MAX_P: usize = 10;

/// Spectral-start loss pre-gate: the estimator runs
/// only when the caller's start is likely bad, i.e. when
/// `loss(theta0) > SPECTRAL_PREGATE_RATIO * var(y_eff)` (one residual eval).
/// Calibrated on the compact synthetic suite (`validate_suite.py`, class
/// p in 2..=10, 80 cases): with `rv = loss(theta0)/var(y_eff)`, the six
/// spectral-only strict rescues have rv >= 0.085 (median 2.5), while
/// already-good near starts span rv 7.4e-4..0.81 (median 0.07). The tails
/// overlap where it matters: exp-mixture p=8 cases whose loss already
/// explains >99% of the variance (rv 8.9e-4..7.1e-3) still crawl for
/// hundreds of LM steps from the caller's start and are sped up 25-50x by
/// the spectral start, so any ratio >= ~1e-3 skips measured crawl wins
/// (measured on this suite: ratio 0.01 drops pooled total-wall 17.6x ->
/// 7.3x, keeps all 6 rescues, and does not even improve the sin p=2 near
/// overhead pocket it targets, 0.84x -> 0.81x, because at m=64 the gate
/// eval + input clones cost about the K=1 estimator they replace). The
/// oracle ceiling for any loss-based gate on this suite is the ungated
/// arm itself (a perfect zero-cost gate gains ~+0.3% pooled). The shipped
/// ratio therefore sits ~9x below the smallest rv with a material
/// estimator win (8.9e-4) and 850x below the smallest rescued rv: the
/// gate fires only on starts that already explain all but ~0.01% of the
/// target variance, where no measured case needed the estimator. A
/// non-finite loss at theta0 always runs the estimator. The seeded
/// candidate is then accepted only when finite with initial loss
/// strictly below the caller's start loss (driver loss guard; measured
/// on panel v4 XPS spectra with width indices declared, where the
/// unconditional seed lost strict solves at up to ~250x slowdown;
/// the default-on driver additionally excludes that arm outright
/// by structural detection, so the estimator never runs there).
pub const SPECTRAL_PREGATE_RATIO: f64 = 1e-4;

/// Cheap small-`m` Prony path: at or below this many
/// samples, `prony_rates` tries a single rule-chosen stride (smallest power
/// of two >= `m/(4k)`, capped at 8, so the decimated sequence length lies in
/// `(2k, 4k]`) and drops the full-data `exp_mse` scoring; if that stride is
/// infeasible or yields fewer than `k` valid roots it falls through to the
/// full stride scan unchanged. Measured on Lanczos1-3 (m=24, k=3, real NIST
/// data and clean synthetics, m=24..64): estimator 8.2 us -> ~1.5 us
/// (m=24) and 15.4 us -> ~1.5 us (m=64), rate errors ~1e-11 relative on
/// clean data (vs ~1e-11 full-scan) and within 0.3% on the digit-rounded
/// Lanczos2/3 cases; net Prony-start fit speedup on Lanczos1-3 1.73x ->
/// 2.79x total-wall (bench bin `pronycheap`). Above the threshold the
/// estimator is a negligible fraction of fit wall, so the scan stays.
pub const PRONY_CHEAP_MAX_M: usize = 64;

/// Exp-like kind routing: before choosing between
/// ESPRIT (sin) and Prony (exp), the driver scores the data shape in O(m):
/// a baseline (median of the pooled first/last `SPECTRAL_EXP_LIKE_ENDS`
/// samples) is removed and the residual's sign changes counted, and the
/// sign changes of the first differences (direction changes / extrema)
/// counted. Data is `exp_like` when crossings <=
/// `SPECTRAL_EXP_LIKE_MAX_CROSSINGS` and extrema <=
/// `SPECTRAL_EXP_LIKE_MAX_EXTREMA`; then a validated Prony estimate is
/// tried first (see `spectral::spectral_estimate`), otherwise ESPRIT runs
/// first as before. Routing needs `k >= 2` detected terms: the `k == 1`
/// estimators are already cheap O(m) paths that self-reject the wrong
/// kind by fit residual, so there is no Hankel SVD to avoid there.
///
/// Why both counts (bench bin `kindroute`, suite generators, x in `[0,1]`
/// resp. span 1.15, 200 seeds/cell): on a unit span the sinusoid mixture
/// frequencies (<= 4*pi) produce only 1..5 baseline crossings -- about
/// 30-40% of sin cases have a single crossing, inside the exp range -- so
/// crossings alone do NOT separate the kinds (a `<= k` rule would misroute
/// most sin data to Prony). Direction changes do separate them there:
/// clean exp mixtures (positive or mixed-sign amplitudes, digit-rounded
/// Lanczos data included) are monotone or single-turn (extrema <= 1
/// in >= 98% of cases, median 0), while sin mixtures with `k >= 2`
/// have median 3 extrema (extrema <= 1 in only ~1-3% of cases). The pair
/// (crossings <= 2, extrema <= 1) keeps ~100% of suite/Lanczos exp data
/// and ~1% of sin data; and a misrouted sin case still cannot take the
/// Prony start, because the routed Prony attempt is accepted only when
/// every root passes the validity filter (`valid == k`, which complex
/// sinusoid roots essentially never do) -- it then falls back to ESPRIT,
/// at the cost of one wasted cheap stride solve. Driver-level (bin
/// `kindroute`, 25 ms, median wall): NIST Lanczos1-3 routed-spectral
/// vs base 2.70x total-wall (per-case 2.4-3.1x, gates 6/6 both arms),
/// vs 0.78x for the ESPRIT-first order it replaces (estimator ~28.6 us
/// of a ~36 us fit); synthetic exp mixtures m=24..64 pooled 11.9x.
pub const SPECTRAL_EXP_LIKE_ENDS: usize = 5;
pub const SPECTRAL_EXP_LIKE_MAX_CROSSINGS: usize = 2;
pub const SPECTRAL_EXP_LIKE_MAX_EXTREMA: usize = 1;
