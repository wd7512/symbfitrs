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

/// LM damping-schedule sweep (`lm-damping` only; default build never sees
/// these). The shipped baseline is: `lambda = tau * smax^2` initially,
/// on accept `lambda *= max(1/3, 1-(2rho-1)^3)`, on reject
/// `lambda *= growth; growth *= 2` with `growth` reset to 2 on accept.
/// The sweep variants are expressed in `solvers::core::LmDampPolicy`,
/// driven by the constants below (Marquardt classic factors, Nielsen's
/// `nu` cap, growth/shrink knobs). `LMDAMP_NU_CAP = 2^10` is Nielsen's
/// usual cap on the reject multiplier.
#[cfg(feature = "lm-damping")]
pub const LMDAMP_ACCEPT_FLOOR: f64 = 1.0 / 3.0;
#[cfg(feature = "lm-damping")]
pub const LMDAMP_SHRINK_FLOOR_LOOSE: f64 = 0.1;
#[cfg(feature = "lm-damping")]
pub const LMDAMP_GROWTH_START: f64 = 2.0;
#[cfg(feature = "lm-damping")]
pub const LMDAMP_GROWTH_CAP4: f64 = 4.0;
#[cfg(feature = "lm-damping")]
pub const LMDAMP_NU_CAP: f64 = 1024.0;
#[cfg(feature = "lm-damping")]
pub const LMDAMP_MARQUARDT: f64 = 10.0;
#[cfg(feature = "lm-damping")]
pub const LMDAMP_RESET_AFTER: usize = 3;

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
/// Radius-growth tuning (`dogleg` only, round-3 sweep; see
/// `solvers::core::TrustRegion`). `DOGLEG_CAP_FACTOR` caps the radius at
/// that multiple of the initial radius `Delta0` (the first Cauchy-point
/// norm). Growth requires `DOGLEG_GROW_CONSEC` consecutive
/// boundary-limited steps with `rho > DOGLEG_RHO_HIGH`. The valley guard
/// (off when `DOGLEG_VALLEY_MULT == 0`) shrinks a trial whose scaled step
/// exceeds `DOGLEG_VALLEY_MULT` times the median of the last
/// `DOGLEG_VALLEY_WINDOW` accepted scaled step norms (once at least
/// `DOGLEG_VALLEY_MIN_HIST` are recorded); `DOGLEG_VALLEY_PRE` selects
/// checking before the trial evaluation (post-evaluation otherwise).
///
/// Measured default (dogbench, sinmix p=10 crawl class): standard
/// unbounded growth reaches `4 * Delta0` on the far case in its first
/// two steps and converges to a grid-alias point (loss 2.4e-15, param
/// err 208, gate fail), while the near crawl never exceeds `2 * Delta0`.
/// A cap of `3 * Delta0` leaves the near trajectory bit-identical
/// (166 steps, gate PASS) and makes the far case gate-PASS in 145 steps;
/// caps 1/1.5/2/2.5 also pass that far case but disturb more of the
/// other dogbench cases, and a cap of 4 is identical to unbounded there.
#[cfg(feature = "dogleg")]
pub const DOGLEG_CAP_FACTOR: f64 = 3.0;
#[cfg(feature = "dogleg")]
pub const DOGLEG_GROW_CONSEC: usize = 1;
#[cfg(feature = "dogleg")]
pub const DOGLEG_VALLEY_MULT: f64 = 0.0;
#[cfg(feature = "dogleg")]
pub const DOGLEG_VALLEY_WINDOW: usize = 5;
#[cfg(feature = "dogleg")]
pub const DOGLEG_VALLEY_MIN_HIST: usize = 3;
#[cfg(feature = "dogleg")]
pub const DOGLEG_VALLEY_PRE: bool = false;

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

/// Anderson acceleration of the accepted-LM-step sequence (`anderson` only):
/// after an accepted LM step the last pairs `(x_i, G(x_i))` (G = one LM step)
/// are kept, and a constrained least-squares extrapolation
/// `min ||sum alpha_i (G(x_i) - x_i)||` s.t. `sum alpha_i = 1` proposes
/// `sum alpha_i G(x_i)`, accepted only on a strict true-SSE decrease (the LM
/// rule). It targets many-step valley crawls (thousands of tiny steps); the
/// `MIN_STEPS` gate keeps few-step fits on the untouched path. Safeguards:
/// history cleared on an Anderson accept (the map sequence breaks) and on
/// `MAX_REJECTS` consecutive rejects (plus a cooldown), coefficient/jump caps,
/// Gram-eigenvalue truncation in the extrapolation solve, and no Anderson
/// at all for bounded runs. On an accept, damping follows the extrapolated
/// step's rho (Nielsen update on its model-predicted reduction), resetting
/// lambda when that prediction is unusable; see `solvers::core`.
#[cfg(feature = "anderson")]
pub const ANDERSON_K_MAX: usize = 5;
/// Pairs required before the first proposal (2 differences minimum).
#[cfg(feature = "anderson")]
pub const ANDERSON_MIN_PAIRS: usize = 3;
/// Accepted LM steps before Anderson engages (few-step fits never reach it).
#[cfg(feature = "anderson")]
pub const ANDERSON_MIN_STEPS: usize = 16;
/// Minimum accepted LM steps between extrapolation solves/evaluations
/// (paces both attempts and safeguard skips, whose LS solve is the cost).
#[cfg(feature = "anderson")]
pub const ANDERSON_EVERY: usize = 8;
/// Accepted steps suppressed after the reject-streak clear.
#[cfg(feature = "anderson")]
pub const ANDERSON_COOLDOWN: usize = 16;
/// Consecutive rejected extrapolations that clear the history.
#[cfg(feature = "anderson")]
pub const ANDERSON_MAX_REJECTS: usize = 2;
/// Gram eigenvalues below this fraction of the largest are truncated (the
/// differences of a near-geometric crawl are almost collinear by design).
#[cfg(feature = "anderson")]
pub const ANDERSON_RANK_RTOL: f64 = 1e-12;
/// Cap on `sum |alpha_i|`. Measured on the crawl cases: useful stationary
/// extrapolations have `sum |alpha|` of order 1-20, while valley crawls
/// demand 1e2-1e5 (near-unit contraction rate) and their candidates were
/// uniformly SSE-uphill, so the cap turns them into no-evaluation skips.
#[cfg(feature = "anderson")]
pub const ANDERSON_MAX_ALPHA_SUM: f64 = 100.0;
/// Cap on the extrapolated jump, as a multiple of the last scaled LM step.
#[cfg(feature = "anderson")]
pub const ANDERSON_MAX_JUMP_MULT: f64 = 1e4;
/// Proposal skipped (no evaluation spent) unless the least-squares model
/// predicts the fixed-point residual `||G(x)-x||` to shrink by at least this.
#[cfg(feature = "anderson")]
pub const ANDERSON_PRED_RATIO: f64 = 0.9;

/// Spectral start gate (`spectral-init` only): the ESPRIT/Prony estimator
/// runs only when the parameter count is in [SPECTRAL_MIN_P, SPECTRAL_MAX_P].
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
#[cfg(feature = "spectral-init")]
pub const SPECTRAL_MIN_P: usize = 2;
#[cfg(feature = "spectral-init")]
pub const SPECTRAL_MAX_P: usize = 10;

/// Spectral-start loss pre-gate (`spectral-init` only): the estimator runs
/// only when the caller's start is likely bad, i.e. when
/// `loss(theta0) > SPECTRAL_PREGATE_RATIO * var(y_eff)` (one residual eval,
/// shared with the struct-init pre-gate when both features are on).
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
/// non-finite loss at theta0 always runs the estimator.
#[cfg(feature = "spectral-init")]
pub const SPECTRAL_PREGATE_RATIO: f64 = 1e-4;

/// Cheap small-`m` Prony path (`spectral-init` only): at or below this many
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
#[cfg(feature = "spectral-init")]
pub const PRONY_CHEAP_MAX_M: usize = 64;

/// Exp-like kind routing (`spectral-init` only): before choosing between
/// ESPRIT (sin) and Prony (exp), the driver scores the data shape in O(m):
/// a baseline (median of the pooled first/last `SPECTRAL_EXP_LIKE_ENDS`
/// samples) is removed and the residual's sign changes counted, and the
/// sign changes of the first differences (direction changes / extrema)
/// counted. Data is `exp_like` when crossings <=
/// `SPECTRAL_EXP_LIKE_MAX_CROSSINGS` and extrema <=
/// `SPECTRAL_EXP_LIKE_MAX_EXTREMA`; then a validated Prony estimate is
/// tried first (see `spectral::spectral_estimate`), otherwise ESPRIT runs
/// first as before. Routing needs `k >= 2` declared terms: the `k == 1`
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
#[cfg(feature = "spectral-init")]
pub const SPECTRAL_EXP_LIKE_ENDS: usize = 5;
#[cfg(feature = "spectral-init")]
pub const SPECTRAL_EXP_LIKE_MAX_CROSSINGS: usize = 2;
#[cfg(feature = "spectral-init")]
pub const SPECTRAL_EXP_LIKE_MAX_EXTREMA: usize = 1;

/// Linearisation-start gate (`lin-init` only): the probe runs only when the
/// parameter count is at least `LIN_INIT_MIN_P`. Measured on panel v3
/// (25 ms, ungated equal-weight geomean 0.705x): the probe cost dominates
/// sub-0.2 ms fits (e.g. synthetic linear 0.363x, most small-p families
/// 0.5-0.7x), while coupled_tanh at p>=32 is the measured winner (panel
/// detail geomeans p32 1.833x, p64 1.770x, p99 2.033x; group total-wall
/// 1.947x) because the LM steps it saves on large models outweigh the
/// probes. Gating at p>=16 keeps the probe only where that trade pays and
/// leaves smaller models' starts untouched (the loss guard below the gate
/// is unchanged for gated-in candidates). Independently of `p`, a purely
/// linear model (every parameter linear, i.e. no nonlinear parameters)
/// never probes: the linear route solves it exactly from any start, and
/// probing measured 3.62x slower on purely linear PSTR problems (panel
/// v4) — the structural gate passes such a program as `Identity`, so the
/// skip is applied before the probe in the driver (`lin_init_eligible`).
#[cfg(feature = "lin-init")]
pub const LIN_INIT_MIN_P: usize = 16;

/// Linearisation-start loss guard (`lin-init` only): a candidate replaces
/// the caller's start only when its initial loss is at most this fraction
/// of the start's loss (and strictly below it). Calibrated on the compact
/// synthetic suite (seed 42): genuine coupled_tanh p>=32 candidates
/// (analytic atanh-LS proxy for the CGLS candidate, 60 near+far cases)
/// have initial-loss ratios <= 9.0e-28, while the measured false accept
/// (sigmoid clamp collapse on sin_mixture p32 far starts, candidate =
/// zero vector) had ratios 0.123..0.912 on the 9 lost cases. 1e-6 sits
/// ~22 orders of magnitude above the genuine worst case and ~5 below
/// the false-accept best case; the structural gate in `lininit` is the
/// primary defence and this ratio is defence in depth for any candidate
/// shape that reaches the guard.
#[cfg(feature = "lin-init")]
pub const LIN_INIT_ACCEPT_RATIO: f64 = 1e-6;

/// Linearisation-start affinity-probe counts (`lin-init` only): a
/// structurally gated fit (`Only(link)`, the driver path) checks
/// affinity at `LIN_INIT_PROBES_LOW` pseudo-random probe below
/// `LIN_INIT_PROBES_FULL_P` parameters and at `LIN_INIT_PROBES_FULL`
/// probes at/above it; the legacy black-box `Any` path (no structural
/// information) always uses the full count. Rationale: the structural
/// gate rejects every non-link-shaped program before any probe is
/// spent, so within the gated path extra probes are defence in depth
/// only — and fixed-count 3-probe hardening measured a p=32 cost
/// (panel v3 coupled_tanh p32 dropped from 2.012x/1.990x geomean/
/// median to 1.809x/1.788x, share>=2x 50% -> 10%, while the pooled
/// p>=32 class held at 2.18x/2.09x): two extra tape evaluations are a
/// larger fraction of a p=32 fit than of a p>=64 fit, whose LM steps
/// saved are correspondingly more expensive. Local paired-ratio
/// sweep (`lininit2x` bin, coupled_tanh p=32, 25 ms budget): forced
/// 1/2/3 probes gave geomean 2.50x/2.35x/2.21x (median 2.45x/2.31x/
/// 2.18x, share>=2x 100%/90%/90%), so the low count is 1. The
/// degenerate-design guard and the `LIN_INIT_ACCEPT_RATIO` loss
/// guard above are unchanged at every p.
#[cfg(feature = "lin-init")]
pub const LIN_INIT_PROBES_FULL_P: usize = 64;
#[cfg(feature = "lin-init")]
pub const LIN_INIT_PROBES_LOW: usize = 1;
#[cfg(feature = "lin-init")]
pub const LIN_INIT_PROBES_FULL: usize = 3;

/// Structural-start loss pre-gate (`struct-init` only): the estimator runs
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
#[cfg(feature = "struct-init")]
pub const STRUCT_INIT_PREGATE_RATIO: f64 = 0.01;

/// Sortedness-aware kernel dispatch (`order-policy` only): at bind time each
/// data column is sampled over at most this many strided adjacent pairs; the
/// column's monotonicity statistic is the larger of the ascent/descent counts
/// over the strict (non-tie) sampled comparisons. Below
/// `ORDER_POLICY_MONO_THRESHOLD` the bound runs branchless Sin/Cos/Exp kernels
/// (libm degrades ~3x on shuffled arguments but ties the kernels at
/// mono >= 0.99; bench/trigexplore/micro/src/bin/sortedness.rs). Columns shorter
/// than `ORDER_POLICY_MIN_M` never trigger kernel mode (detection is not
/// amortised and libm branch prediction dominates at small m).
#[cfg(feature = "order-policy")]
pub const ORDER_POLICY_SAMPLE_PAIRS: usize = 512;
#[cfg(feature = "order-policy")]
pub const ORDER_POLICY_MONO_THRESHOLD: f64 = 0.99;
#[cfg(feature = "order-policy")]
pub const ORDER_POLICY_MIN_M: usize = 64;

/// Structural-start work gate (`struct-init` only): skip the estimator
/// when `m * p < STRUCT_INIT_MIN_WORK`. Measured on the bench sets
/// (work ranges: panel/frontier shapes 384-768, XPS k<=3 1405-31994,
/// Stringer DG 8560): any threshold that bites on the shapes sets
/// (>=384) skips far-start frontier rescues indistinguishably from
/// panel fits, because estimator cost is driven by pattern-search
/// evaluations on a 256-point subsample, not by m*p. Shipped disabled
/// (0 = never skip on work alone); the loss pre-gate above is the
/// mechanism that separates already-good starts.
#[cfg(feature = "struct-init")]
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
