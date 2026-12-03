# Changelog

Changes to the installed `symbfitrs` package. The benchmark in `bench/` is not shipped and is
not listed here.

## Unreleased

- Compiling expressions is faster: differentiation reuses one node-indexed memo across parameters
  instead of allocating and growing a hash map for each parameter. Derivatives, tape structure and
  linear-parameter detection are unchanged.
- `Pool.fit_many` isolates malformed jobs as per-job error results, including invalid model,
  data, start and weight inputs. Bounds-name typo detection still applies when every model can
  be read.
- `expwerfc(a, b)` now compensates for rounding in `b²` when `a` nearly cancels it. This avoids
  errors of more than 20 orders of magnitude for large `b`; special-function edge cases and
  high-precision reference values now have regression coverage.
- `empirical_bayes` reports `posterior_cov` at the final MAP fits under the final estimated prior
  (before, it kept the last EM iteration's prior; failed fits reported zero). It is NaN when the
  final fit has no finite estimate or the final Jacobian/curvature is not finite; any fit with a
  finite estimate gets local curvature whatever its status ("deadline", "stalled", ...). Gaussian
  priors are factored directly from their covariance instead of inverting it first, so symmetric
  covariances near the floating-point limit and finite non-symmetric ones work; non-finite inputs
  get a clear error.
- Variable projection reuses linear-coefficient and iterative-refinement buffers between trials
  instead of allocating them on every residual evaluation. The solve remains bit-for-bit identical.
- Levenberg–Marquardt: gate-failing tall systems with `n >= 8`, or with `m >= 1024` and
  `n >= 4`, now use the rank-revealing SVD path instead of QR. Smaller and non-tall systems keep
  the cheaper QR path. LM's convergence floor is `1e-27` on the normalised loss, so noise-free
  fits stop before polishing round-off; Adam's floor is unchanged.
- `Pool.fit_many` wakes the caller as soon as the batch completes. Long batches continue to
  check for interrupts and report progress at the existing 20 ms interval.

- `Model.diagnose(x, y, result)` reports how well the data determine a fit's parameters: the
  Jacobian's numerical rank, its condition number with columns scaled to unit norm (so units
  alone do not count) and unscaled, the parameter combinations the data do not determine
  (`unidentified`, e.g. only `b + c` in `a*exp(-(b + c)*x)`), the covariance, standard errors
  and correlations (σ² = SSE / (m − rank) without weights, as `curve_fit`; weights are taken
  as 1/σ), and plain-language `warnings`. It takes the fit's `weights`, `bounds` (fixed and
  on-bound parameters are left out) and `prior` (its precision is added). It runs only when
  called; `fit`, `Pool.fit_many` and `FitResult` are unchanged.

Two fits that reported "converged" with a wrong answer are fixed; no API changes.

- Rank-deficient least-squares solves are correct again. nalgebra's SVD, used on the
  rank-revealing path, can return a factorisation that does not reconstruct an exactly
  rank-deficient matrix (zeros on the diagonal of the QR factor, e.g. proportional columns),
  so the linear solve was wrong: `i*(1*x1 + … + 10*x10)` reported SSE 7.26 instead of 4.63.
  Each SVD is now checked (`A V = U Σ`, one n × n product) and replaced by a one-sided Jacobi
  SVD when the check fails. The check also replaces nalgebra's closed-form 2 × 2 SVD where it
  loses accuracy (NIST MGH17 from start 1: 59 evaluations instead of 56, same optimum).
- Variable projection no longer stops at a rank-deficient basis. Where Φ(β) loses rank the
  projected problem is not differentiable and its Jacobian can vanish (`a*(1 - b**i)` from
  b = 1: Φ = 0, α = 0, "converged" at the start with loss 4.73 instead of 0). When variable
  projection ends at a rank-deficient Φ, LM on all parameters continues from the same fitted
  values, with the linear parameters that Φ does not determine taken from the start.
  Full-rank fits are unchanged.
- Against 0.1.3: NIST still 100% solved (54/54 fits; total fit time 4.6 → 4.4 ms, within
  noise). MGH success at 25 ms 90% → 92% (Beale, the rank-1 linear problem and one Biggs EXP6
  start now reach their minima); FitBenchmarking unchanged fit for fit.

Faster small fits, mainly through less fixed cost per fit and per iteration; no API changes.

- Levenberg–Marquardt no longer runs an SVD on every Jacobian the normal equations reject
  (square, ill-conditioned or rank-deficient Jacobians, the usual case on the MGH problems).
  It takes one Householder QR, J = Q R, and solves each damping value by a Givens sweep that
  folds √λ I into R (MINPACK's `qrsolv`), instead of QR followed by an SVD of R. The damping is
  still seeded from σmax(R), computed once per fit. The normal-equations path is unchanged, on
  flat buffers for up to 16 parameters (the generic matrix code cost more than the arithmetic).
- Tapes are bound to the data the first time they are evaluated: variable projection never
  binds the plain model tape, full LM never binds the separable one.
- Tape registers that depend on the parameters share buffer slots once their last reader has
  run, so a tape's buffer holds its static registers plus the live set instead of one slot per
  operation. A sum of m per-row terms (how the MGH problems are written) needed O(m²) memory
  to bind and stream through on every evaluation; it now needs O(m) beyond the data columns.
- Against the previous commit, median per-fit time to target (3–6 alternating runs per side):
  MGH 43 → 28 µs (per-case speed-up 1.5×; median time ratio MINPACK/symbfitrs 0.59 → 1.17 at
  the 1e-3 reduction target, 0.56 → 0.95 at 1e-7), NIST 31 → 30 µs, FitBenchmarking 58 → 54
  µs, synthetic sweep 114 → 89 µs (total 1.12 → 0.97 s). Success unchanged on NIST (100%),
  FitBenchmarking and the synthetic sweep; MGH 92.2% → 91.3% at 1e-3 (one Biggs EXP6 start,
  sensitive to round-off, stalls again), 84.5% at 1e-7 on both.

## 0.1.3 (2026-12-01)

Faster fits; no API changes. Results match 0.1.2 up to round-off (some fits take a different
path to the same optimum).

- Faster variable-projection fits (about 3–10% for small and medium models, 1–3% at ~100
  parameters): the projected Jacobian selects rank-deficient directions before forming the range
  basis, forms `Q` with nalgebra's per-reflector signs so rank-deficient Φ keeps the correct span,
  and unbounded Levenberg–Marquardt fits scale the Jacobian in place instead of copying it.
- Faster tall least-squares factorisations: the LM/varpro solve forms `AᵀA`, Cholesky-factorises
  it and solves the damped system directly, instead of Householder QR followed by an SVD of the
  triangular factor. The fast path needs a Cholesky pivot spread above 1e-5 for the
  variable-projection basis and 1e-2 for the LM step; anything worse, wide or rank-deficient
  keeps the rank-revealing QR→SVD path.
  Variable-projection linear coefficients get one step of iterative refinement against `A`.
  Varpro also binds a nonlinear-only Jacobian tape with four or more linear parameters, and
  the full-solver LM loop checks Jacobian finiteness in its scaling pass instead of rescanning.
- Against 0.1.2: NIST, MGH and FitBenchmarking success is unchanged fit for fit (226 fits), and
  NIST certified-parameter accuracy is unchanged (mean LRE change +0.05 digits, worst fit 6.6
  digits on both). Total fit time: NIST 9.2 → 7.6 ms, MGH 83.0 → 77.1 ms, FitBenchmarking
  37.7 → 25.7 ms. Quick microbenchmark: 1.0–5.5× per case, 32× on `sin32` (a shorter
  trajectory); `exp8` and `sin32` end at slightly higher round-off-level losses (2e-28, 4e-22).

## 0.1.2 (2026-11-30)

- Faster fits: the new options below cost nothing when unused, and fits with rejected steps do
  less work than in 0.1.1. Variable projection forms the basis of range(Φ) only at points where a
  Jacobian is taken, instead of at every trial point; unbounded fits allocate no bound vectors or
  active-set index lists; `Model.fit` converts a flat `p0` without NumPy and builds its
  `FitResult` directly. Results are unchanged.
- `symbfitrs.empirical_bayes(model, curves)`: fits one model to many curves with a shared Gaussian
  prior estimated from the curves (Laplace-approximation EM). Each curve is first fitted on its
  own (noise σ² = SSE / (m − p) unless weights are given); the prior starts from the median and
  MAD of those fits; then MAP refits (warm-started, on a `Pool`) alternate with updates of the
  prior's mean and covariance (including each curve's Laplace posterior covariance) until they
  settle. Returns `EmpiricalBayesResult` (prior, MAP fits, independent fits, σ, posterior
  covariances). The Laplace approximation overestimates the prior's spread when single curves
  barely identify their parameters.
- `empirical_bayes(..., init="pooled")` starts the prior, every MAP refit and each curve's noise
  level from one fit to all curves together: better when single curves are so short that their
  own fits are degenerate, worse when they are well determined (see `bench/eb.py`).
- `empirical_bayes` is robust to curves whose fits run off: each MAP refit starts from both the
  curve's previous estimate and the prior mean (the lower MAP objective is kept), and a curve
  whose Jacobian overflows takes the prior as its posterior covariance instead of poisoning the
  update with NaN. The docstring advises putting positive or sign-symmetric parameters (widths)
  on a log scale.
- `Model.fit` and `Pool.fit_many` take `prior=(mean, cov)`: a Gaussian prior as extra residual
  rows, giving the MAP estimate (with LM or Adam); variable projection is off with a prior.
- `Model.jacobian(x, params)`: ∂f/∂θ at every data point.
- `Model.fit` and `Pool.fit_many` take `method="adam"` (default `"lm"`) and `lr=` (default
  1e-3): a hand-written Adam (bias-corrected moments, β₁ = 0.9, β₂ = 0.999, ε = 1e-8) on every
  parameter, with exact gradients from the model's derivative tape. Every update counts as a
  step; bounds are kept by projecting each iterate into the box; a step that reaches a
  non-finite loss is undone and the learning rate halved. It stops on a zero gradient, the loss
  floor, `max_steps` or the budget. Variable projection is not used with Adam.
- `Model.fit` and `Pool.fit_many` take `bounds={name: (lo, hi)}` (`None` = unbounded on that
  side). An active-set Levenberg–Marquardt step keeps every iterate inside the box: a parameter on
  a bound is held there while its gradient points out of the box and released when it turns
  inward, and every start is moved into the box first. In `Pool.fit_many` each job uses the
  entries that name its own model's parameters, so one mapping serves a batch of different
  expressions; a name that matches no job raises ValueError. `lo == hi` fixes a parameter.
  Bounds replace clipping inside the expression, whose clipped region has zero gradient.
  Bounding a linear parameter turns variable projection off. Without bounds the solver path is unchanged.
- `p0` may be 2-D (one start per row) in `Model.fit` and `Pool.fit_many` jobs. Each start is
  fitted in turn with an equal share of the budget left when it begins; the lowest loss is kept,
  and the status, steps, history and trace are that start's. `FitResult.start_losses` and
  `FitResult.start_params` report every start, which shows whether the fit has more than one
  optimum. A 1-D `p0` behaves as before. The data are bound to the model once for all starts.
- `Model.profile(x, y, fix={name: grid, ...})` fits the model with the named parameters fixed at
  every point of a grid and returns the best loss and parameters at each point, for profile
  likelihoods and confidence intervals. One compile covers the whole grid (fixed parameters are
  passed as data), and the points run on a `Pool`.
- `Model.fit` and `Pool.fit_many` take `trace=True` and `max_steps=`. With `trace`, `FitResult.trace`
  holds the parameter vector (in `names` order) at step 0 (the start, with eliminated linear
  parameters already solved at it) and after every accepted update, shape `(steps + 1, n_params)`; rejected trials and residual or Jacobian evaluations do
  not count as steps. `max_steps=k` stops after `k` accepted updates with status `"max_steps"`;
  a capped run is a prefix of the uncapped trace. A converged, stalled or deadline result keeps
  the trace so far. `FitResult.steps` is the number of accepted updates. Both default to off,
  and then nothing is recorded.

## 0.1.1 (2026-11-27)

- `FitResult.history_ms` and `history_loss`: the best loss at the first evaluation and at each
  improvement, timed from the call like `time_ms`.
- `FitResult.n_nonfinite`: evaluations that gave a non-finite loss.
- `Model.predict(x, params)`.
- `Pool.fit_many` jobs can be `(model, x, y, p0, weights)`, and `model` can be a compiled
  `Model` with its own variables.
- Expressions: `atan2`, `wrap`, `step` and `expwerfc(a, b)`. A declared parameter named `pi`
  wins over the constant.
- Faster VarPro+LM steps: three redundant copies are skipped, with the same solver trajectories.

## 0.1.0 (2026-11-26)

First release: `compile`, `Model.fit` and `Pool.fit_many`, with wheels for Linux and macOS
(x86_64, aarch64).
