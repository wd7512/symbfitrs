# Changelog

Changes to the installed `symbfitrs` package. The benchmark in `bench/` is not shipped and is
not listed here.

## Unreleased

- Faster variable-projection fits (about 3–10% for small and medium models, 1–3% at ~100
  parameters): the projected Jacobian selects rank-deficient directions before forming the range
  basis, forms `Q` with nalgebra's per-reflector signs so rank-deficient Φ keeps the correct span,
  and unbounded Levenberg–Marquardt fits scale the Jacobian in place instead of copying it.
- Faster tall least-squares factorisations: the LM/varpro solve forms `AᵀA`, Cholesky-factorises
  it and solves the damped system directly, instead of Householder QR followed by an SVD of the
  triangular factor. A healthy Cholesky pivot spread is required; one-, two- and three-column
  factors also take it, with one step of iterative refinement against the original matrix. Wide,
  rank-deficient or poorly conditioned matrices keep the rank-revealing QR→SVD path, so
  truncation and fallback behaviour are unchanged, and the refined small fits recover the
  certified NIST solutions. The normal path also drops a retained copy of `A`, three redundant finiteness
  passes and a repeated `Aᵀr` product, removes a few per-trial vector temporaries from the LM
  loop, and lets the projected-Jacobian factorisation report finiteness instead of rescanning
  `J`; the full-solver LM path likewise detects a non-finite Jacobian in its scaling pass, and
  the gradient test reuses the scaled column norms and `√SSE` rather than rescanning every
  Jacobian column and the residual. With four or more linear parameters, variable projection
  also binds a nonlinear-only Jacobian tape, so its Jacobian no longer evaluates the full-model
  and linear-derivative outputs.
- Against the pre-change tree the nine-case quick microbenchmark drops from about 70 ms to
  2.9 ms (24×; 7.6–8.0× per evaluation, 2241 → 747 evaluations), and the 18-fit quick package
  suite from 14.1 ms to 8.4 ms of total fit time (1.7×; median fit 0.66 ms → 0.21 ms, 3.2×). On the real
  suites: NIST stays at 100% success with median LRE 10.1 and 1.9× the fits/s; MGH multi-start
  success rises from 97%/94% to 100%/100%; FitBenchmarking reaches 99%/97% success with 1.6× the
  fits/s; the large synthetic sweep clears 1.6× as many fits per second (≈300 → 470), and its
  1 ms convergence rises from 84% to 94% (97% by 5 ms).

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
