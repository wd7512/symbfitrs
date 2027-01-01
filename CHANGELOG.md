# Changelog

Changes to the installed `symbfitrs` package. The benchmark in `bench/` is not shipped and is
not listed here.

## 0.5.6 (2027-01-01)

Large sums of peaks or other local terms with `bounds` or `step_limit` need far less memory and
time. The Python and Rust APIs are unchanged.

- **Bounds and step limits take the sparse solve** (issue 427), from 350 parameters, where they
  used to build the full Jacobian and could crash the process. Measured locally on one Intel
  machine: 600 bounded parameters on 20,000 points went from 2.9 s and 326 MB to 0.3 s and 41 MB,
  and 2,001 on 128,000 points from 126 s and 6.1 GB to 2.6 s and 53 MB, at the same loss. Such fits
  can differ from 0.5.5 by rounding, or take another path and end elsewhere, so compare them with
  a tolerance.
- **AMD.** Most of 0.5.4's slowdown on some sparse-type fits with about 140 to 320 parameters is
  gone; about 1% remains against 0.5.3. One fit with 401 parameters read about 10% slower than
  0.5.5 on one AMD EPYC 7763, though it does not run the code that fix changed.

**Still open:** other dense fits too big for memory can still crash the process (issue 427). That
includes fits with transforms, models with jumps or square roots, and large models that are not
sums of local terms.

Known problems are otherwise those listed under 0.5.4.

## 0.5.5 (2026-12-30)

Fixes an accuracy loss in 0.5.3 and 0.5.4. If you fit noisy data with either, upgrade. The Python
and Rust APIs are unchanged.

**The loss.** From 0.5.3 a fit could stop one step short of the least-squares optimum on noisy
data, still saying `converged`. Losses barely moved, but parameters were off by up to 3e-5
relative. Of the 362 fits in the noise suite, 306 reached the parameters to 1e-6 in 0.5.2 and only
249 in 0.5.3 and 0.5.4.

**The fix** (issue 414). The last step is taken again, and 305 of the 362 reach 1e-6. The one short
of 0.5.2 has Cauchy noise. Noisy fits therefore differ from 0.5.4 in their last digits.

What gets slower, against 0.5.4:

- Some noisy fits of models with a power, logarithm, square root, arcsine or arccosine, which now
  evaluate the last step: in local timing three such fits were 6 to 14% slower, and held-out
  noisy power-law fits 2.5%.
- Double-Gaussian fits of about 1,700 points (`stringer2019`): about 1%. Two hosted runs read
  1.2% and 0.7% slower, and the cause is not established.

Also: large sparse fits no longer reserve memory for a full Jacobian before fitting. A
2,000-parameter spline on 128,000 points drops from 13.6 GB to under 100 MB.

Known problems are those listed under 0.5.4.

## 0.5.4 (2026-12-30)

Overall speed is level with 0.5.3. The gain is on large sparse-type and mid-size fits, sums of
32 or more parameters, mostly on Intel processors. The Python and Rust APIs are unchanged, and
peak memory is level.

Faster, on Intel:

- In the hosted speed checks on Intel, measured one change at a time: large sparse-type fits 1.16
  and 1.25 times as fast, mid-size fits 1.09 and 1.02 times.
- Measured locally, on one Intel machine: sums of narrow peaks with 33 to about 300 parameters
  about 1.5 times as fast (about 2 times with the height inside the exponential), `erfc` edges with
  a few hundred parameters and overlapping fixed peaks of 36 to 64 heights about 1.2 to 1.3 times.

On AMD the gain is small. In the release run, on one hosted machine whose processor was not
recorded, some fits with 40 to 120 parameters were 1.1 to 1.2 times as fast, and most others
level. Fits with fewer than 32 parameters do the same work as before.

What gets slower:

- On AMD, some sparse-type fits with about 140 to 320 parameters read 1 to 4% slower.
- One fit with 401 parameters was 9% slower in the release run.

**Some results change**, from 32 parameters. Compare them with a tolerance, not digit by digit.

- Jacobian values too small to matter are now zero, and JᵀJ is formed by matrix multiply, so an
  answer can differ by rounding.
- A fit started far from the answer can take another path and end elsewhere, as often better as
  worse. Measured one change at a time: of 5,667 such starts on peaks, the first lost 81 that used
  to end right and gained 85. Of 3,200 random starts, the second ended 150 at a worse loss and 144
  at a better one. If such a fit gets worse, start closer or try several starts.
- Between 0.5.3 and 0.5.4, on 4,224 other starts, some of them far off, no solved fit was lost.

Known problems, also in 0.5.3:

- A fit whose first step leaps far away can stop there and still say `converged` (#314, #331). Try
  other starts, or `step_limit=10`.
- A start far from the data, such as `c` at 50 in `a*exp(-b*(x-c))+d`, can still say `converged` at
  a wrong answer (#379).
- The reported loss can still be wrong (#368) if the model has no linear term or no finite value,
  and somewhat too low for data around 1e-12 in size.
- Large fits can run past `budget_ms` (#349), from about 100 parameters.
- Formulas nested thousands of levels deep crash the whole process (#332), in Python and in Rust,
  soonest in a `Pool`.

## 0.5.3 (2026-12-29)

Mostly for large models and for formulas fitted once. The Python and Rust APIs are unchanged.

Faster, or less memory:

- Sums of 350 or more parameters whose terms are each zero away from their own data, such as hundreds
  of narrow peaks or a spline plus a peak: a sparse solve. At about 2,000 parameters, narrow peaks
  took 1.0 s instead of 38 s, and 1 MiB instead of 930 MiB. At 350 to 500 parameters, such sums took
  a tenth to a half of the time. These are Intel figures. On AMD the gain is smaller. Fits with
  bounds, transforms or `step_limit` don't use it.
- `compile`: about 25% less time for short formulas, and half or less for sums of 20 terms or more.
- Many fits stop one evaluation sooner, when the next step promises no improvement. That takes about
  8% off fits of large datasets and queues of small fits.
- Most other models with 100 or more parameters: about 1.05 to 1.3 times as fast.

**Some results change.** Compare them with a tolerance, not digit by digit.

- Any fit can stop one evaluation earlier, so its answer can differ by less than its tolerance.
- The sparse solve takes another path, so a large fit from a poor start can end at another minimum and
  still say `converged`. Of 240 such starts, 95 ended right against 92 before, but 11 that were right
  no longer are. If a large fit gets worse, start closer or try several starts.

What gets slower:

- Some large fits from poor starts run on, up to `budget_ms`, where they used to stop early at a wrong
  answer.

Known problems, also in 0.5.2:

- A fit whose first step leaps far away can stop there and still say `converged` (#314, #331). Try
  other starts, or `step_limit=10`.
- A start far from the data, such as `c` at 50 in `a*exp(-b*(x-c))+d`, can still say `converged` at
  a wrong answer (#379).
- The reported loss can still be wrong (#368) if the model has no linear term or no finite value,
  and somewhat too low for data around 1e-12 in size.
- Large fits can run past `budget_ms` (#349), from about 100 parameters.
- Formulas nested thousands of levels deep crash the whole process (#332), in Python and in Rust,
  soonest in a `Pool`.

## 0.5.2 (2026-12-29)

Speed and memory, mostly for models with sines or cosines, large models and long queues of fits. The
Python and Rust APIs are unchanged.

Faster, or less memory:

- Models with a sine or cosine: 1.15 to 1.35 times as fast from 100 points, and a few percent
  faster at 20.
- Large dense models: most of those tried with 1,000 to 2,000 parameters are 1.15 to 1.4 times as
  fast, and ratios of sums about level. Below 192 parameters nothing changes here.
- Sums of exponentials or sines on fewer than 72 points: a cheaper start estimate. Clean data takes
  about 10% less time, and 30 to 40% less near 70 points. Noisy data takes the same.
- `Pool.fit_many` copies a job's data when the job starts, not all of it up front. Queues used 6 to
  27% less memory at their peak.

What gets slower:

- Some clean sums of four exponentials at 64 points: 5 to 11%, or about 5 us. The cheaper estimate
  fails when terms are hard to tell apart. Most such sums are faster, by about a quarter on average.
- One model with 200 parameters: about 20%, or 7 to 9 ms, because it needs a few more steps.

Models with a sine or cosine, sums of exponentials or sines on few points, and models with 192 or
more parameters can give results that differ in the last digits. Rarely, a fit then takes
other steps and ends at a slightly different answer. Compare results with a tolerance, not digit by
digit.

The sine and cosine come from fdlibm, whose notice ships as `LICENSE-fdlibm`.

Known problems, also in 0.5.1:

- A fit whose first step leaps far away can stop there and still say `converged` (#314, #331). Try
  other starts, or `step_limit=10`.
- A start far from the data, such as `c` at 50 in `a*exp(-b*(x-c))+d`, can still say `converged` at
  a wrong answer (#379).
- The reported loss can still be wrong (#368) if the model has no linear term or no finite value,
  and somewhat too low for data around 1e-12 in size.
- Large fits can run past `budget_ms` (#349), from about 100 parameters.
- Formulas nested thousands of levels deep crash the whole process (#332), in Python and in Rust,
  soonest in a `Pool`.

## 0.5.1 (2026-12-28)

Mostly speed: across the benchmark, fits run about 1.3 times as fast as in 0.5.0. The Python and
Rust APIs are unchanged.

**Changed: a parameter that the data can't determine now comes back at its starting value** (#374),
when a linear parameter can make up for it. In `a*exp(-b*(x-c))`, `a` makes up for any `c`, so `c`
normally stays where it started. Don't read it as a fitted value. These fits often ended `converged`
with the other parameters, here `b`, not fitted at all. Now they are. Some fits of such models end
at a different minimum, a few of them at a worse one.

**Fixed: some fits reported a loss that their parameters don't give** (#368), often 0 with
`converged`. It happened when parts of a model with linear terms cancel at huge parameters. `loss`
is now worked out from the model itself, and the fit goes on if it was wrong, so these fits can end
with other parameters or another `status`, and take longer.

Faster:

- Most fits: an accepted step reuses the values it already has to work out the derivatives.
- Small fits: less time to read the data and the start, and a shorter solver step.
- Models with 64 or more linear parameters, such as large mixtures, or 64 or more others.
- Sums of exponentials or sines with hundreds to thousands of points: a cheaper start estimate.

What gets slower:

- Some very large fits (about 600 terms or more) run further past a tight `budget_ms`, by up to 2 s,
  almost all with the same answers. Others now stop closer to it.
- Some fits whose parameters are all linear take a few percent longer.
- Sums of exponentials or sines: a few clean fits need more steps, and about 1 in 100 took over 25%
  longer. Some noisy ones take up to about 6% longer.
- A fit that starts at the exact answer can take up to 3 us longer. `compile` takes about 1 us
  longer, or up to 5% for long formulas.

Because of the shorter solver step, about 1 fit in 6 gives results that differ in the last digits.
Compare results with a tolerance, not digit by digit.

A linear fit with 64 or more terms and values beyond about 1e155 now says `failure`. It used to say
`converged` with every parameter 0.

Known problems, also in 0.5.0:

- A fit whose first step leaps far away can stop there and still say `converged` (#314, #331). Try
  other starts, or `step_limit=10`.
- `a*exp(-b*(x-c))+d` started far from the data, such as `c` at 50, can still say `converged` at a
  wrong answer.
- The reported loss can still be wrong (#368) if the model has no linear term or no finite value,
  and somewhat too low for data around 1e-12 in size.
- Large fits can run past `budget_ms` (#349), from about 100 parameters.
- Formulas nested thousands of levels deep crash the whole process (#332), in Python and in Rust,
  soonest in a `Pool`.

## 0.5.0 (2026-12-25)

Fewer wrong answers and wrong labels. Some fits are slower for it. No function signature changes.

**Changed: some square root fits now say `stalled` instead of `converged`** (#331), so `success`
is false for them. If a parameter has no effect on the data, the fit can't tell that it is at a
minimum. This only changes the label, not the answer. It finds fits that got stuck, but also some
good fits with an unused parameter, so compare `loss` with your own tolerance. See
`docs/definitions.md`.

These fits used to end `converged` at a wrong answer:

- A start on the wrong side of a data point for a `step` or `sign`, such as `c` in
  `a*step(x - c) + b` (#351). Fits now search for the place of the jump.
- An `abs`, `max`, `min` or `where` whose bend ended up outside all the data (#331). Such a fit is
  tried again with the bend inside, unless only noise seems to be left, and the lower answer is
  kept.

Linear fits with hundreds of nearly equal terms are about 8 times faster (#350): 1.6 s down to 0.2 s
with 300 terms. The Python help and README now describe every `status`.

What gets slower:

- Fits with a `step` or `sign` take about 1.4 to 5.5 times as long.
- Good fits whose bend really is outside the data: about 1.5 to 3.5 times as long under 32 points,
  and up to about 9 times. From 32 points they usually take little longer if only noise is left. If
  the misfit has a pattern they typically take 1.5 to 7 times as long, and up to about 10 times.
- Good square root fits take about 8 to 17% longer.

With 10,000 points, the first two can take 5 ms or more, so at the default budget they may now say
`deadline`.

Across the whole benchmark, fits take as long as in 0.4.1, to within 0.3%.

Known problems, also in 0.4.1:

- A fit that gets stuck can still say `converged` (#331), though less often. Try other starts.
- Large fits can run far past `budget_ms` (#349), from about 100 parameters. One with 5,200
  parameters and a budget of 20 s ran for over 270 s.
- Formulas nested thousands of levels deep crash the whole process (#332), in Python and in Rust,
  soonest in a `Pool`.

## 0.4.1 (2026-12-24)

Bug fixes, and one breaking change. The Rust API is unchanged.

**Breaking (Python): `success` is now true only for `converged` with a finite loss**, as in SciPy
(#346). A `stalled` fit used to count. Its `params` are still the best found, so to accept both,
check `status in ("converged", "stalled")`. This is rare with the default tolerances, but most
fits with `ftol`, `xtol` and `gtol` all 0 end `stalled`.

These fits returned a wrong answer, most of them as `converged`:

- Linear models whose terms differ hugely in size (#327), such as `a*x + b` with Unix
  timestamps, dropped the small term.
- Square roots with a parameter inside (#328) could fail where the root is zero. They now fit
  through it.
- Very small y values (#329, #341), below 1e-8, stopped early, most of all with bounds.
- Parameters inside `step`, `sign` and `wrap` (#330) were only solved as linear, which is wrong
  once the data cross a jump, and the loss was wrong too. They are now fitted against the real
  model. These fits take longer, most of all on noisy data: up to about 6 times for `step` and
  `sign`, and 13 to 65 times for `wrap(c*x) + b`, up to about 5 ms at 10,000 points.

Some fits that stopped too early are now continued, and report what stopped them last. So a few that
said `converged` on a worse answer now say `stalled`: no smaller step helped, but no tolerance was
met either. Others now say `max_nfev` or `max_iterations`, if they reach your limit. Some square
root fits to y near 1e-20 now say `failure`, with the same parameters as before.

Least-squares solves are also slightly faster, with fewer allocations (#302).

Known problems, also in 0.4.0:

- A fit that gets stuck can still say `converged` (#331), most often from a poor start or with a
  square root. Some square root fits that 0.4.0 ended as `failure` or `stalled` now say
  `converged` on the same wrong answer. Compare `loss` with your own tolerance, and try other
  starts.
- Formulas nested thousands of levels deep crash Python (#332), soonest in a `Pool`.

## 0.4.0 (2026-12-17)

The Python API is compatible: every new option is opt-in and defaults behave as before. The
Rust crate has breaking changes: `Data`, `FitOptions` and `FitResult` gained fields, so
`Data` and `FitOptions` literals need `..Default::default()` and exhaustive `FitResult`
patterns need `..`; exhaustive matches must handle `solvers::Status::Limit`
and `tape::Bin::Mod`; and `solvers::core::Opts` literals need `transforms` and `step_limit`.

- Work budgets (#269): `budget_ms=None` with `max_iterations` (accepted steps) or
  `max_nfev` (evaluations) in `Model.fit` and `Pool.fit_many`; the limit that stopped a fit
  is its `status` (`"max_iterations"` or `"max_nfev"`).
- Stopping tolerances (#270): `ftol`, `xtol` and `gtol` on `Model.fit`,
  `Model.fit_with_history` and `Pool.fit_many`. A converged fit names the criterion that
  stopped it in `FitResult.reason` (`ftol`, `xtol`, `gtol`, `exact` or `linear`).
- Step limit (#271): `step_limit=r` caps every LM step at |Δθᵢ| ≤ r(1 + |θᵢ|) (with
  `transforms`, on the optimised variable z), with the predicted reduction computed for the
  clipped step. While set, variable projection is off, so linear parameters are capped too.
  Starting-point estimation before LM is not capped.
- Per-job bounds (#272): each `Pool.fit_many` job may carry its own `bounds` as its last
  field, overriding the shared `bounds=` per parameter; an unknown name makes only that job
  an error.
- Output bounds (#273): `Model.validate_output_bounds` checks predictions on a supplied grid
  against output limits, in report or reject mode.
- `mod(x, period)` (#275): the Euclidean remainder in `[0, period)` for a positive finite
  constant period, exact for large inputs and tiny periods (`mod(-10, 360)` is 350). The
  derivative is 1 away from multiples of the period; parameters inside `mod` are fitted
  nonlinearly.
- Parameter transforms (#276): `transforms={name: "log"}` or `("logit", lo, hi)` optimise
  z = log θ or logit θ; starts and results stay in physical units, and a transformed linear
  parameter is fitted by full LM.
- Float32 rescoring (#277): `Model.rescore` gives float64 and float32 losses per candidate,
  with the expression evaluated in float32, so candidates that rely on float64 cancellation
  rank below well-conditioned ones.
- Multi-start (#183): a 2-D `p0` fits each row in turn, each with an equal share of the
  budget left, and keeps the lowest loss. `nfev`, `n_nonfinite` and `time_ms` cover every
  start; `steps`, `status`, `reason`, `history_*` and `trace` are the winning start's;
  `start_losses` / `start_params` report each start. `trace=True` records the start and
  every accepted iterate. `max_steps` is `max_iterations` under its #183 name and applies
  per start.
- Documentation (#279): the `compile` docstring covers `atan2`, `wrap`, comparisons,
  `where` and `clip`.
- Faster `Pool.fit_many`: jobs without bounds skip the per-job bounds bookkeeping.

## 0.3.5 (2026-12-14)

- Piecewise expressions (#264): ordered comparisons `<`, `<=`, `>`, `>=`
  evaluate to 0 or 1 (NaN when either side is NaN; chained comparisons are
  rejected), `where(condition, a, b)` selects `a` for a nonzero condition
  and `b` for zero (NaN propagates) with only the selected branch's
  derivative contributing, and `clip(x, low, high)` is
  `min(max(x, low), high)`. Both `where` arms are evaluated, so selection
  shields invalid inactive branches (e.g. `log` of a negative) from the
  value and the Jacobian. An asymmetric tuning curve now compiles directly:
  `a*exp(-0.5*(abs(wrap(x-c))/where(wrap(x-c)>=0, wr, wl))**p)`.

## 0.3.4 (2026-12-13)

Three default-on starting-value mechanisms, each guarded by the caller's
start and the fit budget. Ordinary fits are unchanged; models matching a
pattern below can start closer to the solution.

- Shape starts: lorentzian, pseudo-Voigt (shared centre and width), chirp and
  amplitude-modulated carriers with the exact exported spellings start from
  seeds derived from the data (half-height crossings, phase extrema, envelope
  scan). Peak and carrier searches are bounded and scale-free; the scan no
  longer depends on the units of the independent variable.
- Spectral starts: sums of two or more sinusoidal or decaying-exponential
  terms in one variable are estimated with a Hankel-pencil method (rates and
  frequencies from the dominant subspace). Detection happens at compile time,
  so other models pay nothing per fit.
- Tanh starts: models whose output is `tanh(affine in the parameters)` start
  from an exact linearisation at zero. Purely linear models are skipped, where
  variable projection is already exact.
- All three respect the fit deadline cooperatively, accept a candidate only
  when it improves the actual compiled-model loss (and, where applicable, the
  bounded problem), and leave the caller's start untouched otherwise.

## 0.3.3 (2026-12-13)

- Weighted residuals are formed as `w * (f - y)` rather than `w * f - w * y`, so
  large weights and targets no longer cancel (or overflow in the scaled terms)
  before the residual is taken; the projected-target residual also reuses its
  buffer. Fits with extreme weights now report the loss the model actually
  achieves. Ordinary fits are unchanged to round-off.

## 0.3.2 (2026-12-12)

- The default relative loss and step tolerances (`ftol` and `xtol`) changed
  from 1e-15 to 1e-12. The gradient tolerance is
  unchanged. Fits can stop earlier and return slightly different parameters.
- If a Jacobian becomes non-finite after an accepted improvement, the solver
  keeps the best point and reports `stalled`. With finite loss this means
  `success=True` and `converged=False` in Python. Check `loss` against your
  tolerance and inspect `n_nonfinite`. Before any improvement the same event
  still reports failure.
- Expression evaluation decodes instructions once at binding. Oversized tape
  layouts are rejected before packed offsets can overflow. Angle wrapping
  uses modulo reduction for ordinary inputs, mapping π to −π, with a
  trigonometric fallback for large angles and rounding at the cut.
- Least-squares refinement reuses temporary storage, large positive arguments
  of the scaled complementary error function use a shorter continued fraction,
  and fits sample the deadline clock at intervals based on problem size.
- Python diagnostics share the solver’s rank threshold. Rust exposes numerical
  constants through `symbfitrs::constants`.

## 0.3.1 (2026-12-10)

No changes to the installed package: the code is identical to 0.3.0. This release carries the
contributor guards: `dev` accepts changes only through pull requests that pass gate v2, and
[`CONTRIBUTING.md`](CONTRIBUTING.md) has instructions for AI agents.

## 0.3.0 (2026-12-10)

The main change in 0.3.0 is how contributions are gated, not the package itself. Every change
now passes gate v2: a deterministic solved-count check on a fixed benchmark panel, then a
paired sequential timing test with base and candidate on the same runner
([`CONTRIBUTING.md`](CONTRIBUTING.md)). The Python API and the crate-root Rust API are
unchanged from 0.2.0. 0.2.1 was prepared but never released; its changes ship here.

- The Levenberg–Marquardt step reuses the gradient its cosine convergence test already
  computes for the normal-equations solve, and variable projection no longer copies the target
  vector on every fit.
- Rust: the public `symbfitrs::tracker::Tracker` drops its benchmark-only state.
  `Tracker::new(deadline_ms, inv_scale)` no longer takes checkpoint budgets, and `snapshots`,
  `n_trials`, `fev_ns`, `restart`, `elapsed_ms` and `snapshot_thetas` are removed. The
  crate-root API (`compile`, `fit_many`, `Model`, `Data`, `FitJob`, `FitOptions`,
  `FitResult`) is unchanged.
- Package metadata: documentation link, crates.io keywords and categories, PyPI project URLs,
  and Python 3.10–3.13 classifiers.

## 0.2.0 (2026-12-06)

Smaller and faster than 0.1.3, with bounds, diagnostics and profiles. Breaking: history is
opt-in, and `empirical_bayes`, `method="adam"` and `lr=` are removed (see below).

- Against 0.1.3 on the same hosted runner, over the full 7,162-case release benchmark (paired,
  95% lower bounds in brackets): solved 3,952 → 3,959; per-fit time 1.02× faster (1.02×);
  batch throughput 3.03× (1.71×). No case 0.1.3 solves is lost.
- 2,996 production lines (3,188 in 0.1.3); the Linux x86-64 wheel is 11.5% smaller.

- Pure-linear models take one exact least-squares solve and skip the variable-projection left
  basis; the separable and full routes are unchanged.

- Fit results expose `converged`, `steps`, and `n_nonfinite`. History is now opt-in:
  `Model.fit` and `Pool.fit_many` record none by default; use `Model.fit_with_history` or
  `Pool.fit_many(record_history=True)`. A deadline fit still returns its best-so-far
  parameters and loss. This is a change from 0.1.3, which always recorded history.

- `Model.fit` and `Pool.fit_many` accept `bounds={name: (lo, hi)}`. An active-set
  Levenberg–Marquardt keeps every iterate inside the box: a parameter on a bound is held while
  its gradient points out and released when it turns inward, and each trial is clipped into
  the box. `None` leaves a side unbounded and `lo == hi` fixes a parameter. Bounds on nonlinear
  parameters pass through variable projection; bounding a linear parameter disables projection.
  Unknown names, NaN and `lo > hi` raise `ValueError`.

- The v0.2.0 package removes `symbfitrs.empirical_bayes` and the built-in `method="adam"` and `lr=` options. Multistart fitting, parameter traces and `max_steps`, and Gaussian priors are outside the v0.2.0 scope.

- `Model.profile(x, y, fix={name: grid, ...})` fits the model with the named parameters held
  at every point of their outer-product grid, using a single `p0` and optional `bounds`, and
  returns the loss, parameters and status at each point. It runs only when called; `fit` is
  unchanged.

- `Pool.fit_many` wakes the caller as soon as the batch completes. Long batches continue to
  check for interrupts and report progress at the existing 20 ms interval.

- `Model.diagnose(x, y, result)` reports how well the data determine a fit's parameters: the
  Jacobian's numerical rank, its condition number with columns scaled to unit norm (so units
  alone do not count) and unscaled, the parameter combinations the data do not determine
  (`unidentified`, e.g. only `b + c` in `a*exp(-(b + c)*x)`), the covariance, standard errors
  and correlations (σ² = SSE / (m − rank) without weights, as `curve_fit`; weights are taken
  as 1/σ), and plain-language `warnings`. It takes the fit's `weights` and `bounds` (fixed
  and on-bound parameters are left out). It runs only when called; `fit`, `Pool.fit_many`
  and `FitResult` are unchanged.

Three fits that stopped early or reported "converged" with a wrong answer are fixed; no API
changes.

- Rank-deficient least-squares solves are correct again. nalgebra's SVD, used on the
  rank-revealing path, can return a factorisation that does not reconstruct an exactly
  rank-deficient matrix (zeros on the diagonal of the QR factor, e.g. proportional columns),
  so the linear solve was wrong: `i*(1*x1 + … + 10*x10)` reported SSE 7.26 instead of 4.63.
  The linear least-squares solve now checks its SVD (`A V = U Σ`, one n × n product) and
  replaces it by a one-sided Jacobi SVD when the check fails. Levenberg–Marquardt and
  variable-projection steps keep 0.1.3's SVD, so their trajectories match 0.1.3.
- Variable projection no longer stops at a basis with no numerical rank. Where Φ(β) vanishes
  the projected problem carries no linear information (`a*(1 - b**i)` from b = 1: Φ = 0,
  α = 0, "converged" at the start with loss 4.73 instead of 0). When variable projection ends
  there, LM on all parameters restarts from the start values. Every other fit, including
  other rank-deficient bases, returns the variable-projection result as 0.1.3 does.
- A power with a zero base no longer stops a fit. The derivative of `a**b` evaluated to
  0 · ∞ (NaN) where `a = 0`, so `abs(x - c)**p` ended with "non-finite Jacobian" whenever `c`
  landed exactly on a sample, as in 0.1.3. It is now 0, its limit for `b > 0`. For `b < 0`
  the power is infinite there and a quotient such as `1/(abs(x - c)**p + 1)` is 0; its
  derivative was 0 · NaN and is now 0 too.

Faster small fits, mainly through less fixed cost per fit and per iteration; no API changes.

- Tapes are bound to the data the first time they are evaluated: variable projection never
  binds the plain model tape, full LM never binds the separable one.
- Tape registers that depend on the parameters share buffer slots once their last reader has
  run, so a tape's buffer holds its static registers plus the live set instead of one slot per
  operation. A sum of m per-row terms (how the MGH problems are written) needed O(m²) memory
  to bind and stream through on every evaluation; it now needs O(m) beyond the data columns.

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
