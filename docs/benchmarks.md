# Reading benchmark results

Run `uv run -m bench.prepare` once for the bundled fixtures. Then run
`uv run python -m bench run quick --fitter`. The combined command schedules fresh
Python baselines, the local package and the available native baselines. Without
`--fitter`, only the configured Python solvers participate. A run in another
directory or from another release never supplies a reference. Regenerate historical
versions on this harness before comparing them.

## What counts as success

The manifest fixes the problem IDs, starts, roster, versions, common wall-clock
checkpoints and effective tolerances before comparison. A problem has exactly one
objective. Read each row of the following inventory independently.

| Builder and evidence | Objective |
|---|---|
| Seeded exponential and sine mixtures below 32 parameters, distinct stratified positive rates or frequencies, nonzero amplitudes | Recovery of whole terms and any offset |
| Coupled tanh, distinct cosine basis columns with monotone link, and ten seeded Shapes models | Recovery in the generator's parameter domain modulo the symmetries below |
| Exponential and sine mixtures from 32 parameters | Fixed zero by noise-free construction. The existing high-order regime is poorly conditioned, so prediction agreement gives insufficient evidence of recovery |
| [NIST StRD](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml), 27 datasets | Fixed float64 loss at certified fitted coefficients. The certified RSS is recorded independently. Rounded coefficients need not reproduce it exactly, especially Lanczos1 |
| Moré, Garbow and Hillstrom (1981), 35 functions, 36 configured sizes including two Watson sizes | Fixed tabulated or analytic sum of squares for that dimension. Published values may be rounded. A better fit is recorded separately |
| [PSTR](../bench/PSTR.md), fixed effects | Fixed loss of within-firm least squares on the same contrast residuals. The coefficients are fitted estimates |
| PSTR smooth transition | Competitive, separately for each fold. Conditional OLS at a start leaves the transition parameters unresolved |
| FitBenchmarking | Competitive. The supported Mantid parser reads starting values and optionally errors, without an independent optimum for this implementation. The scanner lists unsupported functions, ties, constraints and multi-dataset files outside the built set |
| SAGE-Fit candidate equations | Competitive on the selected split. Paper NMSE is a descriptive tag. Unexportable equations remain scheduled for every solver |
| Stringer tuning curves, soil retention, E. coli growth, XPS spectra | Competitive per measured curve and model. Peak, growth and retention estimates initialise fits |

The compact synthetic config builds 190 recovery and 60 fixed problems. The bundled
FitBenchmarking selection builds 69 competitive problems and compact Stringer builds
500. Optional empirical sources remain opt-in. See [input provenance](../bench/fixtures/README.md).

### Recovery

At each checkpoint the worst aligned coordinate must satisfy
`abs(estimate - truth) <= max(atol, rtol * abs(truth))` in every coordinate.
The error chart shows the largest ratio of error to allowance, so 1 passes.
At exact zero only the absolute allowance protects against roundoff. This metric
measures declared precision and cannot be read as significant digits near zero.
Noise can shift the least-squares solution away from a generator.

Mixtures minimise the worst error over bijections of amplitude–rate pairs. An odd
offset stays fixed. Sine terms admit a simultaneous sign flip. Interpreting rates
in the generating band excludes sampling aliases. Widths are positive for both peak
models. Hill exponent reversal exchanges asymptotes. Ridge admits simultaneous
amplitude and argument reversal. Chirp uses positive leading frequency and amplitude,
with phase modulo 2π. The carrier admits cosine reflection and simultaneous sine
frequency and amplitude reversal. The sine term of interaction admits the same
paired reversal. Remaining parameter roles are distinct. These are model-domain
assumptions, without a claim of global identifiability for arbitrary samples.

Python and native trackers snapshot the best-loss incumbent available at the
checkpoint. The package API exposes only losses along its trajectory, so recovery
uses separately capped refits at smaller budgets, with returned times, losses and
parameters in the raw records. Only on-time returns qualify. The final point uses
the full-budget fit. No iterate is selected using truth. Recovery may regress.

### Fixed and competitive losses

Loss is the sum of squared weighted residuals divided by observation count and
the recorded denominator. The denominator is weighted signal mean square (floor
1e-12), variance (floor 1e-30), one for MSE or inverse observation count for SSE.
Soil WP4 term weights enter residuals through their square roots. FitBenchmarking
can divide residuals by the supplied standard errors.

Both bins use `loss - R <= max(atol, rtol * abs(R))`. Fixed R never changes.
Competitive R is the smallest eligible finite loss by the largest budget across
all scheduled solvers and starts of one problem, frozen after the run. Missing or
skipped attempts prevent establishing that comparison. If every fit fails, R is
also unavailable. The distribution uses positive excess divided by
`max(abs(R), 1e-12 * loss_scale)`. Improvements and ties appear at zero.
Missing mass includes unsuccessful terminations and unavailable references.

### Declaring precision

TOML overrides use `[policies.<dataset>.<objective>]` with pairs `relative`
and `absolute` in loose, strict order and a `reason`. The manifest records the
resolved policy and effective absolute tolerances. Tightening either level must
preserve component-wise ordering. Use a published requirement first, then a
specified numerical requirement, then the fallback. Declare it before running.

The fallback uses 1e-2 and 1e-6 relative precision and absolute coefficients
1e-8 and 1e-12. These are numerical comparison conventions, without validation as
scientific measurement uncertainty. They allow two or six relative decimal places
above a crossover at one millionth of the characteristic scale. Below it they
avoid demanding relative accuracy around zero. Coordinate scales are generator box
magnitudes or Shapes centres (e.g. width 0.08 and carrier frequency 41).
Normalised losses use unit scale. For raw MSE and SSE the scale is the weighted
signal power or energy respectively, falling back to one for zero data.

StRD normalised references span about 2e-22 to 0.038. The NIST configs retain
the existing 1e-6 and 1e-10 relative requirements with absolute allowances of
1e-22 and 1e-26, avoiding a blanket pass on tiny losses. FitBenchmarking preserves
its 1e-3 and 1e-8 relative targets and previous normalised floor. MGH positive
SSEs range from 1.13e-8 to 85822.2. With no common starting scale, the loss
comparison uses the fallback against the published number. Close misses on
rounded values should be interpreted with that precision in mind. The SAGE-Fit
threefold loss threshold belongs to equation ranking only.

## Outputs and limitations

- `summary.md` and four PNGs per populated bin show both levels. An aggregate
  measures meeting each problem's target. Each problem has equal weight after
  averaging its scheduled starts. Experiments with different grids stay separate.
- `manifest.json` and `records.jsonl` preserve the schedule, outcomes and histories.
  Failed, deadline, invalid, late-only, skipped and missing attempts score zero.
  Checkpoint losses in `checkpoints.csv` remain available for diagnosis. A median
  first hit uses only starts with a passing checkpoint and reports their count.
- `by_dataset.csv`, `by_model.csv`, `by_p.csv` and `multistart.csv` give details.
  Best-over-starts budgets sum sequentially. Costs and termination counts are in
  `diagnostics.csv`. Serial throughput uses recorded job times.
- Run `uv run python -m bench equations stringer2019_gratings --fitter` for the
  separate equation ranking. Competitive ordering depends on the experiment.
- The [engineering gate](calibration/gate-v2.md) keeps its pinned case generation,
  including the MGH initial-loss slack and fixed proxies for empirical cases.
  Its loss ceiling is the shared rule with R and rtol zero and atol equal to the
  original ceiling. For finite nonnegative ceilings the comparison is identical.
  Finished-fit, finite-parameter, equivalent-truth and minimum-norm checks remain
  in place. Panel hashes, timing and SPRT policy are unchanged.
