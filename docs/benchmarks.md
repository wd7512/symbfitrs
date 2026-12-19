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
| Seeded exponential and sine mixtures below 32 parameters with a conditioning margin above one | Recovery of whole terms and any offset |
| Coupled tanh, distinct cosine basis columns with monotone link, and ten seeded Shapes models | Recovery in the generator's parameter domain modulo the symmetries below |
| Exponential and sine mixtures at or above 32 parameters or with margin at most one | Fixed zero by noise-free construction. The existing high-order regime is poorly conditioned, so prediction agreement gives insufficient evidence of recovery |
| [NIST StRD](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml), 27 datasets | Fixed float64 loss at certified fitted coefficients. The certified RSS is recorded independently. Rounded coefficients need not reproduce it exactly, especially Lanczos1 |
| Moré, Garbow and Hillstrom (1981), 35 functions, 36 configured sizes including two Watson sizes | Fixed tabulated or analytic sum of squares for that dimension. Published values may be rounded. A better fit is recorded separately |
| [PSTR](../bench/PSTR.md), fixed effects | Fixed loss of within-firm least squares on the same contrast residuals. The coefficients are fitted estimates |
| PSTR smooth transition | Competitive, separately for each fold. Conditional OLS at a start leaves the transition parameters unresolved |
| FitBenchmarking | Competitive. The supported Mantid parser reads starting values and optionally errors, without an independent optimum for this implementation. The scanner lists unsupported functions, ties, constraints and multi-dataset files outside the built set |
| SAGE-Fit candidate equations | Competitive on the selected split. Paper NMSE is a descriptive tag. Unexportable equations remain scheduled for every solver |
| Stringer tuning curves, soil retention, E. coli growth, XPS spectra | Competitive per measured curve and model. Peak, growth and retention estimates initialise fits |
| [Noise audit](../bench/NOISE_AUDIT.md), clean controls | Recovery of the generator |
| Noise audit, noisy samples | Recovery of the sample's least-squares optimum nearest the generator, when it converges and passes the conditioning check below. Otherwise competitive. Error against the generator and the clean curve is reported, not scored |

The compact synthetic config builds 185 recovery and 65 fixed problems. The bundled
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
paired reversal, as does the odd tanh term of the noise audit's multivariate family.
The noise audit's periodic family `a sin(bx + c) + d` admits sign reversals of the
amplitude and of the frequency with the matching phase, and phase modulo 2π.
Remaining parameter roles are distinct. These are model-domain
assumptions, without a claim of global identifiability for arbitrary samples.

### Conditioning check

For each smaller mixture, scale each Jacobian column at truth by the corresponding
strict fallback parameter allowance. Divide the smallest singular value by
`p × eps64 × ||y||₂`, a proxy for summation error. A margin at most one means
a perturbation of that size can be hidden by numerical error in the linearised
model. This local screen cannot rule out distant aliases. Policy overrides leave
the screen unchanged. The manifest stores the margin in the problem tags.

For seeds 0–9, the number of draws above one was as follows.

| Parameters | 2 | 4 | 6 | 8 | 10 | 12 | 16 | 24 | 30 | 32 | 64 | 99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exponential | 10 | 10 | 10 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sine | 10 | 10 | 10 | 10 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

At p=8 exponential margins ranged from 0.021 to 24. At p=32 both families
stayed below 3e-9. Retain 32 as a conservative ceiling to avoid large SVDs.
To repeat the probe independently of compact suite draw order, run the following
in the project environment.

```python
import numpy as np
from bench.suites.synthetic import make_problem, recovery_margin

for family in ("exp_mixture", "sin_mixture"):
    for p in (2, 4, 6, 8, 10, 12, 16, 24, 30, 32, 64, 99):
        margins = []
        for seed in range(10):
            b = make_problem(family, p, np.random.default_rng(seed))
            margins.append(recovery_margin(b.model, b.generating_params, b.param_scale, b.y))
        print(family, p, sum(m > 1 for m in margins), min(margins), max(margins))
```

### Checkpoints

Every solver starts a fresh call from the same initial parameters at each cap.
Only a returned, converged or stalled call with finite parameters, finite
nonnegative loss and elapsed time within the cap qualifies. Deadline and timeout
both score zero even if history contains an earlier improvement. A later failure
cannot revoke an earlier return. No iterate is selected using truth. Rates may
decrease with time. Markers use a logarithmic time axis.

`python -m bench.figure` takes suite names or paths and declares the intersection
of their budget grids before fitting. The five bundled release suites share
1, 5, 10 and 25 ms. Each suite starts from its configured seed. The comparison
requires a common roster and writes the combined specification to `comparison.json`.
The ten-suite hosted comparison adds soil, E. coli, XPS, PSTR and impedance.
Its shared grid is 1 and 10 ms. The smoke configs use 5 and 25 ms.

### Fixed and competitive losses

Loss is the sum of squared weighted residuals divided by observation count and
the recorded denominator. The denominator is weighted signal mean square (floor
1e-12), variance (floor 1e-30), one for MSE or inverse observation count for SSE.
Soil WP4 term weights enter residuals through their square roots. FitBenchmarking
can divide residuals by the supplied standard errors.

Both bins use `loss - R <= max(atol, rtol * abs(R))`. Fixed R never changes.
Competitive R is the smallest eligible finite loss at the largest budget across
all scheduled solvers and starts of one problem, frozen after the run. A documented unsupported
solver/model combination counts as zero and leaves eligible competitors in play.
A missing final-cap record makes the roster incomplete and withholds R for that
problem. A missing smaller cap only fails that attempt. If no final call qualifies,
R is unavailable. The distribution uses positive excess divided by
`max(abs(R), 1e-12 * loss_scale)`. Improvements and ties appear at zero.
Missing mass includes unsuccessful terminations and unavailable references.

An independent shorter run can beat the final-cap best. It passes without
changing R or the scores of other fits. The summary counts these calls and
gives the largest difference. For each eligible improvement, `improvement` in
the manifest and checkpoints is R minus loss in that problem's loss units.
Other calls record zero. R only describes the final cap.

`success.csv` reports scheduled and supported counts, deadlines (including
timeouts), late returns and both success rates by objective, solver and cap.
The charts use all scheduled calls. The conditional rate removes only explicit
unsupported calls before averaging starts and then problems. Problems without
supported starts drop out of that rate. An empty denominator is shown as a dash.
Missing attempts, deadlines and late returns still count as failures.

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

### Sensitivity of the defaults

`sensitivity.csv` varies both absolute and relative allowances by the same factor,
holding returns, references and denominators fixed. To reproduce the design run
`uv run python -m bench run precision --fitter` after fixture preparation.
This small config exercises fallback tolerances across 33 problems, including
two NIST cases under the fallback for this test only. The dedicated NIST suite
keeps its tighter policy.

One local run at 25 ms gave the following percentages (loose / strict), averaged
across SciPy LM and TRF, symbfitrs, Rust VarPro, two MINPACK and four GSL variants.

| Dataset and objective | 0.1× | Default | 10× |
|---|---:|---:|---:|
| Synthetic recovery | 80.7 / 77.9 | 80.7 / 77.9 | 81.4 / 80.0 |
| Shapes recovery | 81 / 81 | 81 / 81 | 81 / 81 |
| Synthetic fixed | 42.5 / 42.5 | 42.5 / 42.5 | 42.5 / 42.5 |
| MGH fixed | 90 / 90 | 90 / 90 | 90 / 90 |
| NIST fixed | 100 / 100 | 100 / 100 | 100 / 100 |
| Stringer competitive | 22 / 18 | 22 / 18 | 24 / 20 |

The largest change was 2.1 percentage points for strict synthetic recovery.
Identical rates can reflect failures or results far inside tolerance. The sample
includes only one Stringer cell. These observations support retaining configurable
defaults for comparison and checking sensitivity per dataset before interpretation.
Wall-clock variation and solver availability affect replication.

## Outputs and limitations

- `summary.md` and four PNGs per populated bin show both levels. An aggregate
  measures meeting each problem's target. Each problem has equal weight after
  averaging its scheduled starts. Experiments with different grids stay separate.
- `manifest.json` and `records.jsonl` preserve the schedule, outcomes and histories.
  Failed, deadline, invalid, late-only, skipped and missing attempts score zero.
  Checkpoint losses in `checkpoints.csv` remain available for diagnosis. The median
  smallest passing cap conditions on a start passing at least once.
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
