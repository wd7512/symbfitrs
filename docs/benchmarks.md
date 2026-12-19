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

## Published charts

The README charts are drawn by `python -m bench.headline` from one hosted sweep, one chart per
objective. Recovery and fixed loss have a finish line fixed before any solver runs, so they are
curves: the share of problems each solver brings to the strict target by each time per fit.
Best found has no such line (its reference is the lowest loss any solver reached, so a share
"reaching" it moves with whoever else is in the field), so it is drawn head to head: on the
same problem and start at 10 ms, how often symbfitrs finds the lower loss, a tie within the
problem's strict tolerance, or the higher one. A start either solver cannot express is left
out of that pair.

### Method

- **Problems:** 1,565 problems and 2,196 scheduled starts from NIST StRD, Moré–Garbow–Hillstrom,
  FitBenchmarking, Stringer 2019, the compact synthetic grid and ten shapes, the paired
  [noise audit](../bench/NOISE_AUDIT.md), and the measured soil retention, E. coli growth, XPS,
  corporate investment and impedance data. SAGE-Fit is left out (its data is code the
  benchmark executes).
- **Protocol:** every solver is called afresh at each cap (1 and 10 ms). A recovery or fixed-loss curve is read
  from the 10 ms call: a fit counts from the moment that call returned at the target. At
  1 ms this matches the separate 1 ms call to within 0.3 points for every solver. Each
  problem has exactly one objective and counts once, averaged over its starts. Strict means
  a relative tolerance of 1e-6 on parameters or loss (1e-8 on FitBenchmarking, 1e-10 on NIST's
  certified loss). See
  [What counts as success](#what-counts-as-success) for the tolerances, references and symmetries.
- **Baselines:** the [competitive map's fixed list](competitive/taxonomy.toml), one setting
  per library. Ceres C++ uses automatic differentiation on the same compiled expressions with
  tolerances tightened to 1e-15. iminuit uses `tol=1e-6`. SciPy, GSL, lmfit and Optimistix run
  at their defaults. The native rows (Ceres C++, MINPACK, GSL, varpro) use exact derivatives.
  The Python rows use finite differences, except PyTorch Adam (autograd, lr 1e-3).
- **Timing:** setup (compiling, building Ceres's problem, PyTorch's first step) is not timed
  for any solver.
- **Queue throughput:** 1,123 fits at a 100 ms budget per fit. Every fit that settles on its
  own gives the same loss at every worker count.
- **Version:** symbfitrs 0.4.0, the PyPI wheel. The native Ceres and GSL baselines are built
  against the 0.4.0 source, since they evaluate models with its expression tapes.
- **Machine:** one sweep on a GitHub-hosted `ubuntu-24.04` runner (AMD EPYC 7763, 4 vCPUs on
  2 physical cores with 2 threads each; single-thread runs pinned to one logical CPU) by
  `.github/workflows/benchmark-charts.yml`, recorded in `docs/benchmark-manifest.json` with the
  libraries' versions. Hosted runners vary in CPU, so absolute times move between sweeps. The
  comparison between solvers within one sweep is what the charts show.

Each run also writes per-objective charts, `success.csv`, `checkpoints.csv` and a summary to
`results/comparison/`. The [calibrated gate](calibration/panel-v6.md) runs separately.

The synthetic `--fitter` run also writes `results/synthetic_scale_rust/scale.jsonl`.
This separate package-only diagnostic fits one near start for coupled tanh and exponential
mixtures at p=128, 256, 512 and 999 with 4p observations. It logs compilation and fit times,
steps and initial and final raw mean squared errors. Solver budgets are 250, 500, 1500 and 5000 ms respectively.
A deadline can overrun during dense algebra. The watchdog allows 8, 8, 12 and 20 seconds including
setup (eight runs, 96 seconds of timeout allowance). A `watchdog` row means the process
timed out. These rows are excluded from pooled scores, parallel runs and the gate.

### Reproduce

Needs [uv](https://docs.astral.sh/uv/) and [cargo](https://rustup.rs/). The [benchmark inputs](../bench/fixtures/README.md)
ship with the Git checkout, except the corporate investment panel, which is fetched and
verified locally (`bench.fetch_pstr`; see [bench/PSTR.md](../bench/PSTR.md)). The Stringer
fixture is for noncommercial use only (CC BY-NC 4.0).

```bash
uv sync --locked
uv run --offline --no-sync -m bench.prepare
uv run --no-sync python -m bench.fetch_pstr
uv run python -m bench.figure nist_strd mgh fitbenchmarking synthetic_scale noise_audit stringer2019_gratings soil_retention ecoli_growth xps_spectra pstr_investment impedance
uv run python -m bench.headline
```

Dispatching `.github/workflows/benchmark-charts.yml` reruns the whole sweep, including the
parallel and queue runs, on a hosted runner.

The optional SAGE-Fit experiment is separate. Running `uv run -m bench.fetch_sagefit`
clones external Python code that the experiment executes. Only use trusted sources.

For iterating on the fitter itself, `python -m bench.jobqueue` is a local queue of quick
`quick-micro` / `quick-package` runs: one worker executes timing jobs one at a time, so
parallel ideas cannot confound each other. See [docs/queue.md](queue.md).
