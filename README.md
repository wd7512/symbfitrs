# symbfitrs

[![PyPI](https://img.shields.io/pypi/v/symbfitrs)](https://pypi.org/project/symbfitrs/)
[![crates.io](https://img.shields.io/crates/v/symbfitrs)](https://crates.io/crates/symbfitrs)
[![docs.rs](https://img.shields.io/docsrs/symbfitrs)](https://docs.rs/symbfitrs)
[![CI](https://github.com/wd7512/symbfitrs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wd7512/symbfitrs/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/symbfitrs)](https://pypi.org/project/symbfitrs/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A fast CPU fitter for nonlinear equations, written in Rust, for symbolic regression.

## Install

Install the Python package with:

```bash
uv pip install symbfitrs  # Linux, macOS
```

Build the Python package from a checkout with `uv run maturin develop --release`. To use a checkout as a
Rust dependency, run `cargo add symbfitrs --path /path/to/symbfitrs` from your Rust project.

## Usage

```python
import symbfitrs

model = symbfitrs.compile("a*exp(-b*x) + c")
result = model.fit(x, y, budget_ms=5)
results = symbfitrs.Pool(threads=8).fit_many([(expr, x, y), ...])
```

```rust
use symbfitrs::{compile, Data, FitOptions};

let model = compile("a*x + b", &["x".into()], None)?;
let data = Data {
    x: vec![vec![0.0, 1.0, 2.0]],
    y: vec![1.0, 3.0, 5.0],
    ..Default::default()
};
let result = model.fit(data, &FitOptions::default())?;
```

`status` describes how the fit ended. `converged` is true when the status is
`converged`. A finite `loss` identifies usable best-so-far `params`, including
when the fit reaches its deadline. A NaN loss means the solver found no finite
solution. In that case the returned parameters may be the starting values.

Use `Model.fit_with_history` or pass `record_history=True` to `Pool.fit_many`
in Python. In Rust, set `FitOptions::record_history`. History records elapsed
times and strictly improving losses. History is empty by default. Accepted steps and nonfinite
evaluation counts are available in either mode.

Use `Model.validate_output_bounds(grid, result, lower=..., upper=...)` to check the fitted curve
on a separate grid against scalar or pointwise output limits; `mode="reject"` raises `ValueError`
(carrying the `BoundsReport`) instead of returning it. Only the supplied grid points are checked,
so a spike between points can be missed: a feasible report does not guarantee the curve stays
inside the limits off-grid, and a finer grid is needed where the curve bends sharply.

## Benchmarks

symbfitrs 0.4.0 as installed from PyPI, against one setting per library fixed in advance. Each
panel shows the share of a suite's problems each solver brings to the strict target by each
time per fit. Every problem is scored on its own objective: recovery of known parameters, a
certified or known reference loss, or the best loss any solver found
([how each is judged](docs/benchmarks.md)):

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-dark.png"><img alt="Share of problems solved to the strict target against time per fit, one panel per suite, up to 10 ms. symbfitrs is first to the target in most suites: at 1 ms it solves 100% of NIST against 89% for MINPACK, 93% of FitBenchmarking against 88%, 98% of E. coli growth against 88%, and 82% of impedance against 68%. At 10 ms it leads synthetic (89% against 59%), Stringer 2019 (40% against 27%) and XPS (35% against 24%), and on the noise audit it reaches 84% against 90-91% for MINPACK, Ceres and GSL. Python solvers with finite differences reach their targets about ten times later, and PyTorch Adam solves none." src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-light.png"></picture>

symbfitrs reaches the target first in most suites, often ten times sooner than the next
native solver, and finishes level with or ahead of it by 10 ms. The exception is the noise
audit: on noisy samples it stops early more often than GSL, Ceres and MINPACK, and ends at
84% against their 90–91%. That gap is listed as an
[opportunity for improvement](docs/competitive-advantage.md#opportunities-for-improvement).
[Where symbfitrs shines](docs/competitive-advantage.md) maps the results by problem
structure and size, and [measured applications](docs/competitive-advantage.md#measured-applications)
gives solve rates and speed on growth curves, impedance, XPS spectra and soil retention.
Parallel fits (1 to 5 at once) are charted in [docs/benchmarks-parallel.md](docs/benchmarks-parallel.md).

Speed-up in clearing a queue of 1,123 fits, 100 ms budget per fit. The runner exposed 4 vCPUs
as 2 physical cores with 2 threads each, recorded in the same sweep: scaling is near-linear to 2
workers, and the third to fifth workers share cores through SMT.

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-throughput-dark.png"><img alt="Speed-up in clearing a queue of 1,123 fits on a runner with 2 physical cores and 4 hardware threads, with 1 to 5 workers: 2.00x with 2 workers, 2.36x with 3, 2.78x with 4 and 2.97x with 5; wall time 13.2 s with one worker, 4.4 s with five" src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-throughput-light.png"></picture>

### Method for the published charts

- **Problems:** 1,565 problems and 2,196 scheduled starts from NIST StRD, Moré–Garbow–Hillstrom,
  FitBenchmarking, Stringer 2019, the compact synthetic grid and ten shapes, the paired
  [noise audit](bench/NOISE_AUDIT.md), and the measured soil retention, E. coli growth, XPS,
  corporate investment and impedance data. SAGE-Fit is left out (its data is code the
  benchmark executes).
- **Protocol:** every solver is called afresh at each cap (1 and 10 ms). A curve is read
  from the 10 ms call: a fit counts from the moment that call returned at the target. At
  1 ms this matches the separate 1 ms call to within 0.3 points for every solver. Each
  problem has exactly one objective and counts once, averaged over its starts. Strict means
  a relative tolerance of 1e-6 on parameters or loss (1e-8 on FitBenchmarking, 1e-10 on NIST's
  certified loss). See
  [docs/benchmarks.md](docs/benchmarks.md) for the tolerances, references and symmetries.
- **Baselines:** the [competitive map's fixed list](docs/competitive/taxonomy.toml), one setting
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
`results/comparison/`. The [calibrated gate](docs/calibration/panel-v6.md) runs separately.

The synthetic `--fitter` run also writes `results/synthetic_scale_rust/scale.jsonl`.
This separate package-only diagnostic fits one near start for coupled tanh and exponential
mixtures at p=128, 256, 512 and 999 with 4p observations. It logs compilation and fit times,
steps and initial and final raw mean squared errors. Solver budgets are 250, 500, 1500 and 5000 ms respectively.
A deadline can overrun during dense algebra. The watchdog allows 8, 8, 12 and 20 seconds including
setup (eight runs, 96 seconds of timeout allowance). A `watchdog` row means the process
timed out. These rows are excluded from pooled scores, parallel runs and the gate.

### Reproduce

Needs [uv](https://docs.astral.sh/uv/) and [cargo](https://rustup.rs/). The [benchmark inputs](bench/fixtures/README.md)
ship with the Git checkout, except the corporate investment panel, which is fetched and
verified locally (`bench.fetch_pstr`; see [bench/PSTR.md](bench/PSTR.md)). The Stringer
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
parallel ideas cannot confound each other. See [docs/queue.md](docs/queue.md).

## Contributing

Changes go through a benchmark gate, and AI agents are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT; downloaded benchmark data keeps its own.
