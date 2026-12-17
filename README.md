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
let result = model.fit(data.clone(), &FitOptions::default())?;
```

The Rust crate keeps the original `Data`, `FitOptions`, `FitResult` and `FitJob` layouts.
For work limits, multiple starts, transforms or traces, use `symbfitrs::advanced` and
`model.fit_advanced` or `advanced::fit_many`. Existing data and options convert with
`.into()`. For example, given the same model and data as above,

```rust
use symbfitrs::advanced;

let options = advanced::FitOptions {
    max_nfev: Some(100),
    trace: true,
    ..Default::default()
};
let result = model.fit_advanced(data.into(), &options)?;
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

symbfitrs 0.3.4 as installed from PyPI. Share of fits reaching each suite's loose (top) and strict (bottom) target against time per fit, one thread per fit:

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-dark.png"><img alt="Share of fits reaching the target against time per fit, one panel per suite at a loose and a strict target. symbfitrs leads every suite: at 1 ms it reaches 100% / 100% on NIST against 91% / 87% for native Ceres with autodiff, and 99% / 99% on the synthetic suite against 64% / 58%; PyTorch Adam reaches almost no targets in the time shown" src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-light.png"></picture>

Parallel fits (1 to 5 at once) are charted in [docs/benchmarks-parallel.md](docs/benchmarks-parallel.md).

Speed-up in clearing a queue of 1,123 fits, 100 ms budget per fit. The runner exposed 4 vCPUs
as 2 physical cores with 2 threads each, recorded in the same sweep: scaling is linear to 2
workers, and the third to fifth workers share cores through SMT.

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-throughput-dark.png"><img alt="Speed-up in clearing a queue of 1,123 fits on a runner with 2 physical cores and 4 hardware threads, with 1 to 5 workers: 2.00x with 2 workers, 2.41x with 3, 2.86x with 4 and 3.01x with 5; wall time 10.9 s with one worker, 3.6 s with five" src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-throughput-light.png"></picture>

### Method for the published charts

- **Suites:** NIST StRD, Moré–Garbow–Hillstrom, FitBenchmarking, Stringer 2019, synthetic up to 99 parameters; SAGE-Fit when fetched.
- **Baselines at their best setting:** Ceres in C++ with automatic differentiation on the same compiled expressions, tolerances tightened to 1e-15 (its defaults stop at a relative change of 1e-6); iminuit with `tol=1e-6`; SciPy, GSL, lmfit and Optimistix at their defaults.
- **Line styles:** solid is native with exact derivatives; dashed is driven from Python with finite-difference Jacobians, except PyTorch, which uses autograd.
- **PyTorch Adam:** the usual defaults (lr 1e-3), with autograd on the same SymPy expressions.
- **Timing:** setup (compiling, building Ceres's problem, PyTorch's first step) is not timed for any solver.
- **Queue throughput:** 1,123 fits at a 100 ms budget per fit; every fit that settles on its own gives the same loss at every worker count.
- **Version:** symbfitrs 0.3.4, the PyPI wheel; the native Ceres and GSL baselines are built against the 0.3.4 source, since they evaluate models with its expression tapes.
- **Machine:** one sweep on a GitHub-hosted `ubuntu-24.04` runner (Intel Xeon 6975P-C, 4 vCPUs on 2 physical cores with 2 threads each; single-thread runs pinned to one logical CPU) by `.github/workflows/benchmark-charts.yml`, recorded in `docs/benchmark-manifest.json` with the libraries' versions. Hosted runners vary in CPU, so absolute times move between sweeps; the comparison between solvers in one sweep is what the charts show.

More solvers and settings are in `results/<suite>_rust/summary.md`; see `bench/baselines.py`.

### Reproduce

The charts above record the 0.3.4 sweep. The current [compact configs](bench/configs/compact)
sample 50 Stringer cells across all ten equations (500 fits). The synthetic comparison
uses ten curves per family and size, each with near and far starts. It retains the three
scalable families through p=99 and adds [ten shapes](bench/suites/shapes.py) covering peaks,
growth, kinetics, modulated signals and three-variable models. That gives 500 synthetic fits
and 1,226 fits across five suites. The parallel runs omit MGH, leaving a 1,123-fit queue.
Regenerate both baseline and fitter records together.
For the earlier sample sizes pass an explicit path such as
`bench/configs/synthetic_scale.toml`. The [gate panel](docs/calibration/panel-v2.md) selects from 2,768 pinned
pre-release cases. STC times 118 cases and checks 21 additional frontier cases. LTC
times 1,065 and checks 201 more. Both time all ten new shapes.

The synthetic `--fitter` run also writes `results/synthetic_scale_rust/scale.jsonl`.
This separate package-only diagnostic fits one near start for coupled tanh and exponential
mixtures at p=128, 256, 512 and 999 with 4p observations. It logs compilation and fit times,
steps and initial and final raw mean squared errors. Solver budgets are 250, 500, 1500 and 5000 ms respectively.
A deadline can overrun during dense algebra. The watchdog allows 8, 8, 12 and 20 seconds including
setup (eight runs, 96 seconds of timeout allowance). A `watchdog` row means the process
timed out. These rows are excluded from pooled scores, parallel runs and the gate.

Needs [uv](https://docs.astral.sh/uv/) and [cargo](https://rustup.rs/). The [benchmark inputs](bench/fixtures/README.md) for the published charts ship with the Git checkout.
The commands below reproduce the previous suite list offline after installation. The Stringer
fixture is for noncommercial use only (CC BY-NC 4.0).

```bash
uv sync --locked
uv run --offline --no-sync -m bench.prepare
for s in nist_strd mgh fitbenchmarking synthetic_scale stringer2019_gratings; do
  uv run python -m bench run $s && uv run python -m bench run $s --fitter; done
uv run python -m bench.figure
```

The optional SAGE-Fit experiment is separate. Running `uv run -m bench.fetch_sagefit`
clones external Python code that the experiment executes. Only use trusted sources.

The next release chart sweep also includes soil retention, E. coli growth, XPS,
corporate investment and impedance. For the expanded sweep or the v4 gate, run
`uv run --no-sync python -m bench.fetch_pstr` after `bench.prepare`.
This verifies and converts the [Hansen replication archive](bench/PSTR.md) locally.
The source and converted panel stay outside the repository.

For iterating on the fitter itself, `python -m bench.jobqueue` is a local queue of quick
`quick-micro` / `quick-package` runs: one worker executes timing jobs one at a time, so
parallel ideas cannot confound each other. See [docs/queue.md](docs/queue.md).

## Contributing

Changes go through a benchmark gate, and AI agents are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT; downloaded benchmark data keeps its own.
