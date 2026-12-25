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

`status` says how the fit ended: `converged` (a stopping test was met, possibly
at a local minimum), `stalled` (it stopped on its own without meeting one, or a
model with a square root has a parameter with no effect on the data),
`deadline`, `max_iterations` or `max_nfev` (that budget ran out) or `failure`.
In Python, `success` means `converged` with a finite loss, as in SciPy, and
`Pool.fit_many` reports a job that could not run as `error`. The
[definitions](docs/definitions.md) give the details.

A finite `loss` identifies usable best-so-far `params`, including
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

symbfitrs 0.4.0 from PyPI against one setting per library fixed in advance, on 1,565 problems.
Each problem is judged on one objective
([how each is judged](docs/benchmarks.md#what-counts-as-success)).

**Parameter recovery** (547 problems): the true parameters are known, so the chart shows how
quickly each solver reaches them.

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-recovery-dark.png"><img alt="Share of recovery problems solved to the strict target against time per fit, up to 10 ms. Synthetic noise-free, 185 problems: symbfitrs 86% at 1 ms and 99% at 10 ms, against 70% and 77% for MINPACK. Noise audit, 362 problems: symbfitrs leads below 0.5 ms but ends at 85% at 10 ms, against 98% for GSL and Ceres and 95% for MINPACK. Python solvers with finite differences start about ten times later." src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-recovery-light.png"></picture>

symbfitrs is first to the answer and recovers 99% of noise-free problems by 10 ms. On
noisy samples it stops early more often than GSL, Ceres and MINPACK, an
[open opportunity](docs/competitive-advantage.md#opportunities-for-improvement).

**Fixed reference loss** (148 problems): the minimum is certified or computed exactly.

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-fixed-dark.png"><img alt="Share of fixed-loss problems solved to the strict target against time per fit, up to 10 ms. NIST, 27 problems: symbfitrs 100% by 1 ms, against 89% for MINPACK. Moré–Garbow–Hillstrom, 36 problems: symbfitrs 73% at 10 ms, against 69% for GSL. Ill-conditioned synthetic, 65 problems: symbfitrs 62%, no other solver above 18%. Impedance and investment linear optima, 20 problems: symbfitrs 100% by 0.1 ms, MINPACK, GSL and Ceres 100% by 10 ms." src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-fixed-light.png"></picture>

**Best found** (870 problems): measured data with no known minimum. Since the reference is the
lowest loss any solver found, the chart compares symbfitrs with each solver head to head on
the same problem and start.

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-best-found-dark.png"><img alt="Best found, 870 problems, 10 ms per fit: how often symbfitrs finds a lower loss than each solver, a tie, or a higher one. MINPACK: 40% lower, 45% tie, 15% higher. GSL native: 41%, 43%, 15%. Ceres C++: 65%, 29%, 6%. varpro crate: 65%, 32%, 2%. Every Python solver: 72% or more lower and at most 4% higher." src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-best-found-light.png"></picture>

Against the strongest rivals, MINPACK and GSL, symbfitrs finds the lower loss almost three
times as often as it finds the higher one.

More: [method and how to reproduce](docs/benchmarks.md#published-charts) ·
[where symbfitrs shines, by problem structure and size](docs/competitive-advantage.md) ·
[parallel fits and queue throughput](docs/benchmarks-parallel.md) (2.97× with 5 workers on 4 threads).

## Contributing

Changes go through a benchmark gate, and AI agents are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT; downloaded benchmark data keeps its own.
