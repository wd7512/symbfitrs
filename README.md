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

## Benchmarks

The [benchmark reports](docs/benchmarks.md) answer three separate questions.

- **Parameter recovery** — did the fit recover every identifiable generating parameter?
- **Fixed reference** — did the fit reach an independently established loss?
- **Competitive optimisation** — did the fit match this experiment’s best observed loss?

Each chart shows loose and strict accuracy. Scheduled starts count even when fits fail.
The reports show the fraction of starts passing for each problem, averaged equally over problems.
A best-found loss can change with the solver roster and budget. It carries no certification.

### Reproduce

The [compact configs](bench/configs/compact)
sample 50 Stringer cells across all ten equations (500 fits). The synthetic comparison
uses ten curves per family and size, each with near and far starts. It retains the three
scalable families through p=99 and adds [ten shapes](bench/suites/shapes.py) covering peaks,
growth, kinetics, modulated signals and three-variable models. That gives 500 synthetic starts
and 1,226 starts across five suites per solver and cap. The parallel runs omit MGH, leaving a 1,123-start queue.
Regenerate both baseline and fitter records together.
For the earlier sample sizes pass an explicit path such as
`bench/configs/synthetic_scale.toml`. The [gate panel](docs/calibration/panel-v2.md) selects from 2,768 pinned
pre-release cases. STC times 118 cases and checks 21 additional frontier cases. LTC
times 1,065 and checks 201 more. Both time all ten new shapes.

The separate `bench run synthetic_scale --fitter` command also writes `results/synthetic_scale_rust/scale.jsonl`.
This separate package-only diagnostic fits one near start for coupled tanh and exponential
mixtures at p=128, 256, 512 and 999 with 4p observations. It logs compilation and fit times,
steps and initial and final raw mean squared errors. Solver budgets are 250, 500, 1500 and 5000 ms respectively.
A deadline can overrun during dense algebra. The watchdog allows 8, 8, 12 and 20 seconds including
setup (eight runs, 96 seconds of timeout allowance). A `watchdog` row means the process
timed out. These rows are excluded from pooled scores, parallel runs and the gate.

Needs [uv](https://docs.astral.sh/uv/) and [cargo](https://rustup.rs/). The [benchmark inputs](bench/fixtures/README.md) ship with the Git checkout.
Once the dependencies are installed, preparation works offline. The Stringer
fixture is for noncommercial use only (CC BY-NC 4.0).

```bash
uv sync --locked
uv run --offline --no-sync -m bench.prepare
uv run python -m bench.figure nist_strd mgh fitbenchmarking synthetic_scale stringer2019_gratings
```

The optional SAGE-Fit experiment is separate. Running `uv run -m bench.fetch_sagefit`
clones external Python code that the experiment executes. Only use trusted sources.

The comparison runs each solver afresh at every shared cap. It writes a manifest, summary, per-start results, tolerance sensitivity and four charts per objective under `results/comparison/`. The hosted [chart workflow](.github/workflows/benchmark-charts.yml) packages those files for review.

For iterating on the fitter itself, `python -m bench.jobqueue` is a local queue of quick
`quick-micro` / `quick-package` runs: one worker executes timing jobs one at a time, so
parallel ideas cannot confound each other. See [docs/queue.md](docs/queue.md).

## Contributing

Changes go through a benchmark gate, and AI agents are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT; downloaded benchmark data keeps its own.
