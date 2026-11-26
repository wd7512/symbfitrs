# nlfit-mde

Benchmark of CPU nonlinear least-squares optimisers under tiny time budgets
(per-fit milliseconds), built from the minimum decisive experiment in
[`docs/MDE.md`](docs/MDE.md). Solvers: Adam, L-BFGS, Gauss–Newton, Levenberg–Marquardt,
trust-region reflective and variable projection + LM.

## Quick start

```bash
uv sync                                   # add --extra parquet for Parquet/Feather input
uv run nlfit-mde run                      # the synthetic MDE (configs/mde_synthetic.toml), ~3 s
uv run nlfit-mde run --config configs/examples/nist_misra1a.toml
uv run nlfit-mde run --config configs/examples/damped_curves.toml
uv run nlfit-mde inspect --config <cfg>   # validate a config and preview problems, no timing
uv run nlfit-mde report --config <cfg>    # rebuild the report from saved records
uv run pytest
```

Each run writes `results/<experiment>/` (git-ignored): `records.jsonl` (every fit with
its full loss history, streamed), `records.csv`, `summary.md` (all tables and the
decision) and `success_vs_time.png`.

## Using your own data

Put files in `data/`, write a config in `configs/`, run `inspect`, then `run`. Any
tabular format (CSV/TSV/text/Parquet/Feather/JSON/NPZ), long or wide layout, many
curves per file, optional per-point sigma, several candidate equations per dataset
written as expression strings. See [`data/README.md`](data/README.md).

## Layout

```
configs/                 experiment TOML files (mde_synthetic + examples/)
data/                    datasets (git-ignored except README and examples/)
docs/MDE.md              the experiment specification
scripts/                 helper scripts (example data generation)
src/nlfit_mde/
  experiment.py          config schema (pydantic) + loader
  problem.py             Problem: model + curve + starts + reference
  models/                Model interface; built-in families; SymPy expression models
  datasets/              synthetic fixtures; table readers; start generation
  evaluator.py           TimedEvaluator: deadlines, timing, counts, loss history
  solvers/               adam, lbfgs, gauss_newton, lm/trf (SciPy), varpro_lm
  runner.py              one fit -> one record
  worker.py              setup, warm-up, seeded shuffle, streamed JSONL
  watchdog.py, cli.py    parent process: single-thread env, hard kill, report
  scoring.py             checkpoint scoring (no late credit), references
  report.py, plotting.py tables, decision rule, plot
  inspect_cmd.py         `nlfit-mde inspect`
tests/
```

## Method notes

- **Loss:** weighted residual `r = w (f - y)`; `loss = mean(r^2) / max(mean((w y)^2), 1e-12)`.
  Success = `loss - reference <= target`. Prediction loss, not parameter error.
- **Timing:** `perf_counter_ns`. Every finite trial loss is timestamped when available;
  checkpoint B credits only `t <= B`. Overruns are logged, never back-credited.
  Coverage cut short by a deadline is reported, never counted as failure.
- **Solver defaults are fixed, not tuned** (`config.py`): Adam lr 0.01 and L-BFGS on
  θ/scale; GN = SVD `lstsq` step + up to 30 halvings; LM/TRF/VarPro tolerances 1e-14.
- **Models:** expressions are parsed, differentiated and lambdified once with SymPy
  (shared across all curves). Conditionally linear parameters are detected
  automatically, so VarPro works on any model of the form `Phi(beta) @ alpha + c(beta)`.
  Without linear parameters it falls back to plain LM, labelled `varpro_lm (LM fallback)`.
- **Threads:** BLAS env vars are set to 1 before the worker imports NumPy, plus
  `threadpoolctl`. On macOS NumPy uses Accelerate, governed by `VECLIB_MAXIMUM_THREADS`.
- Expressions are parsed with SymPy, which evaluates Python: only run configs you trust.
