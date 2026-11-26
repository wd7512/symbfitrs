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

## Benchmark suites

```bash
uv run python scripts/fetch_benchmarks.py           # NIST .dat files + pinned FitBenchmarking & SAGE-Fit clones -> data/external/
uv run nlfit-mde run --config configs/benchmarks/<name>.toml
```

| Config | Suite | Tests | Success criterion |
|---|---|---|---|
| `nist_strd` | [NIST StRD](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml), 27 problems × 2 official starts | certified accuracy | relative: L − R ≤ τ·R, plus parameter LRE vs certified values |
| `mgh` | Moré–Garbow–Hillstrom (1981), 35 problems × x0/10x0/100x0 | difficulty, scaling | Moré–Wild reduction: L − R ≤ τ(L0 − R) |
| `synthetic_scale` | built-in families, p ∈ {2, 8, 32, 64, 99}, 1,005 curves | size scaling | absolute (noise-free, R = 0) |
| `sagefit_spb` | [SAGE-Fit](https://github.com/CAS-CLab/SAGE-Fit) Structure-Progress Bank, 20 × 10 candidates | ranking candidates | NMSE ≤ 3·S_ref; Kendall τ, top-1, lost rate |
| `fitbenchmarking` | [FitBenchmarking](https://github.com/fitbenchmarking/fitbenchmarking) Mantid problems (69 of 75) | real data | relative to best found |
| `stringer2019_gratings` | Stringer et al. (2019) V1 drifting gratings, 2,110 cells × 10 candidate tuning equations; *not a benchmark* — true equation unknown | how far / how fast MSE falls | relative to best training MSE found |

### Stringer 2019 gratings (unknown equation)

```bash
uv run python scripts/fetch_benchmarks.py stringer2019 --edgar-repo ~/Repos/edgar-deepseek   # -> data/external/stringer2019/gratings.npz
uv run nlfit-mde run  --config configs/benchmarks/stringer2019_gratings.toml              # Python baselines
uv run nlfit-mde rust --config configs/benchmarks/stringer2019_gratings.toml --merge results/stringer2019_gratings/records.jsonl
```

Same flow and report as every other suite. The export runs inside the edgar-deepseek
environment so eligible cells, their trials and normalisation match edgar's; every cell is
fitted on all its trials. Equations live in `src/nlfit_mde/benchmarks/stringer2019.py`
(`wrap` = angle in (−π, π], `step` = left/right width switch); starts come from a binned
peak estimate. Parameters are unconstrained (the paper model's clips
are not applied), so fits may leave edgar's feasible region.

## Rust inner optimiser

`rust/` holds `nlfit-core`: models are exported once from SymPy as CSE'd straight-line tapes
(parameter-free work hoisted), and LM / Gauss–Newton / GN→LM / VarPro variants run on them
single-threaded in FP64 with the same deadlines, checkpoints and record schema.

```bash
uv run nlfit-mde rust --config configs/benchmarks/nist_strd.toml --merge results/nist_strd/records.jsonl
```

Policies: `auto` (V0 = VarPro+LM; LM if no linear parameters; one solve if all linear),
`lm`, `gn`, `gn_lm` (GN until a full step fails, then LM), `varpro_lm`, `varpro_gn`,
`varpro_gn_lm`. Records carry static and one-step probe features for learning routing rules.
Models without a symbolic form (finite-difference Python candidates) are skipped.

### Gate for optimiser changes

```bash
uv run nlfit-mde gate build                                   # after full runs of all six suites
uv run nlfit-mde gate run --tier quick --policies auto,lm     # 48 cases, seconds
uv run nlfit-mde gate run --tier dev   --policies auto,new    # tune here
uv run nlfit-mde gate run --tier test  --policies auto,new    # accept only if test improves
```

`build` freezes every suite's problems with a fixed reference loss and the suite's own
success rule, and splits them into dev and test by group (a whole problem, function,
family or equation is on one side). `run` prints success per suite at 1/5/10/25 ms (main
checkpoint 5 ms) and the change against `auto`.

Transcriptions are tested (`tests/test_benchmarks.py`): every NIST model reproduces its
certified RSS, every MGH problem reaches its published f* (two known local minima
excepted), Mantid functions are checked against finite differences.
FitBenchmarking problems using BSpline, DynamicKuboToyabe, IkedaCarpenterPV or ties
are skipped; non-Mantid sets (SASView, Horace, CUTEst, ...) are out of scope.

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
scripts/                 example data generation; fetch_benchmarks.py; export_stringer2019.py
rust/                    nlfit-core: Rust inner optimiser + nlfit-rs bench driver
src/nlfit_mde/
  experiment.py          config schema (pydantic) + loader
  problem.py             Problem: model + curve + starts + reference
  models/                Model interface; families; SymPy expression / residual models; Python candidates
  benchmarks/            NIST StRD, MGH, SAGE-Fit SPB, FitBenchmarking, Stringer 2019 loaders
  rust_bridge/           SymPy -> tape export, `nlfit-mde rust`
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

- **Loss:** weighted residual `r = w (f - y)`; `loss = mean(r^2) / D` with
  `loss_norm` = `mean_square` (D = mean((w y)²), default), `variance` (D = var(w y), the
  SRBench/SAGE-Fit NMSE) or `sum_of_squares` (loss = Σr², MGH).
  Success (`success =`): `absolute` L − R ≤ τ, `relative` L − R ≤ τ·max(R, floor), or
  `reduction` L − R ≤ τ(L0 − R). Prediction loss, not parameter error (LRE is reported
  separately when reference parameters are known).
- **Timing:** `perf_counter_ns`. Every finite trial loss is timestamped when available;
  checkpoint B credits only `t <= B`. Overruns are logged, never back-credited.
  Coverage cut short by a deadline is reported, never counted as failure.
- **Solver defaults are fixed, not tuned** (`config.py`): Adam lr 0.01 and L-BFGS on
  θ/scale; GN = SVD `lstsq` step + up to 30 halvings; LM/TRF/VarPro tolerances 1e-14.
- **Models:** expressions are parsed, differentiated and lambdified once with SymPy
  (shared across all curves). Python candidate functions (`def equation(t, P, params)`)
  are traced to SymPy when possible, otherwise run as-is with a finite-difference
  Jacobian. Conditionally linear parameters are detected numerically near the start,
  so VarPro works on any model of the form `Phi(beta) @ alpha + c(beta)`.
  Without linear parameters it falls back to plain LM, labelled `varpro_lm (LM fallback)`.
- **Threads:** BLAS env vars are set to 1 before the worker imports NumPy, plus
  `threadpoolctl`. On macOS NumPy uses Accelerate, governed by `VECLIB_MAXIMUM_THREADS`.
- Expressions (SymPy) and candidate functions (`exec`) run Python: only use configs and data you trust.
