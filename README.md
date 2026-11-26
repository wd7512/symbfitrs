# nlfit-mde

Minimum decisive experiment (spec: [`docs/MDE.md`](docs/MDE.md)): which optimiser most
reliably fits smooth nonlinear equations (< 100 parameters) under a ~25 ms CPU budget?

6 solvers × 3 equation families × 4 parameter counts (2, 8, 32, 96) × 2 starts (near / far)
= 144 single-threaded FP64 fits, one invocation in ~3 s.

## Run

```bash
uv sync
uv run nlfit-mde run          # benchmark (worker under 9 s watchdog) + report
uv run nlfit-mde report       # re-summarise an existing results/records.jsonl
uv run pytest                 # Jacobian FD checks, scoring, solver smoke tests
```

Outputs in `results/`: `records.jsonl` (every run, full loss history, streamed),
`records.csv` (flat), `summary.md` (all tables + decision), `success_vs_time.png`.

## Layout

| Module | Role |
|---|---|
| `config.py` | Seed, grid, budgets, targets, fixed solver defaults, thread env |
| `models.py` | Equation families with analytic Jacobians; separable basis kernels for VarPro |
| `problems.py` | Deterministic fixtures, bounded true parameters, near/far starts |
| `evaluator.py` | `TimedEvaluator`: deadline checks, eval timing/counting, loss history, best θ |
| `solvers/` | `adam`, `lbfgs` (SciPy L-BFGS-B), `gauss_newton`, `lm` / `trf` (SciPy `least_squares`), `varpro_lm` |
| `runner.py` | One fit → one self-contained record (failures kept) |
| `worker.py` | Setup, warm-up, seeded shuffle, streamed JSONL, cooperative global deadline |
| `watchdog.py` / `cli.py` | Parent process: single-thread env, kill at 9 s, then report |
| `scoring.py` | Checkpoint scoring (no late credit), time-to-target, best-so-far curves |
| `report.py` / `plotting.py` | Tables, multi-start view, decision rule, plot |

## Design notes

- **Loss:** `mean((f-y)^2) / max(mean(y^2), 1e-12)`; prediction loss, not parameter error.
- **Timing:** `perf_counter_ns`; each finite trial loss is time-stamped when it becomes
  available; checkpoint B credits only losses with `t <= B` (native overruns are logged,
  never back-credited).
- **Defaults (untuned):** Adam lr 0.01 on θ/scale (scale = box max |θ|); L-BFGS on the same
  scaling; GN = SVD `lstsq` step + up to 30 halvings; LM/TRF/VarPro tolerances 1e-14.
- **VarPro:** SVD inner solve (rank-revealing, no inverse), Kaufman Jacobian, outer MINPACK
  LM; it scores the reconstructed full θ. On `coupled_tanh` (no linear params) it runs as
  plain LM and is labelled `varpro_lm (LM fallback)`.
- **Iterations** are solver-defined (see `summary.md`); for SciPy `lm`/`trf` an iteration is
  the interval between Jacobian evaluations.
- **Threads:** BLAS env vars set to 1 before the worker imports NumPy, plus `threadpoolctl`.
  On macOS NumPy uses Accelerate, which threadpoolctl can't see; `VECLIB_MAXIMUM_THREADS=1`
  governs it.
