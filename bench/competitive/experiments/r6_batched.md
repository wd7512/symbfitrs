# R6 — compile-once/fit-many vs process pools (batched throughput)

## Hypothesis
On a queue of many small fits, symbfitrs' `Pool` clears the queue ≥5× faster than Ceres or SciPy in a process pool of equal size, compile and setup included (backlog R6).

## Design
- **Queue (documented substitute):** the README 1,123-fit queue needs prepared external suites (NIST/FitBenchmarking/Stringer via `bench.prepare`), unavailable offline. We build the compact `synthetic_scale` queue with the bench's own builders/export: `bench.suites.synthetic` (exp_mixture/sin_mixture/coupled_tanh × p∈{2,8,32,64,99} × 10 curves) + `bench.suites.shapes` (10 shapes × 10 curves), near+far starts, exported via `bench.fitter.export.symbolic_form` as in `bench.fitter.package_run`. Full: 250 problems, **500 fits, 25 distinct models**. `--quick`: first 40 fits of the seed-42 permutation. Budget **100 ms/fit**.
- **Solvers (equal workers w):** `symbfitrs` = `Pool(threads=w).fit_many`; `scipy_lm` = `least_squares(method="lm")` defaults (FD Jacobian) in a fork `multiprocessing.Pool(w)`, each worker building its own residual by SymPy `lambdify` (function only, numpy modules); `ceres_lm` = `bench.baselines.ceres_lm` (pyceres defaults, forward-FD Jacobian) in `Pool(w)` on the same lambdified residual. SciPy/Ceres use a tracked residual raising at 100 ms; tracked best-so-far loss/theta is used, as in `bench.runner`. Same data/starts/targets for all: absolute normalised-MSE loose 1e-6 / strict 1e-10 (reference 0).
- **Modes:** `unamortised` = compile inside timed queue (symbfitrs: expression jobs grouped by variables, compiled once per distinct model; mp workers: compile on first encounter). `amortised` = distinct models precompiled before the timer (mp: initializer preload + barrier). `setup_s` = total compile work; symbfitrs-unamortised is a parent proxy compile (`fit_many` does not report it).
- **Outputs:** `throughput.csv` per (solver, workers, mode); `cases.csv` for w=1 per contract — each fit in a fresh subprocess under `/usr/bin/time -f peak_rss_kib=%M` (20 s timeout), `ttt_*` from best-so-far history (symbfitrs history shifted by elapsed − last history time, as in `scale_pilot.py`). Throughput peak RSS: `/proc` VmRSS summed over the process tree every 20 ms during the timed wall. Workers w∈{1,2,4} full, {1,2} quick; thread env pinned to 1; seed 42.

## How to run
```bash
uv run --no-sync python -m bench.competitive.experiments.r6_batched --out DIR          # full: 500 fits, w=1,2,4
uv run --no-sync python -m bench.competitive.experiments.r6_batched --out DIR --quick  # smoke: 40 fits, w=1,2
uv run --no-sync python -m pytest tests/unit/test_experiments_r6_batched.py -q
```

## Smoke result (not a result)
`--quick` under `taskset -c 0` finished in ~70 s (40 fits; w=2 contended on one core, so it says nothing about scaling). All 120 fresh-subprocess case fits `ran`. Pinned-core queue walls were ~0.12 s (symbfitrs) vs ~1.3–1.7 s (SciPy/Ceres) per 40-fit pass; cases solved 40/40 vs 35–36/40 loose. Recorded only to prove the harness runs; **do not quote as findings**. Solved counts differ by 2–3 fits between pooled queue and fresh-subprocess cases (100 ms deadline noise).

## Limitations / caveats
- Substitute queue (500 synthetic/shapes fits), not the README 1,123-fit queue; label the batched row accordingly when folding into the map.
- Lambdify builds the function only; SciPy/Ceres use FD Jacobians like the README Python baselines (not native C++ autodiff Ceres). FD perturbation evaluations enter best-so-far history, as in `bench.runner`.
- `setup_s`: symbfitrs-unamortised is a proxy; mp-amortised preload is summed from per-worker reports after a barrier (best-effort assignment).
- Throughput RSS sums VmRSS over the tree (shared/fork pages counted per process); amortised rows exclude the prebuild phase. Child `setup_ms` includes first library import in that fresh process.
- Script is 408 lines (over the 250-line ideal) — three solver paths, pooled queues, fresh-subprocess cases and tree-RSS sampling; `ruff check`-clean, not `ruff format`-clean.

## Estimated full-run time
~19 min on an idle machine (smoke elapsed × (500/40) × 1.3, dominated by the 1,500 fresh-subprocess case fits); `meta.json` carries the same estimate and method.
