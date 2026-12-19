# R3 — Observation-count scaling (`r3_large_n`)
Module: `bench/competitive/experiments/r3_large_n.py` · Suite/dataset: `r3_large_n` · Issue #291 backlog R3.
## Hypothesis
For p in {4, 32}, symbfitrs' time-to-target grows ≤1.2× per doubling of n up to n=10⁷, and its whole-process peak RSS stays within 2× of the data footprint (x+y bytes, in meta.json).

## Design
- Families: `exp_mixture` (separable, VarPro-detected linear amplitudes) and `coupled_tanh`
  (structured, `tanh(sum t_k cos(kπx)/sqrt(p))`), expressions compiled once per fit with
  `symbfitrs.compile`; non-torch derivatives come from that same compiled model.
- Data: x on [0,1] (n points), noise-free y from a random truth (boxes/stratified rates as in
  `bench/suites/synthetic.py`); "near" start, `near_scale=0.05`. Truth and start depend only on
  (family, p, seed), so they are identical across n — only n varies along a scaling series.
- Full grid: families × p∈{4,32} × n∈{10²…10⁷} × 3 seeds × 7 solvers = 504 fits.
  Targets: absolute MSE loose 1e-8 / strict 1e-12. Cap 30 s/fit.
- Solvers: `symbfitrs` (fit_with_history, budget=cap), `scipy_lm`/`scipy_trf` (least_squares, analytic jac), `scipy_l_bfgs` (gradient from model.jacobian), `ceres_lm` (pyceres DENSE_QR LM, tolerances 1e-15), `torch_adam` (mini-batch Adam lr 1e-3, batch 1024, autograd on a hand-written torch translation of each family), `sarah` (pilot SARAH recursion, lr=0.05p, batch 1024). Settings/labels are recorded per solver in meta.json.
- Isolation: each fit is a fresh subprocess, `/usr/bin/time -f peak_rss_kib=%M`-wrapped when
  present; a parent wall-clock timeout (cap+5 s) kills only the worker python (not the `time`
  wrapper). Workers flush every objective evaluation (t, MSE) to a history file, so a hard-killed
  fit still yields time-to-target. symbfitrs history times are shifted by (elapsed − last history
  time), as in the pilot. Setup (data gen, compile, imports) is excluded from timing, recorded
  as `setup_ms`. Thread env vars pinned to 1; deterministic seeds.
- Dense-Jacobian skip rule: a solver forming the n×p Jacobian is omitted (no row, listed in
  meta.json `skipped_combinations`) when that Jacobian exceeds 4 GiB. On this grid the largest
  is 32×10⁷×8 B = 2.56 GiB, so **nothing is skipped** (verified in the unit test).

- Memory guard: each worker runs under a 10 GiB address-space limit (`RLIMIT_AS`), so a fit
  too large for the machine is recorded as an `error` row with a MemoryError message instead of
  starving the host (the first hosted full run lost its runner this way).

## How to run
```
uv run --no-sync python -m bench.competitive.experiments.r3_large_n --out DIR            # full, ~1.5 h estimated
uv run --no-sync python -m bench.competitive.experiments.r3_large_n --out DIR --quick    # smoke: p=4, n∈{1e2,1e3,1e4}, 1 seed, cap 10 s
```
Writes `DIR/cases.csv` (rows flushed per fit) and `DIR/meta.json`.

## Smoke result (dev sandbox, 4-core Xeon, `taskset -c 0`, cap 10 s — not a scaling result)
52.5 s wall, 42 rows, 0 skipped. symbfitrs/scipy_lm/scipy_trf/scipy_l_bfgs/ceres_lm: all 6 ran
and hit strict (median strict ttt 1.3 / 9.1 / 10.1 / 11.2 / 5.9 ms). sarah: 3 ran+hit (coupled_tanh),
3 timeout with no hit (exp_mixture). torch_adam: 6×`unsupported` — torch is not installed in this
sandbox (see caveats).

## Estimated full-run time
≈5,452 s (~91 min) by the meta.json method: per (solver, family), scale the largest-smoke-n fit
elapsed by (n/n_smoke)·(p/p_smoke), capped at 30 s, plus per-solver median subprocess overhead,
summed over all 504 fits. Worst case if every fit caps out: 504×30 s ≈ 4.2 h plus overhead.

## Known limitations / caveats for the integrator
- **This sandbox lacks torch and `/usr/bin/time`.** torch rows are `unsupported` here; on a machine
  with torch they will run (estimate treats them as cap-length). Without `/usr/bin/time`, RSS falls
  back to the worker's own `ru_maxrss`; with it, peak RSS comes from the wrapper (preferred).
- Mini-batch solvers record full-data MSE only at epoch ends, so their ttt granularity is one epoch;
  dense solvers record every evaluation. A 500 ms hit-window grace covers symbfitrs' shifted
  deadline tail and epoch-end overshoot (documented in meta.json).
- SARAH uses batch 1024 (pilot used 128 at n=4p) to keep per-epoch passes O(n); lr=0.05p as pilot.
  Its exp_mixture timeouts at the smoke cap reflect that fixed lr, not a bug.
- Smoke n≤10⁴/p=4 only: **do not read any scaling claim from it.** The full run is the measurement.
- Dense solvers at n=10⁷, p=32 allocate a 2.56 GiB Jacobian per evaluation; expect timeouts and multi-GiB RSS there — that is part of what is being measured. RSS at small n is interpreter-dominated.
