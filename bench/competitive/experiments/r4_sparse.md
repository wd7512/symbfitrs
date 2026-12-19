# R4 — sparse / local-dependency fixtures (`r4_sparse`)

## Hypothesis
On block-structured problems, Ceres with a sparse solver beats symbfitrs' dense path by >=10x
from p>=500 (experiment R4 in `docs/competitive/methodology.md`).

## Design
- `local_peaks`: sum of K Gaussians `h_k exp(-((x-c_k)/w_k)^2)`, centres 1 apart on `[0,K]`,
  widths 0.04-0.07, heights 0.5-2 (p=3K); each observation is carried by its nearest two peaks.
- `spline`: piecewise-linear hat basis with J free coefficients over `[0,1]` (exactly two hats
  per observation) plus 3 global nonlinear shape parameters `(C,mu,sigma)` (p=J+3).
- Noise-free data from a random truth (fixed seeds); identical "near" start for all solvers
  (heights/coefficients x0.95, centres +0.05*width, widths x1.05, globals ~5%). Targets:
  absolute MSE loose 1e-8, strict 1e-12.
- Grid: p~{50,100,250,500,1000,2000,5000} x n:p {2,4,16,64} x 3 seeds x 5 solvers. Dense
  solvers are skipped (no row, `meta.json:skipped_dense`) when `n*p*8` exceeds 4 GiB.
- Solvers, all exact analytic derivatives: `symbfitrs` (symbolic full expression,
  `fit_with_history`; compile recorded as setup), `ceres_sparse` (pyceres SPARSE_NORMAL_CHOLESKY,
  one residual block/observation over only its local parameter blocks), `ceres_lm` (pyceres
  DENSE_NORMAL_CHOLESKY, one block), `scipy_trf_sparse` (`trf`+LSMR+`jac_sparsity`), `scipy_lm`.
- Each fit is a fresh subprocess under `/usr/bin/time -f peak_rss_kib=%M` (child `ru_maxrss`
  fallback where GNU time is absent); 60 s fit cap enforced per solver, 240 s external backstop.
  Time-to-target excludes setup, from a best-so-far history in the child (symbfitrs shifted per
  the pilot; Ceres from per-iteration accepted-cost callbacks). One thread pinned everywhere.

## How to run
```
uv run --no-sync python -m bench.competitive.experiments.r4_sparse --out DIR          # full grid
uv run --no-sync python -m bench.competitive.experiments.r4_sparse --out DIR --quick  # smoke
```
Writes `DIR/cases.csv` + `DIR/meta.json`, prints a summary table.

## Smoke result (--quick, p~50/100, n:p=4, 1 seed; 20 fits, all "ran")
Median strict time-to-target over 4 cases/solver (ms, shared machine, one core): symbfitrs 2.7,
ceres_lm 3.4, scipy_lm 4.0, ceres_sparse 39.9, scipy_trf_sparse 127. Smoke only checks the
harness; it says nothing about the p>=500 hypothesis.

## Known limitations / caveats
- Ceres ttt is at iteration-end callbacks, others at every objective evaluation (<1 iteration apart).
- pyceres sparse evaluates one *Python* cost function per observation per iteration, so fit
  times include that interface overhead (block building is setup, inside the 240 s backstop).
- symbfitrs sees the full-sum expression; other solvers use fixed nearest-two-peaks / two-hats
  local sets (equivalent at the truth to <1e-22, but slightly different if a solver wanders far).
  Any symbfitrs edge may also come from its automatic linear (VarPro) detection, as shipped.
- At large p the symbfitrs expression has O(p) terms; compile may dominate wall time (recorded
  as setup) or hit the external backstop (-> `timeout`).

## Estimated full-run time
~2.2-3.5 h by the `meta.json` estimator (median smoke overhead + smoke fit time scaled by n
(sparse) / n*p (dense), capped at 60 s/fit; smoke repeats gave 7788 s, 8949 s and 12669 s). This lower
bound is below ~4 h, so the 60 s cap is kept, but compile/iteration growth is not extrapolated:
the true run may exceed it. Budget accordingly.
