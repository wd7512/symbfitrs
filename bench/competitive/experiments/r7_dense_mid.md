# R7: small dense p 9-32 vs MINPACK

Hypothesis: MINPACK's 0.77x time ratio in this cell comes from a few problems
with many cheap iterations, where symbfitrs' per-step overhead dominates.

## Design

Step 1 (no fits): from `docs/competitive/evidence/sweep-0.4.0/cases.csv.gz`,
take suites mgh/nist_strd/fitbenchmarking with 9<=p<=32 and tabulate per
start/per problem strict success and minpack_rs/symbfitrs `ttt_strict`.

Step 2 (traces): rebuild slow problems (geomean ratio < 1, or symbfitrs
fails strict while MINPACK solves) with bench loaders - MGH-only here, so
no downloads. Each fit runs in a fresh subprocess (90 s timeout; `/usr/bin/time`
peak RSS when present, else the child's `ru_maxrss`):

- `symbfitrs`: `fit_with_history` via the sweep's indicator-column export
  (`bench.fitter.export.symbolic_form`), budget 25 ms; history times
  shifted by elapsed-minus-last-history (pilot-0.3.4 convention).
- `scipy_lm`: `scipy.optimize.least_squares(method="lm")` (MINPACK
  algorithm, FD Jacobian as in the sweep) on the bench residual; its
  reported nfev is an iteration-count proxy only (local wall times include
  Python/FD overhead and are not the native MINPACK race).

Threads pinned to 1. Thresholds for traces: MGH reduction targets,
loose 1e-3 / strict 1e-7 of (L0 - f*), L0 = SSE at the start.

## How to run

    uv run --no-sync python -m bench.competitive.experiments.r7_dense_mid --out DIR          # full trace (25 cases x 2 solvers)
    uv run --no-sync python -m bench.competitive.experiments.r7_dense_mid --out DIR --quick  # step 1 + worst case

Writes `DIR/r7.json`, `DIR/report.md`, `DIR/meta.json`. No cases.csv.

## Smoke result (--quick, this machine)

Script runs end to end in ~5-10 s on one core. Step 1 reproduces the
register cell exactly: 18 problems, 49 cases, strict 45 (symbfitrs) vs
46 (minpack_rs), geomean ratio 0.769. The traced quick case
(penalty1_n10@10x0, the worst ratio 0.138) ran both solvers: symbfitrs
93 steps / 101 nfev at ~6.4 us/step; SciPy LM reported nfev 45.
These are smoke numbers only - the integrator's full run decides.

## Limitations / caveats

- Traces use published f* as reference; the sweep used given_or_best, so
  thresholds can differ slightly where best-found < f*.
- MGH reaches symbfitrs via indicator columns (all m residuals on all m
  rows per evaluation); traces keep that sweep route/pessimism by design.
- Only MGH is traced (non-MGH would be `unsupported`); ENSO/FB are not
  slow here. `/usr/bin/time` absent here: RSS is child `ru_maxrss`.
- Local SciPy LM is FD/Python; only its counts are used, not its times.
  Quick-mode mechanism numbers cover one case.

## Estimated full-run time

Extrapolated in meta.json from the smoke children (~2-5 s each):
roughly 2-4 minutes for 50 child fits on one idle core, plus extra
symbolic-Jacobian build time for watson_n9 children.
