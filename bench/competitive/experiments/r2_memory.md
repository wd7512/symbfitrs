# R2 — Where does symbfitrs' extra peak memory go at p=1,000?

Implements experiment R2 (`docs/competitive/methodology.md`, #291). Measure only.

## Hypothesis

More than half of symbfitrs' incremental peak RSS at p=1,000 (over idle imports) is dense
m×p copies — Problem.x columns, tape Bound buffers, the solver Jacobian, J'J clones —
beyond the theoretical m·p·8 + p²·8 ≈ 38 MiB workspace.

## Design

Pilot problem exactly as in `docs/competitive/evidence/pilot-0.3.4/scale_pilot.py`:
y = tanh(Aθ) + 0.1·sin(Aθ), A[rng seed 20261216+p] ~ N(0, 1/p), n=4p, start θ=0,
`fit_with_history(..., budget_ms=60000)`. Threads pinned to 1.

Per p, in fresh subprocesses: (1) native staged run — VmRSS/VmHWM after imports, data,
compile, fit (2 ms VmRSS poll during fit); whole-process peak = final VmHWM (the
`/usr/bin/time %M` equivalent; that binary is absent here, VmHWM cross-checked by poll).
(2) massif run (`--pages-as-heap=no --time-unit=ms`): peak snapshot + useful-heap verified
via `ms_print`, trees parsed from massif-out; idle baseline from an imports-only run.

The `_core.abi3.so` is stripped (bare-address Rust frames), so buffers are named by
live block size/stack matched to the `src/` inventory (`Problem.x`, `Bound` buffers,
Jacobian `js`, J'J gram/clones). Route check: `model.linear == []` (full LM) in children.

Scaling: incremental RSS at p∈{250,500,1000} fit vs m·p and p² (exactly collinear at
n=4p — both reported, equivalent; the log–log slope is the informative number).

## How to run

    uv run --no-sync python -m bench.competitive.experiments.r2_memory --out DIR [--quick]

`--quick`: p=100 native + p=100 massif (~6 s). Full (integrator): native p∈{250,500,1000},
massif p∈{500,1000}. Writes `DIR/memory.json` + `DIR/report.md` (massif files kept as
evidence). No cases.csv, per the R2 brief override.

## Smoke result (p=100 only — not a finding)

Native: idle 29.7 MiB → fit peak (VmHWM) 39.0 MiB (incremental 9.3 MiB, 7 steps).
Massif: peak heap 8.56 MiB (= ms_print exactly), 2 live m·p·8 Rust blocks + tape
buffers by size; named buffers = 72.2% of incremental heap at p=100 (small denom.).

## Estimated full-run time

≈224 s (3.7 min) from the p=100 smoke: fit ∝ p³ (gram work ~m·p²), massif ≈30× native
fit + idle overhead. Dominated by massif at p=1,000; native runs alone are seconds.

## Known limitations / caveats

- Stripped extension: buffer names are size/stack matches to the src/ inventory, not
  symbol attributions. m·p-sized Rust blocks lump Problem.x columns, the solver
  Jacobian and any factorization clone; counts of such blocks are the robust output.
- Massif peak within its default 1% peak-inaccuracy; RSS peak (VmHWM) is exact.
  Incremental heap and incremental RSS differ by non-heap RSS/allocator retention.
- Single seed per p (the pilot seed); n=4p only (m·p vs p² unidentifiable, see above).
- The tanh-start estimator (`src/tanh_init.rs`) does not fire here (root op is `+`).
- Script is ~520 lines (over the ~250 lean guideline): massif parser + report included.
