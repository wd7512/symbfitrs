# Non-finite-Jacobian census: measured on the locally available cases — zero aborts observed

Measured 2026-12-11 on macOS arm64 (Python 3.12.13 via `uv`), branch
`r2/census-instrument` at base `681877e` plus the instrumentation below. The gate's scored
population (`panel+frontier`) has 2,064 cases; **1,712 of them could be built locally and
were censused, and 352 could not** because their suites' data is not in this worktree
(`nist` 54, `fitbenchmarking` 68, `stringer2019` 230 — fetched with the commands under
"Data needed" below). A second, broader run over every locally buildable workload case
(3,655) also saw zero aborts. Both runs, the positive control proving the counter fires,
and what remains unverified are recorded here; no numbers below are invented or extrapolated
to the unfetched suites.

## Question

The gate counts a case as solved only when the fit finished (`converged` or `stalled`) at
the target loss with acceptable parameter/rank error (`bench/gate/quality.py:18-36`). The
LM core instead returns `Status::Failure("non-finite Jacobian")` when the Jacobian cannot
be used (`src/solvers/core.rs`, both abort sites in the loop head), even though the driver
still returns the best point found. Three analyses had flagged this path with its incidence
unverified. This census answers, per case: final status; best loss vs target loss;
parameter and rank errors where the gate checks them; whether a non-finite-Jacobian abort
fired and how often; budget left unused at exit; and the key split — aborts after the run
had already reached target and tolerances vs aborts before any progress.

## Instrumentation (no solver change)

`Status`, tolerances, damping and defaults are untouched. The only production change is
measurement on the tracker, following the existing `n_nonfinite` precedent:

- `src/tracker.rs`: `n_jacobian_abort`, plus a snapshot from the last abort
  (`jacobian_abort_best_loss`, `jacobian_abort_steps`), set by
  `Tracker::note_jacobian_abort()`.
- `src/solvers/core.rs`: `note_jacobian_abort()` is called at exactly the two existing
  `"non-finite Jacobian"` returns — `jacobian()` returning `false`, and
  `scale_and_max_cosine` returning `None` — immediately before returning the same
  `Status::Failure` as before.
- `src/driver.rs` / `src/python.rs` / `python/symbfitrs/__init__.py`: the three fields are
  surfaced additively on `FitResult` (`n_jacobian_abort=0`, snapshot loss `inf` when no
  abort fired), so the Python census reads the counter rather than matching message strings.

The note runs only on that terminal abort path: ordinary fits execute no added per-step
work (the tracker fields are zero-initialised with the existing counters), so normal fits
and their timing are unaffected. In the current solver an abort returns immediately, so a
fit counts at most one abort (the separable route retries with full LM only after a
converged/stalled VarPro run, and an abort there is likewise terminal); the counter would
count further aborts if the path ever became non-terminal, and the snapshot is from the
last one.

Positive control: the counter demonstrably fires. Rust unit tests drive both abort sites
with a fake `Lsq` and assert one counted abort with the snapshot; an integration test uses
the real model `a*sqrt(x-b)+c` started at `b = x[0]` (finite residual, infinite `db`
entry) and asserts `failure` / `"non-finite Jacobian"`, `n_jacobian_abort == 1`,
`steps == jacobian_abort_steps == 0`, snapshot loss equal to the returned loss. The census
runner on that case classifies it `abort_before_any_progress`.

## How to run the census

From the repository root:

```sh
# Gate scored population, locally buildable suites only (1,712 cases here):
uv run python -m bench.census --set panel+frontier --available-only --table all \
    --json census.json --csv census.csv

# Every locally buildable workload case (3,655 here):
uv run python -m bench.census --set workload --available-only --table aborts

# Full panel+frontier (2,064) once the external data below has been fetched:
uv run python -m bench.census --set panel+frontier
```

Options: `--set panel|frontier|panel+frontier|stc|workload` (default `panel+frontier`),
`--available-only`, `--deadline-mult` (default `20.0`, the gate quality rule from
`bench/gate/policy.toml` via `DEADLINE_MULT`), `--table all|aborts|none`, `--json PATH`,
`--csv PATH`. Progress goes to stderr; stdout is the per-case table followed by one
`SUMMARY ...` line. Each row carries: `status`, `message`, `loss`/`best_loss`,
`target_loss`, `at_loss_target`, `parameter_error`/`param_tol`/`parameter_ok`,
`rank_error`/`rank_tol` (1e-8, only where `minimum_norm` is set)/`rank_ok`, `finite_params`,
`nfev`, `steps`, `n_nonfinite`, `time_ms`, effective `budget_ms`, `budget_left_ms`
(effective budget minus `time_ms`), `n_jacobian_abort`, `jacobian_abort_best_loss`,
`jacobian_abort_steps`, `gate_solved` (the unmodified `quality.solved` rule) and `bucket`.
Parameter/rank errors are computed exactly as in `bench/gate/worker.py` (including
`equivalent_truth` alternatives).

Buckets (mutually exclusive, in priority order):

- `solved` — the gate rule counts the case solved.
- `abort_at_target` — an abort fired, and at abort time the best point already met the
  target loss and every tolerance the gate checks (parameter tolerance where `truth` is
  known; `RANK_TOL` where `minimum_norm` is known). This is the "would have counted as
  solved had it finished" split.
- `abort_before_any_progress` — an abort fired, not at target, with zero accepted LM steps
  at abort time (`jacobian_abort_steps == 0`; the operational definition of "before any
  progress" used here — tracker steps, not a comparison with the initial loss).
- `abort_after_progress_not_at_target` — an abort fired after ≥1 accepted step, not at
  target.
- `not_solved_no_abort` — everything else, including cases whose fit could not run
  (`status = "error"` rows are kept, not fatal to the census).

## Data needed

Case records (expression, data, start, `target_loss`, `budget_ms`, `truth`/`param_tol`,
`minimum_norm`) come from `bench/gate/workload.py` resolved against
`bench/panel/panel-v1.json`; the census reuses that builder and the gate's solved rule
unchanged. Locally, with nothing fetched, the synthetic families, the rank reproducers,
`mgh` (transcribed in `bench/suites/mgh.py`) and `synthetic_scale` build from code in this
repository. The other three workload suites are third-party data the repository does not
redistribute, and `build_workload()` is all-or-nothing — without them it fails at the first
missing suite (observed: NIST `FileNotFoundError` listing all 27 problems). To census the
full scored population, fetch all three (paths are git-ignored under `data/external/`):

```sh
uv run python -m bench.fetch nist            # 27 StRD .dat files -> data/external/nist
uv run python -m bench.fetch fitbenchmarking # pinned clone -> data/external/fitbenchmarking
uv run python -m bench.fetch stringer2019    # 860 MB figshare file (checksum-pinned)
                                             # -> data/external/stringer2019/gratings.npz
```

`--available-only` deliberately does not partially include fetched suites; fetch all three
for the full run, or none for the local-subset runs reported here.

## Measured results (locally available data)

### Gate scored population, available subset — 1,712 of 2,064 cases

`--set panel+frontier --available-only`, deadline ×20 (500 ms effective per case):

```
SUMMARY cases=1712 solved=1148 jacobian_abort_cases=0 jacobian_aborts_total=0 abort_at_target=0 abort_before_any_progress=0 abort_after_progress_not_at_target=0 statuses=converged=1708,stalled=4
```

- Aborts: **0 cases, 0 total**; the split is `abort_at_target=0`,
  `abort_before_any_progress=0`, `abort_after_progress_not_at_target=0` — empty because no
  abort fired at all, not because cases were classified away.
- Statuses: `converged` 1,708, `stalled` 4, `deadline` 0, `failure` 0, `error` 0.
  Every case finished by convergence/stall in at most 12.3 ms of its 500 ms budget
  (minimum budget left 487.7 ms), so these outcomes are code-determined, not
  wall-clock-determined.
- Gate-solved: 1,148. By population: panel 1,147 of the 1,148 available panel cases
  (the exception, `scale/sin_mixture_p8/18/near`, converged at the loss target but with
  `parameter_error = 2.0 > param_tol` — unrelated to aborts), frontier 1 of 564 available
  frontier cases (`scale/exp_mixture_p8/44/near`).
- Coverage: skipped 352 panel+frontier ids — `nist` 54, `fitbenchmarking` 68,
  `stringer2019` 230. (The `stc` subset, 126 available cases, was also run: all
  `converged` and solved, 0 aborts.)

### Broader local workload — 3,655 cases

`--set workload --available-only` (synthetic 1,536, scale 2,010, mgh 103, reproducers 6;
the external suites contribute nothing locally):

```
SUMMARY cases=3655 solved=2628 jacobian_abort_cases=0 jacobian_aborts_total=0 abort_at_target=0 abort_before_any_progress=0 abort_after_progress_not_at_target=0 statuses=converged=3649,deadline=2,stalled=4
```

Again **0 aborts**. The only non-finished cases are two mgh chebyquad starts
(`mgh/35_chebyquad_n8/10x0`, `.../100x0`) that consumed the full 500 ms (`deadline`);
neither is a Jacobian abort. Solved: 2,628 (synthetic 1,536/1,536, scale 1,000/2,010,
mgh 86/103, reproducers 6/6); the rest are `not_solved_no_abort`.

## Caveats and what remains unverified

- **Unmeasured:** the 352 panel+frontier cases in the unfetched suites, and the external
  suites' non-panel workload cases in full. Incidence there is unverified until the three
  fetches above are done and the full `--set panel+frontier` command is run.
- **Selection conditioning:** panel/frontier membership required finishing within 25% of
  budget in every v0.2.0 evidence run (`bench/gate/panel.py`), so zero aborts in that
  population is partly by construction — it rules out aborts *regressing into* the scored
  set on this build, on these suites. The 3,655-case workload run removes that conditioning
  for the local suites (same zero), but neither run says anything about arbitrary user
  fits outside these suites.
- Single run on one machine; `time_ms`/`budget_left_ms` are machine-dependent (statuses in
  the panel+frontier run are not, finishing ≥40× inside budget; the two workload
  `deadline` rows are wall-clock outcomes).
- The census was not run through `uv run gate` (by instruction; it belongs to a later PR
  step), so these numbers are evidence-tool output, not a gate verdict on any change.
