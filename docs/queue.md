# The benchmark job queue

`python -m bench.jobqueue` is a small local queue for fitter experiments. Subagents (or people)
submit a code tree and a suite; one worker runs jobs **one at a time**, so two ideas never time
each other and the numbers stay comparable.

The queue stores jobs in SQLite and writes each run's artifacts next to the database:

```
$SYMBFITRS_QUEUE_DB   default ~/.cache/symbfitrs-bench/queue.db
<db dir>/results/<id>/
    meta.json       the submitted tree, config and machine at claim time
    summary.json    the suite's machine-readable result
    stdout.log
    stderr.log
```

## Set up once

```bash
# synthetic-only fixture: 9 problems, 18 starts, no downloaded benchmark data
uv run python -m bench.jobqueue fixture --out data/quick.json

# one worker (leave this running in its own terminal)
uv run python -m bench.jobqueue run
```

`run --once` executes a single job and exits; `run --idle-timeout 2` exits after two idle
seconds. A second worker refuses to start while the first holds the lock.

## Run an experiment

From a candidate worktree:

```bash
# the pure-Rust hot path: cargo example, 9 cases, ~2 s for 21 repetitions
uv run python -m bench.jobqueue submit --label idea-core --suite quick-micro --reps 21
uv run python -m bench.jobqueue wait 12

# the public API: fixed problems file, success at 1/5/10/25 ms
uv run python -m bench.jobqueue submit --label idea-core-pkg --suite quick-package \
    --problems data/quick.json --reps 1
```

`submit` prints the job id and the tree hash. `wait <id>` blocks until the job finishes and
prints its summary path; `status` lists recent jobs. Before running a local `cargo test` or
build, `wait-idle` blocks until no timing job is queued or running, so compiler work does not
steal CPU from a measurement.

## Compare & SPRT

```bash
uv run python -m bench.jobqueue compare <baseline-id> <candidate-id> [--sprt]
```

To run alternating `(base, candidate)` pairs automatically with per-case quality checks and Stockfish-inspired sequential speed testing (`bench/sprt.py`):

```bash
uv run python -m bench.jobqueue sprt /path/to/main /path/to/candidate \
    --suite quick-micro --reps 21 --min-speedup 1.05 --strict
```

`sprt` alternates execution order across rounds and discards only the first
round's timing by default; quality outcomes from that warm round still count.
Each fixed case contributes one quality result, and a loss or target miss in
any repetition fails the quality check even if the median repeat looks clean.
Repeated rounds supply paired timing samples for the Student t stopping rule,
with the error budget divided across the planned looks. An explicit speed
minimum applies to the lower decision bound. Strict mode requires a pass by the
round limit. A saved-job comparison supplies one timing pair; it therefore
cannot satisfy a strict statistical speed decision, so use the multi-round
command for that. Paired quick-package runs use the current queue harness, one
fixture and both installed revisions. Comparisons of saved jobs require
per-case data for every repetition and matching ordered budgets and targets;
the paired check validates every repetition before using median fit times.

For `quick-micro` the important number is **total milliseconds** (the sum of per-case medians):
tiny cases have high relative timing noise, while the large cases carry the time. The table
also gives a per-case geomean, per-case speedups and loss/status/`nfev` parity. `--strict` exits
1 on a loss regression, a slowdown above `--max-slowdown`, or a total speedup below
`--min-speedup`.

For `quick-package` it reports the success delta, the total-time ratio (the primary number,
because a single hard start can move the median) and the median-time ratio at each budget; the
acceptance rule is no success drop beyond `--max-success-drop`. Package ratios are
candidate ÷ baseline, so **below 1.0 is faster**. Micro totals are the other way round
(baseline ÷ candidate), so **above 1.0 is faster** there.

## Protocol for A/B runs

1. Submit the baseline and the candidate **alternately**, at least three rounds each.
2. Compare each candidate round with the matching baseline round; require the total speedup to
   be consistent, not just the best round.
3. Check loss and status parity before believing a speedup.
4. Re-run the winner with `--profile release` (or the `quick-package` suite), then on the full
   suite that the change targets — NIST, MGH, FitBenchmarking or the synthetic sweep. Use
   `python -m bench gate run --tier quick` only when `data/gate/quick.json` matches the current
   fixture format; otherwise run the suites directly.

Same-code calibration on this machine gives a total-time ratio of about 0.995–1.001 at 21
repetitions; at 101 repetitions repeated same-code rounds were 0.99–1.04 (median 0.997) for
`quick-micro` and 0.998–1.02 for `quick-package`. The per-case geomean of the same code varies
by roughly ±5% because the two smallest cases run for tens of microseconds. A freshly built
candidate's first round can be 5–15% slower from cold code pages and CPU ramp-up, so discard
round 1 when either tree was just compiled, and judge an effect by the median of at least three
alternating rounds rather than a single pair.

## Suites

- `quick-micro` builds `rust/examples/quickbench` with the `quick` cargo profile and times
  `fit_with` directly. It reports median/min ms, `nfev`, steps, final loss and status per case.
- `quick-package` runs `symbfitrs.Pool(1).fit_many` through `bench.fitter.run.bench_package` on
  a fixed problems JSON and scores it with `bench.scoring.score`. It runs the whole suite once
  untimed first, because a fresh worktree's first run pays for imports, page faults and CPU
  ramp-up; still prefer two or three alternating rounds for package timings.
- `cmd` runs an arbitrary argv in the submitted tree (used by `tests/test_queue.py`). It receives
  `JOB_DIR`, `OUT` and `JOB_ID` in the environment.

The worker applies single-thread BLAS environment variables to every job and records the
machine's load average in `meta.json`.

## Worked example

The normal-equations fast path was developed through this queue (more than 1,000 jobs, one
worker). Two lessons from validating it:

- **Check `nfev` and loss before believing a speedup.** Early totals of 24× on `quick-micro`
  came almost entirely from one case (`sin32`) taking a different trajectory, and from cases
  stopping at a loss of 1e-20 instead of 1e-27. The like-for-like gain at unchanged evaluation
  counts was 2–5× per case. `compare --strict` checks loss with a tolerance relative to the
  loss itself, so near-zero losses pass it even when they lose many digits.
- **Ablate each change.** Disabling one change at a time showed the normal path carries almost
  all of the gain; reusing `Aᵀr` was within noise and was removed.
