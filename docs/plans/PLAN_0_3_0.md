# v0.3.0 Plan: gate v2 and the deferred features

Self-contained handover. The session that wrote this is gone; everything needed to continue
is here, in [`DECISIONS_0_3_0.md`](DECISIONS_0_3_0.md) (what the owner decided), and in the
repository. Read both files fully before acting.

## 1. Goal

Replace the paired-tier gate with a Stockfish-style gate that lets external contributors and
AI agents improve symbfitrs (speed first among measurable goals, accuracy too) and merge almost
automatically. Priorities: **quality first, speed second, code quality third**. Then ship
0.3.0 through it, including multi-start, trace/`max_steps` and Gaussian priors.

## 2. State at handover (2026-12-09)

### Branches and versions

| Ref | State |
|---|---|
| `main` | `977f3b5`, released **v0.2.0** (PyPI and crates.io). |
| `dev` | `ec687b8`, version **0.2.1** in `Cargo.toml`, `CHANGELOG.md` has a `0.2.1 (2026-12-09)` section. Not released and will not be: it ships inside 0.3.0. |
| `dev-3-0` | This branch. Staging for 0.3.0, forked from `dev` at `ec687b8`. CI runs on pushes and PRs into it like `dev` (`ci.yml`, `bench/tiers/ci.py` `INTEGRATION`). |

### Open PRs

| PR | Branch | Head | Notes |
|---|---|---|---|
| #151 | `codex/multi-start` → `dev` | `e2960b2` | Trace, `max_steps`, multi-start (closes #14, #11). Paired Tier 1 failed on the push run (rust_ms pairs 1.013, 0.972, 0.982, **0.849**, 1.050, 1.040, 1.046, 1.002; median 1.007, LCB 0.947); Tier 2 and static pass. The earlier head `1a9c39a` had a real +33 ns/fit cost (a `starts` Vec allocated per fit), fixed in `cb25ae6` (allocation-free single start) and `e2960b2` (`best_of` split). Retarget to `dev-3-0`. |
| #152 | `codex/gaussian-prior` → `codex/multi-start` | `e0980e4` | Gaussian priors (#19), stacked on #151. Needs #151's later commits merged in, then retarget. `python/symbfitrs/__init__.py` budget was set to 310 there. |
| #149 | `codex/benchmark-charts` | | Workflow that rebuilds README charts on a hosted runner (Visibility milestone). Its sweep run 48095079320 succeeded. Not part of 0.3.0's gate work. |

Milestones: `v0.2.1` (#4, now superseded by 0.3.0; rename or close), `v0.2.2` (#6: #151,
#152, #11, #14, #19; move to a `v0.3.0` milestone), `Visibility` (#5).

### The failing evidence that started this

Tier 3 report run [48352740922] on 0.2.1 `ec687b8` vs v0.2.0 `977f3b5`, 12 paired rounds,
7,162 cases:

| Metric | Median | 95% lower bound | Per-round ratios |
|---|---|---|---|
| wall_ms | 1.0017 | 0.9997 | 1.003 1.000 1.002 1.016 1.002 1.001 1.002 1.002 1.001 1.002 0.999 0.997 |
| rust_ms | 1.0009 | 0.9996 | 1.003 1.000 1.001 1.017 1.002 1.000 1.001 1.002 1.001 1.001 0.999 0.999 |
| batch_ms | 1.0107 | 0.9745 | 0.97 0.997 1.216 0.93 0.843 0.981 1.115 1.003 1.135 1.392 1.023 1.018 |

Case regressions: `stringer2019/idea_35/cell9504` and `stringer2019/paper/cell11303` solved →
unsolved; `stringer2019/idea_37/cell11441` unsolved → solved. All three end `deadline` in both
builds with equal or lower loss.

Pass probability of §13's rule (lower bound ≥ 1.00), using that run's per-round SD of
log-ratios (wall 0.0046, rust 0.0049, batch 0.1317), 12 rounds:

| True speed-up | 0% | 0.2% | 0.5% | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|---|---|
| wall_ms | 0.05 | 0.40 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |
| rust_ms | 0.05 | 0.38 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 |
| batch_ms | 0.05 | 0.06 | 0.06 | 0.08 | 0.12 | 0.33 | 0.76 |

## 3. Rules for whoever implements this

- **Owner decisions only.** The design choices are made (`DECISIONS_0_3_0.md`). Anything in §9
  below, or any new threshold value, is the owner's call: ask, with a recommendation.
- **Report failures, don't rerun.** When a gate or release run fails, report and stop; no
  reruns without the owner. Explain failures by deterministic causes, never "luck" or "noise"
  without evidence (e.g. a profile, an A/A comparison).
- **Git.** Never force-push (blocked). Never use bare `git stash`. Merge, don't rebase,
  published branches. `install.sh` in the main checkout belongs to another project: leave it
  untracked. Don't commit secrets. End commit messages with the attribution line the
  environment specifies.
- **Merging.** PRs into `dev-3-0` that build the gate change the gate itself, so the owner
  merges them (or explicitly authorises merging). Do not merge into `dev` or `main`, and do not
  dispatch `release.yml` promote/publish, without the owner.
- **Line budgets.** `tests/unit/test_architecture.py` holds per-file budgets for production
  code. A change raises its own file's budget in the same PR with a comment (DECISIONS_0_2_0
  §14). Gate code under `bench/` is not production code.
- **Local checks.** `uv run gate` and `uv run check`. On macOS, `test_rust_checks[args3]` fails
  linking libpython; it is pre-existing and unrelated. Clippy runs with `-D too_many_lines`
  (60) and `-D too_many_arguments` (5).
- **PR descriptions** carry a `Gate: speed|accuracy|simplify|feature` line (old gate) until
  step 6 replaces it.

## 4. The machinery being replaced

| Piece | Where | What it does now |
|---|---|---|
| Policy | `bench/tiers/policy.toml`, loaded by `bench/tiers/policy.py` | Rounds (4/8/12), repeats, noise floors (Tier 1 0.015, Tier 2 0.021, batch 0.95), speed rule (median > 1.01, LCB ≥ 1), release rule (LCB ≥ 1.00), drift tolerances. |
| Cases | `bench/tiers/cases.py` | Tier 1 synthetic panel (512 core + 48 per added family), Tier 3 = 1,536 synthetic + datasets (NIST, MGH, FitBenchmarking, Stringer 2019, scale, reproducers), 7,162 cases, pinned by `TIER3_SHA256`; Tier 2 a pinned stratified subset (`TIER2_SHA256`). |
| Runner | `bench/tiers/__main__.py` | `measure()` starts one warm worker process per build (`worker(python, casefile)`), then alternates whole-suite blocks per round (`block(a, cmd)`, `block(b, cmd)`, order flipped on odd rounds). `retry_timing` adds rounds on a borderline Tier 1 miss. |
| Worker | `bench/tiers/worker.py` | Runs inside each build's venv; commands `warm`, `single N`, `batch N`, `history`; returns per-case records (loss, params error, status, nfev, steps, timings, target reach) and a `runtime_sha256` of the installed package. |
| Scoring | `bench/tiers/report.py` | `paired_ratio()` (log-ratio t-bound), per-case regression rules, drift reports, release scores, summary md/json. |
| Builds | `.github/paired-builds.sh base cand root` | Worktrees + venvs with identical numpy/tqdm; release-mode wheels. |
| CI | `.github/workflows/ci.yml` | `static` job; `paired` matrix: Tier 1 on every push, Tier 1+2 on `dev`/`dev-3-0` pushes; Tier 2 on PRs. Calibration via `workflow_dispatch` (A/A when `comparison_base` empty). |
| Anchor | `.github/workflows/anchor.yml` | Daily (cron `17 5 * * *`) report-only Tier 2 of `dev` vs latest release tag. |
| Release | `.github/workflows/release.yml` + `release-gate.yml` | `operation=report` runs Tier 3 vs the previous release's PyPI wheel (`.github/version.py --previous`, `.github/release-wheels.py`); `promote` re-runs it, checks the `dev` push evidence (`.github/release-evidence.sh`: static + Paired tier2 on the exact SHA), advances `main` and tags; the tag publishes PyPI and crates.io (trusted publishing, environment `crates-io`, workflow `release.yml`; `operation=crates-auth` checks it), then the GitHub release, then fast-forwards `dev`. |
| Local queue | `bench/jobqueue.py`, `bench/queue_quick.py`, `bench/native/examples/quickbench.rs` | Profiling tool: `quick-micro` (solver core via the native example) and `quick-package` (public API on a fixture), paired by `python -m bench.jobqueue compare`. |
| Docs | `docs/how-to/how-to-setup-a-pr.md`, `docs/how-to/how-to-do-a-release.md`, `docs/releasing.md` (stale: describes a retired flow) | No root `CONTRIBUTING.md`. |

Python API facts that matter: `symbfitrs.compile(expr)` → `Model`; `Model.fit(x, y, p0=None,
budget_ms=..., bounds=...)`; `Pool(threads).fit_many(jobs, ...)`; results have `loss`,
`params`, `status` (`converged`, `stalled`, `deadline`, `failure`), `nfev`, `steps`,
`n_nonfinite`, `time_ms`. There is **no evaluation or step cap in released versions**;
`max_steps` arrives with #151.

## 5. Stockfish reference

Verified from Stockfish's `CONTRIBUTING.md`, the Fishtest wiki ("Creating my first test",
"Fishtest mathematics"), Fishtest's `server/fishtest/stats/sprt.py`, and the Regression Tests
page:

- Functional changes must be tested on Fishtest; the PR links the results and the new bench.
  Non-functional changes (refactor, style, docs) need no test unless they may affect speed.
- Every commit carries `Bench: <nodes>`: node count from searching fixed positions.
  Deterministic, so an unchanged bench proves a change non-functional.
- Rules: keep changes small; one test per idea; passing tests ≠ automatic merge; complex
  patches need significant benefits; simplifications (even one-liners) use non-regression
  bounds.
- Chain: STC (10+0.1) first; if it passes, LTC (60+0.6). SMP tests use 8 threads.
- Statistics: GSPRT on game pairs (same opening, colours reversed) with a pentanomial model;
  bounds in normalised Elo, so test length depends only on the bounds. `sprt.py` defaults
  α = β = 0.05; LLR bounds log(β/(1−α)) and log((1−β)/α) (≈ ±2.94).
- "Never stop a standard test": it runs to a decision.
- Speed-ups: ~0.25% passes STC half the time, 1% passes with 85%; must be confirmed on
  different machines.
- Regression tests: master vs the last release, 60,000 games (1 and 8 threads, 60+0.6),
  published as a table (Elo, nElo, pentanomial, PairsRatio); informational, not gating.

Not verified (wiki shows them as images; the template that defines them 404s): the preset
bounds commonly cited as STC [0, 2], LTC [0.5, 2.5], non-regression [−1.75, 0.25] nElo.

What made Stockfish succeed, and what we take: one outcome metric everyone optimises; paired
measurement that cancels machine noise; sequential tests with designed error rates whose
results are final; a deterministic fingerprint that makes non-functional changes free; a
cheap filter before an expensive confirmation; releases backed by regression evidence rather
than a test gate. What we change for agents: auto-merge instead of maintainer review, and
determinism wherever possible so no human needs to judge noise.

## 6. Target design

### 6.1 Panel

- A versioned file, `bench/panel/panel-v1.json` (cases in the existing case schema), pinned by
  SHA-256 in code, changed only by a new version with the owner's approval.
- Membership (decided: `DECISIONS_0_3_0.md` §5.1): cases from the Tier 3 workload that
  v0.2.0 solves comfortably, finishing (`converged` or `stalled` at target) using at most 25%
  of the case's time budget in every one of several runs, stratified so every family is
  represented, sized so one full ABBA pass takes ~1–2 minutes on a hosted runner.
- STC subset: a fixed stratified ~10% of the panel, pinned alongside (`panel-v1-stc.json`).
- Frontier set: pinned cases the last release does not solve, used for accuracy credit (S).

### 6.2 Deterministic quality

Every panel case must solve. To make "solved" independent of runner speed:

- **Recommended:** run quality with a deadline far above what the case needs (e.g. 20× the
  case budget). Panel cases finish by convergence or stall long before it, so the outcome
  depends only on the code. Works for baselines like v0.2.0 that have no step cap.
- **Later:** once `max_steps` (#151) is released, also cap steps so the quality run is a pure
  function of code and data.
- Solved = the existing per-case target rule (loss target, minimum-norm reference). The
  quality report lists every lost/gained case. Any lost panel case blocks.
- S = solved count on panel + frontier. Computed on the same deterministic run.

### 6.3 Bench signature

- `uv run python -m bench.signature` (new): fits the STC panel deterministically and prints a
  hash over each case's `status`, `nfev`, `steps` and loss rounded to 10 significant digits
  (rounding keeps the hash stable across CPUs; verify on macOS arm64 and Linux x86-64).
- Commit messages carry `Bench: <hash>` (first 12 hex). CI recomputes it and fails if the
  message disagrees.
- Same hash as base ⇒ non-functional: skip quality; skip timing unless the PR says
  `Perf: yes`.
- Ledger: every gate decision (PR, head SHA, bench hash, mode, LLR, passes, result) is appended
  to `ledger.jsonl` on an orphan branch `gate-ledger` by CI (contents: write). A hash that
  already failed in the same mode is rejected without running.

### 6.4 Timing: per-case ABBA

- Reuse the two warm workers in `bench/tiers/__main__.py:measure`. Add a worker command that
  fits one case N times and returns the median wall time of a single fit (`perf_counter`
  around `Model.fit`, the cost users see).
- Start with a global warm-up: every case fitted once on both workers, untimed.
- One **pass** = for each case in a shuffled order (seeded by the pass index): A, B, B, A
  (alternate to B, A, A, B on odd cases). Per case, ratio r = (tA1 + tA2) / (tB1 + tB2).
- Pass score: log M_pass = mean over cases of log r. M = exp(mean of log M_pass).
- Batch throughput (`fit_many`) is **not** in M (decided: `DECISIONS_0_3_0.md` §5.2); the
  pre-release run reports it.

### 6.5 Sequential test

Gaussian GSPRT on the per-pass log M values x₁, x₂, …:

- Hypotheses on μ = E[x]: non-regression H0 μ = log(1−δ) vs H1 μ = 0; gainer H0 μ = 0 vs
  H1 μ = log(1+g).
- LLR after n passes: (μ₁ − μ₀)/σ̂² · Σ (xᵢ − (μ₀ + μ₁)/2), with σ̂² the sample variance
  (floor it at a calibrated minimum; start testing after 4 passes).
- Stop: LLR ≥ log((1−β)/α) → accept H1 (pass); LLR ≤ log(β/(1−α)) → accept H0 (fail);
  α = β = 0.05 (bounds ±2.944). Cap at N_max passes: if undecided, fail for gainer, and for
  non-regression report "inconclusive" to the owner (§9 Q3).
- δ, g, the σ floor and N_max come from calibration (step 5), recorded in
  `bench/gate/policy.toml` with their evidence. Initial guesses to test, not to ship:
  δ = 1%, g = 1% (matches the old `speed` median 1.01).
- Validate the whole procedure by simulation (`tests/unit/test_sprt.py`): with simulated
  passes at μ = μ₀ and μ = μ₁, observed error rates are ≤ α, β (within Monte Carlo error),
  and report expected passes to decision.

### 6.6 Modes and acceptance

The PR description declares `Gate: speed | accuracy | simplify | feature` (default feature).

| Mode | Quality | Timing test | Extra |
|---|---|---|---|
| speed | no panel case lost; S unchanged or higher | gainer (H1 = +g) | bench hash must change |
| feature | no panel case lost | non-regression (δ) | |
| simplify | no panel case lost | non-regression (δ) | production lines must fall |
| accuracy | no panel case lost; **S must rise** | non-regression (δ_acc, §9 Q2) | |
| any, unchanged bench hash | skipped | skipped unless `Perf: yes` | |

### 6.7 Stages

- **STC** on every push to a PR branch: STC panel, quality + sequential timing, small N_max.
- **LTC** on the PR (required to merge): full panel, quality + sequential timing, larger N_max.
- Both test the same hypotheses; LTC confirms what STC filtered.

### 6.8 Auto-merge

A workflow, triggered when LTC succeeds on a PR into `dev` (or `dev-3-0` during validation):

- Merge automatically (merge commit) if: all required checks pass; changed paths are only
  `src/**`, `python/symbfitrs/**`, `tests/**` (additions and edits that don't delete or weaken
  existing tests: §9 Q5), `CHANGELOG.md`, `.github/changes/**`; per-file line budgets hold;
  the bench hash is recorded in the ledger.
- Anything touching `.github/**`, `bench/**`, `data/**`, `pyproject.toml`, `Cargo.toml`,
  `Cargo.lock`, policy files, or exceeding a line budget: label `needs-owner` and stop.
- Needs a token allowed to merge (GITHUB_TOKEN with `contents: write` and
  `pull-requests: write`, or an app token if branch protection requires it).

### 6.9 Pre-release evidence (dev → main)

Replaces Tier 3 in `release-gate.yml` (keep the version, tag, PyPI-wheel and publish
verification machinery; it already uses `.github/version.py --previous`):

- Full panel quality (blocking: any lost panel case fails).
- Fixed-size ABBA timing vs the last release's PyPI wheel, large enough for a ±0.25% interval
  (size from calibration). Reports M with its 95% interval, batch throughput, and the full
  7,162-case workload's solved/gained/lost counts with a one-sided sign test on gained versus
  lost cases. A raw net loss does not block; a failing sign test blocks unless the owner
  records an exception (decided: `DECISIONS_0_3_0.md` §5.3; its level is still the owner's).
- Fails automatically when M's upper bound is below 1 − δ (clearly slower). Otherwise it is
  evidence: the owner reads it and dispatches promote. A measured slowdown is treated as a
  blocker unless the owner records an exception in `DECISIONS_0_3_0.md`.
- The publish job's check (`publish-evidence` in `release.yml`) must verify the new summary
  instead of `tier3-summary`.

## 7. Build order

Each step is a PR into `dev-3-0`, owner-merged. Keep the old gate running until step 7.

1. **Docs.** Root `CONTRIBUTING.md` (one page: one idea per PR; pick a gate mode; `Bench:`
   line; passing ≠ merge; a failed test means a new idea, not a rerun; simplifications use
   non-regression; how auto-merge decides). Delete `docs/releasing.md`. Move the calibration
   history out of `docs/how-to/how-to-setup-a-pr.md` into a short calibration note, leaving
   the how-to as steps.
2. **Panel.** Build `panel-v1`, its STC subset and the frontier set from v0.2.0 runs; pin
   hashes; owner approves the list (§9 Q1). New package `bench/gate/` (keep `bench/tiers/`
   until step 7).
3. **Quality run and S.** Deterministic quality on the panel (§6.2), per-case report, S.
4. **Bench signature and ledger** (§6.3), including the cross-platform stability check.
5. **Timing engine and SPRT** (§6.4, §6.5) with simulation tests; then hosted A/A calibration
   via `workflow_dispatch` (at least 10 A/A runs of STC and LTC on identical builds, plus a
   deliberately slowed control at 1%, 2% and 5%); owner sets δ, g, σ floor, N_max from the
   published pass-probability table.
6. **Wiring.** STC on push, LTC on PRs, mode parsing, acceptance (§6.6), auto-merge (§6.8),
   pre-release evidence (§6.9) in the release workflows, `Bench:` check in `static`.
7. **Cutover.** Remove Tier 1/2/3 jobs, `anchor.yml` (or rebuild it on the panel: §9 Q7),
   `bench/tiers/`, Tier policy. Update both how-tos.
8. **Cold re-run (validation).** §8.
9. **Features through the new gate.** Retarget #151 to `dev-3-0` (merge `dev-3-0` into it),
   let the new gate decide; then #152 (merge #151's final state in, budget for
   `__init__.py`). Record each decision and whether it matches expectations.
10. **Release 0.3.0.** Bump to 0.3.0 (`Cargo.toml`, `cargo update --workspace`), fold the
    `0.2.1` changelog section into `0.3.0 (date)`, merge `dev-3-0` into `dev`, remove
    `dev-3-0` from `ci.yml` and `bench/tiers/ci.py`'s replacement, run pre-release evidence,
    owner dispatches promote.

## 8. Cold re-run: does the new gate give the known answers?

Run the finished gate (steps 2–6) on historical pairs before trusting it with new work. Record
results in `docs/plans/GATE_V2_VALIDATION.md`.

| # | Base → candidate | Expected |
|---|---|---|
| 1 | `ec687b8` → `ec687b8` (A/A) | Same bench hash → skipped; forced timing passes non-regression. |
| 2 | `52b989f^1` → `52b989f` (#154, LM gradient reuse) | Functional; quality holds; measurable speed-up (should pass speed mode if ≥ g). |
| 3 | `0dca999^1` → `0dca999` (#143, Tracker slimming) | Quality holds; non-regression passes. |
| 4 | `977f3b5` (v0.2.0) → `ec687b8` (0.2.1) | The run that failed §13: should pass feature/non-regression. |
| 5 | `ec687b8` → `ec687b8` + 2% busy-wait per fit (throwaway commit) | Must fail non-regression. Repeat at 1% and 5% for the power curve. |
| 6 | `c9842f6` → `1a9c39a` (#151 before the allocation fix) | The +33 ns/fit cost; record whether δ catches it. |
| 7 | `c9842f6` → `e2960b2` (#151 after the fix) | Non-regression passes. |
| 8 | A pure-rename/refactor throwaway commit | Same bench hash → skipped. |
| 9 | `v0.1.3` → `977f3b5` (v0.2.0) | Large batch gain, some quality changes: report what the gate says. |

If any expectation fails, stop and report to the owner with the evidence; do not tune
thresholds to make a row pass.

## 9. Open questions (ask the owner; recommendations given)

1. **Panel membership.** *Decided: the recommendation (`DECISIONS_0_3_0.md` §5.1).* Recommended: comfortable v0.2.0 solves (≤ 25% of budget in every
   run), stratified, ~1–2 min per pass. Alternatives: hand-picked; everything 0.2.0 solves.
2. **δ_acc for accuracy PRs.** Recommended: 2δ.
3. **Undecided non-regression at N_max.** Recommended: report "inconclusive" and route to the
   owner rather than fail.
4. **batch_ms.** *Decided: report-only (`DECISIONS_0_3_0.md` §5.2).* Recommended: report-only in pre-release evidence, not in M. (Never answered
   in the review: the question was reframed.)
5. **Tests in auto-merge.** Recommended: agents may add tests and edit them, but deleting or
   loosening an existing assertion routes to the owner.
6. **Role of the full 7,162-case workload.** *Decided: pre-release report; a failing
   one-sided sign test on gained vs lost blocks unless excepted (`DECISIONS_0_3_0.md` §5.3).*
   Recommended: pre-release report only (solved,
   gained, lost, sign test on deadline-bound cases), never auto-blocking. (Also reframed in the
   review, so confirm.)
7. **Anchor workflow.** Recommended: rebuild as a weekly panel run of `dev` vs the last
   release, appending to a tracked history table (Stockfish's Regression Tests page).
8. **Bench hash rounding.** Recommended: 10 significant digits; confirm it is stable across
   hosted Linux and local macOS before relying on it.

[48352740922]: https://github.com/wd7512/symbfitrs/actions/runs/48352740922
