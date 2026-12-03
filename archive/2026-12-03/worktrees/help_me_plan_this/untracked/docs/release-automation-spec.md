# Release Automation Specification

**Status:** normative specification for the release-automation slice of PR #45.  
**Applies to:** `.github/workflows/release.yml`, `.github/workflows/benchmark-sweep.yml`,
`bench/release_gate.py`, `bench/configs/release.toml`, `docs/releasing.md`.  
**Audience:** release-gate implementers, red team, reviewers, and the person dispatching a
release.

The release automation turns the paired quality/speed gate into a promotion decision:
a candidate commit on `dev` may be promoted to `main`, tagged, and published only after the
pinned base and candidate have been benchmarked on identical paired cases and every required
check has passed.

---

## 1. Scope contract

### This PR must

- Add a release gate that runs from `workflow_dispatch` on `dev` and blocks promotion to
  `main` (and PyPI publication) when the paired quality or speed checks fail.
- Compare a **pinned base SHA** (`origin/main`) with a **pinned candidate SHA**
  (`origin/dev`) on identical `(suite, problem, start/seed)` pairs.
- Require Python and Rust CI to pass on the **same candidate SHA** before promotion.
- Run every benchmark entry declared by the release manifest and every declared shard; a
  release passes only when all entries and all shards pass.
- Enforce both gates:
  - **quality non-regression**: no settled-loss regression, no deadline regression at the
    same wall-clock budget, no target-reach regression, no ranking regression, and no new
    numerical/status failure;
  - **speed**: the paired timing result must clear the configured floor with a valid
    statistical lower bound, not a point estimate.
- Warm up both sides and balance execution order so a cold first run cannot create a false
  pass or a false failure.
- Treat a regression observed in **any measured round** as a release failure. A per-case
  majority must not be able to cancel rotating regressions.
- Validate the release manifest and its thresholds against hard policy bounds. A candidate
  must not be able to weaken the gate past those bounds or remove a required benchmark.
- Fail closed on missing, duplicate, truncated, or incompatible benchmark data. Never
  certify a partial sweep.
- Produce a human-readable summary and a machine-readable result for every benchmark shard,
  upload them as artifacts, and publish the combined result to the GitHub job summary.
- Promote atomically only after all prerequisites pass: verify the candidate is still
  `origin/dev`, the base is still `origin/main`, and the tag does not already exist; then
  update `main` and create the tag in one atomic push.
- Publish the already-built wheels and sdist only after a successful promotion, using
  PyPI trusted publishing (OIDC), then create the GitHub release.
- Be idempotent and safe to rerun: an already-promoted candidate/tag must succeed without
  duplicating the release; a moved branch or conflicting tag must fail rather than force.
- Include regression tests for every release-gate failure mode fixed in this PR, including
  the red-team findings listed in `docs/releasing.md` / this spec.

### This PR should

- Provide a **report-only** mode for the first calibration releases, where the benchmark
  decision is reported but does not block promotion. The default may become blocking once
  the gate has a clean track record.
- Keep the release policy (thresholds and required benchmark names) independent of
  candidate-authored values wherever practical. Hard bounds and required-name validation
  are the minimum; a pinned policy from `main` is preferred.
- Cache external datasets by content hash, and shard the expensive suites so each matrix job
  stays within the runner time limit.
- Emit a JSON summary containing the decision, reason, per-entry results, per-case
  win/draw/loss, speed confidence bounds, regressions, and input hashes.
- Retry only transient dataset/download failures. Do not retry benchmark runs until a
  favourable result appears.
- Keep the runtime overhead of warmup and order balancing visible in the summary and docs.
- Fail with an actionable message naming the missing shard, case, artifact, or prerequisite.

### This PR does not

- Replace human code review, branch protection, or the maintainer's release decision.
- Auto-merge feature PRs or promote a PR branch directly. It promotes a reviewed `dev`
  commit through a manually dispatched release workflow.
- Run the full external-data release sweep on every pull request. PR validation remains the
  fast CI/paired-smoke path.
- Accept a partial, truncated, empty, or overlapping set of shards as a completed sweep.
- Compare different case sets, budgets, targets, seeds, or repetition counts as if they were
  paired.
- Trust candidate-supplied thresholds outside the hard bounds, or allow a candidate to
  remove a required benchmark from the manifest.
- Hide a loss or target regression behind a median, a majority vote, or a point speed
  estimate.
- Measure a converged baseline before its final loss, or compare a deadline candidate
  against a baseline at a different wall-clock budget.
- Publish to PyPI or create a tag when any required benchmark, CI job, artifact, or
  promotion prerequisite fails.
- Change the numerical fitter or the core benchmark suites. It changes the release process
  around them.

### The final deliverable is

A release workflow that a maintainer can dispatch from `dev` and trust to:

1. pin and verify the base and candidate SHAs;
2. build wheels and sdist;
3. run the reusable Python/Rust CI on the candidate SHA;
4. run the full paired release benchmark matrix with warmup, order balancing, strict
   deadline handling, shard validation, and hard policy bounds;
5. block promotion on any failure and report exactly which case/metric failed;
6. atomically promote `dev` to `main` and create the version tag only on a pass;
7. publish the built artifacts to PyPI and create the GitHub release only after promotion;
8. leave an auditable summary/artifact trail, including a report-only calibration path.

---

## 2. Definitions

- **Base:** the commit currently on `origin/main`, pinned before the run.
- **Candidate:** the commit on `origin/dev` that is being released, pinned before the run.
- **Measured round:** one complete base/candidate benchmark execution that is included in
  the decision. The warmup round is not measured.
- **Paired case:** the same `(solver, suite, problem, start/seed)` on both sides. For EB,
  the key is `(suite, setting, n, seed, method)`.
- **Settled fit:** `status` is `converged`, `stalled`, or `max_steps`; the fit finished on
  its own terms rather than at the wall-clock boundary.
- **Deadline fit:** `status` is `deadline`; the fit stopped because its budget expired.
- **Hard failure:** a status regression, new non-finite trial, missing case, unreadable
  record, or other condition that must fail immediately.
- **Timing sample:** one paired `ln(t_base / t_candidate)` observation from a measured
  round and timing group.

---

## Gate tiers (normative)

Three tiers share one decision engine and one paired-case identity. Only the problem set,
repetition count, and measurement budget change. Setup, checkout, build, and dataset fetch
are outside the stated measurement budgets.

| Tier | Runs on | Measurement budget | Problem set | Blocking? |
|---|---|---|---|---|
| **G0 — branch smoke** | every branch push / PR update | **≤ 10 s after setup** | a varied fixed set of equation/dataset pairs: quick synthetic, MGH, a small NIST slice, a small EB slice | TBD: blocking or advisory |
| **G1 — dev gate** | PRs into `dev`, plus `dev` after merge | **< 5 min after setup** | broad quick-package plus selected gate/rank cases | must block merge into `dev` |
| **G2 — release gate** | `dev` → `main` release dispatch | full suite within the runner limit | every required release entry and shard | must block promotion to `main` |

**Baseline rule.** G0 and G1 compare against the **merge-base with the target branch**
(normally `origin/dev` for a feature PR), not the current `dev` tip. If the branch is
rebased or has `dev` merged in, the merge-base moves forward automatically. G2 compares
against the **current `origin/main` tip**, because that is the release target being
replaced.

G0 exists to catch gross breakage cheaply: crashes, non-finite output, obvious quality
regressions, and large slowdowns. It is not evidence for a 1–5% speed claim.

G1 is the merge decision for `dev`. It needs enough paired rounds to detect the agreed
minimum effect with the agreed false-positive/false-negative budget.

G2 is the release decision. It is the full external-data, warmup, order-balanced,
shard-complete gate described in the rest of this document.

### G0 — branch smoke

**G0 must**
- run base and candidate on the same varied fixed set of equation/dataset pairs;
- interleave the two sides and discard warmup samples;
- use block timing rather than individual sub-millisecond calls;
- report per-pair results and one aggregate decision;
- fail on crashes, non-finite output, and clear quality regressions.

**G0 should**
- be advisory first, or blocking only for hard failures and gross regressions;
- compare against the branch's merge-base / PR base, not a moving `main` tip;
- use fixed seeds and a cached, data-free fixture.

**G0 does not**
- prove a 1–5% speed change;
- use external datasets;
- replace G1 or G2.

### G1 — dev gate

**G1 must**
- block merges into `dev`;
- run enough paired rounds to detect the agreed minimum effect;
- check quality, deadline loss, target reach, per-repetition failures, and the speed lower
  bound;
- finish within 5 minutes after setup;
- fail closed on missing or mismatched cases.

**G1 should**
- run on the merge queue and again on `dev` after merge;
- reuse the G0 fixture subset and add broader suites;
- report the same schema and decision engine as G2.

**G1 does not**
- promote anything to `main`;
- run the full external-data sweep;
- replace the release gate.

### G2 — release gate

**G2 must**
- block `dev` → `main` promotion and publication;
- run every required release entry and shard with warmup and order-balanced rounds;
- enforce strict settled-loss, deadline, target, rank, status, and non-finite rules;
- use a valid lower confidence bound for speed;
- validate the manifest and fail closed on partial results.

**G2 should**
- run report-only for calibration before becoming blocking;
- pin policy and fixtures as independently as practical;
- emit both `summary.md` and `summary.json`.

**G2 does not**
- run on every branch or every PR;
- accept a partial or weakened sweep;
- publish without a successful promotion.

---

## 3. Release pipeline

### 3.1 Trigger and plan

The release workflow is triggered by `workflow_dispatch` on `dev`. It must run no
promotion on pull requests; pull requests may still build wheels/sdist for validation.

The `plan` job must:

- require `GITHUB_REF == refs/heads/dev`;
- require `GITHUB_SHA == origin/dev`;
- set `base = origin/main` and require `base != candidate`;
- require `base` to be an ancestor of `candidate`;
- compute the version tag (`v<version>`) and require it not to exist;
- write release notes;
- expose `base`, `candidate`, and `tag` as job outputs.

### 3.2 Build and CI prerequisites

- Build wheels for every supported platform and an sdist from the candidate SHA.
- Run the reusable CI workflow against the candidate SHA, including the Python suite and
  the Rust release tests. The `promote` job must depend on those checks.
- The promotion decision must bind to the candidate SHA, not to a moving branch name.

### 3.3 Benchmark matrix

The benchmark workflow must:

- obtain its matrix from `bench.release_gate matrix`, which validates the manifest first;
- fetch external datasets once in `prepare`, with hashes/caching;
- run base and candidate with the **candidate harness** and two installed packages
  (base from source, candidate from its wheel), so the same fixtures and reporting code are
  used for both sides;
- run every declared shard, entry, and timing group;
- upload each shard's summary as an artifact even when it fails;
- expose a non-zero exit status on any failed entry/shard;
- publish the combined summaries to the GitHub job summary.

### 3.4 Promotion

`promote` must depend on `plan`, `benchmarks`, and the candidate CI job, and must:

- re-read `origin/dev`, `origin/main`, and the tag atomically enough to reject races;
- fail if `main` no longer equals the planned base;
- fail if the tag already exists for a different commit;
- succeed without changes if the candidate is already `main` and tagged with the expected
  version;
- otherwise update `main` and create the tag in one atomic push with lease protection.

### 3.5 Publication

`publish` must depend on `promote` and use PyPI trusted publishing. `github-release` must
depend on `publish` and attach the built artifacts and release notes. No publication step
may run when promotion was skipped or failed.

### 3.6 Idempotency and recovery

- A rerun of the same candidate/tag must be a no-op success.
- A rerun after a partial failure must not publish twice or create a second tag.
- A moved base/candidate or conflicting tag must fail closed with a clear message.
- Benchmark artifacts must be retained long enough to audit a failed release.

---

## 4. Benchmark contract

### 4.1 Manifest

`bench/configs/release.toml` is the release policy and matrix. It must declare:

- global settings: `repeats`, `loss_rtol`, `loss_atol`, `deadline_loss_rtol`,
  `deadline_clock_rtol`, `max_tau_drop`, `slowdown_floor`, `datasets`;
- one entry per required benchmark, with `name`, `kind`, `budgets`, `shards`, and either
  `threads` (throughput), `suites` (EB), or gate options.

The manifest validator must enforce at least:

| Setting | Required bound |
|---|---|
| `repeats` | integer, 3–21 |
| `slowdown_floor` | `0.90 <= value < 1.0` |
| `loss_rtol` | `0 <= value <= 0.01` |
| `loss_atol` | `0 <= value <= 1e-6` |
| `deadline_loss_rtol` | `0 <= value <= 0.10` |
| `deadline_clock_rtol` | `0 <= value <= 0.10` |
| `max_tau_drop` | `0 <= value <= 0.05` |
| required benchmark names | all present; none removed |
| shards | positive integer |

A candidate may tighten these values but must not weaken them. Removing a required
benchmark is a manifest error, not a reduced sweep.

### 4.2 Fixtures and shards

- Fixtures are generated once from the candidate harness and reused by both sides.
- A shard must contain the declared `shard` coordinate, a complete `meta` record, every
  expected fit, and a terminal `end` record whose `completed` count matches the fit count.
- Shard metadata must agree on experiment, config, package, threads, deadline, and fixture
  hash. Duplicate/overlapping shard coordinates, duplicate fit keys, missing shards,
  truncated records, and non-empty `skipped` sets are hard errors.
- An empty shard set or an empty merge is not a valid completed sweep.

### 4.3 Paired execution

- Both sides run on the same fixture and the same shard.
- The warmup round is discarded for timing and quality.
- Every measured round runs both execution orders so the first-position cold effect is
  balanced.
- Timing groups are paired: throughput thread counts, EB settings, gate shards.
- A missing, duplicate, or extra paired case fails the release.

### 4.4 Status and numerical rules

For each paired case:

1. If the candidate status is `failure`/`error` and the base is not, fail.
2. If the candidate introduces more non-finite trials than the base, fail.
3. If both sides are settled, compare final best loss with
   `atol + rtol * max(|base|, |candidate|)`. A candidate worse than that fails.
4. If either side is at its deadline, compare the best achieved loss at the **same
   wall-clock budget** for both sides. Never measure a converged baseline before its final
   loss. A candidate worse by more than `deadline_loss_rtol` fails. The clock tolerance may
   only allow an endpoint just past the budget; it must not move the baseline earlier.
5. If a base checkpoint hit its target and the candidate missed it, fail.
6. For ranking suites, a Kendall-tau drop greater than `max_tau_drop` fails.
7. Any regression seen in any measured round fails. Do not use per-case majority voting to
   cancel rotating regressions.

### 4.5 Speed rule

For each timing group, form paired log-speedups `ln(t_base / t_candidate)` from measured
rounds:

- Use a one-sided Student-t lower bound with `n - 1` degrees of freedom.
- Spend `alpha`/`beta` across the allowed looks; release currently makes one decision after
  all measured rounds.
- Require at least the configured minimum number of samples.
- If an explicit improvement target `S > 1` is supplied, require the lower bound to exceed
  `ln(S)`. A point estimate above `S` is not enough.
- If no explicit target is supplied, use `slowdown_floor` as the no-slowdown floor and fail
  when the bound shows a slowdown beyond it.
- `--min-speedup 1.0` means “no slowdown” and is normalized to the floor; it must not be an
  impossible strict target.
- An inconclusive test at the end of a release run is a release failure, not a pass.

### 4.6 Decision

A release passes only when:

- every required benchmark entry and shard produced a complete, compatible result;
- every timing group passed its speed rule;
- every paired case passed quality;
- no hard failure was recorded;
- every prerequisite CI job passed on the candidate SHA.

Otherwise the release fails closed. There is no “best effort” or partial promotion.

### 4.7 Reporting

Each shard must write:

- `summary.md`: human-readable decision, per-entry/per-timing-group result, W/D/L, speed
  point estimate and confidence bounds, reasons, and hard failures;
- `summary.json` (required by this spec): machine-readable decision, reason, base/candidate
  SHAs, manifest hash/fixture hash, per-case results, regressions, and sample counts.

The workflow must upload both, print the Markdown to the job summary, and retain artifacts
for audit. A failed run must still upload its partial summary and logs.

---

## 5. Policy, trust, and security

- The release workflow runs only from `dev` under `workflow_dispatch`; candidate code is
  expected to be reviewed and merged first.
- Policy bounds and required benchmark names live in code and are validated before any
  benchmark runs.
- The candidate harness and manifest are used to measure the candidate, but a candidate
  must not be able to silently weaken thresholds or drop benchmarks. Hard bounds and
  required-name validation are mandatory.
- Prefer pinning the policy/manifest from `main` or a protected release branch. If the
  candidate must supply the manifest for new benchmarks, record the manifest hash and
  require code review of validator changes.
- External datasets must be content-addressed and cached; do not trust an unverified
  download in a release run.
- Use least-privilege workflow permissions, PyPI OIDC, and no long-lived publishing
  secrets.
- Branch protection must prevent direct pushes to `main`/`dev` outside the release flow.

---

## 6. Failure handling

- Missing dataset, wheel, sdist, artifact, shard, fixture, or summary: fail closed.
- Truncated records, incomplete shards, wrong case counts, duplicate keys: fail closed.
- Benchmark timeout or non-zero worker exit: fail the affected entry.
- Inconclusive speed test, missing samples, NaN/inf timing: fail the release.
- CI failure, skipped required job, or CI on a different SHA: block promotion.
- A failed release must leave the repository, `main`, tags, and PyPI unchanged, apart from
  retained diagnostic artifacts.
- Reruns are allowed for transient infrastructure failures only; do not rerun until a
  favourable benchmark result appears.
- Every failure message must name the entry, shard, case, metric, and observed/expected
  values.

---

## 7. Testing and acceptance

### 7.1 Required tests

- Manifest validation: weak thresholds, missing required benchmarks, bad repeats/shards,
  rejection before any run.
- Deadline quality: converged baseline at 24/25 ms; 9x worse candidate; jitter within
  tolerance; missing history; stalled/max_steps statuses.
- Order/warmup: identical code with a cold first-position penalty must pass; a real
  slowdown/regression must still fail.
- Aggregation: rotating per-case regressions across repeats must fail; any repeat
  regression must fail; every shard must be complete.
- Speed: point-estimate-vs-lower-bound cases, explicit floor, `min_speedup=1.0`, too few
  samples, zero variance, sequential looks/alpha spending.
- Shards: empty, truncated, duplicate, overlapping, mismatched metadata, missing shard.
- Promotion: moved base, moved candidate, existing tag, already-promoted rerun, failed
  prerequisite.
- Workflow: matrix generation, artifact names/paths, job dependencies, permissions, and
  no-promotion-on-PR behavior.

### 7.2 Adversarial suite

Every red-team finding that is accepted must become a permanent test. The suite should
include controlled records for the exact false passes/false failures found in review, not
just happy-path unit tests. The release gate must not rely on external datasets for these
tests.

### 7.3 Calibration

Before blocking releases, run the gate in report-only mode for at least two real release
candidates. Record:

- same-build false-reject rate;
- any false pass found by a human or a later red-team pass;
- runtime overhead of warmup/order balancing;
- missing/flaky shard frequency.

Promote report-only to blocking only after those results are acceptable.

### 7.4 Acceptance checklist

- [ ] Release workflow dispatch pins base/candidate and validates versions/tags.
- [ ] CI on the candidate SHA is a promotion prerequisite.
- [ ] All manifest entries and shards run; complete, disjoint, non-empty.
- [ ] Warmup is discarded; measured rounds are order-balanced.
- [ ] Settled loss, deadline loss, target reach, rank tau, status, and non-finite rules are
      enforced.
- [ ] Speed uses a lower confidence bound and the configured floor.
- [ ] Any measured regression fails; no majority cancellation.
- [ ] Manifest hard bounds and required names are enforced before any run.
- [ ] Failures block promotion and publication; summaries are still uploaded.
- [ ] Promotion is atomic and idempotent.
- [ ] PyPI/GitHub release happen only after promotion.
- [ ] Full test suite, adversarial suite, and workflow validation pass.
- [ ] One clean red-team round on the frozen head.

---

## 8. Interfaces

### 8.1 `bench.release_gate`

- `matrix` — validate the manifest and print the GitHub Actions matrix JSON.
- `datasets` — print the dataset list for the fetch step.
- `run --name <entry> --shard <n> --base-python <path> --cand-python <path>
  [--min-speedup <S>] [--out <dir>]` — run one entry/shard and exit non-zero on failure.
- `worker <spec-json> <records.jsonl>` — internal worker invoked with the installed
  base/candidate package.

### 8.2 Workflow inputs

`benchmark-sweep.yml` receives `base_sha`, `candidate_sha`, and optional `min_speedup`.
`release.yml` receives optional `min_speedup` and must expose a report-only switch when
that mode is implemented.

### 8.3 Exit codes

- `0`: all required checks passed (or an already-promoted idempotent rerun).
- non-zero: any validation, benchmark, CI, artifact, or promotion failure.
- No partial-success exit code.

---

## 9. Current implementation status

At commit `962382c` the PR includes:

- `bench/release_gate.py` with warmup, order-balanced measured rounds, same-budget deadline
  checks, final-loss checks, any-round regression failure, hard policy bounds, and required
  benchmark validation;
- `bench/configs/release.toml`;
- `release.yml` / `benchmark-sweep.yml` wiring, reusable CI, atomic promotion, and PyPI
  publication;
- release regression tests and red-team repros that now fail correctly.

Known gaps against this spec to close before calling the release automation complete:

- machine-readable `summary.json` per shard is not yet emitted;
- there is no report-only workflow input yet;
- the candidate still supplies the harness and manifest (hard bounds reduce the risk, but a
  pinned policy from `main` would be stronger);
- `--min-speedup 1.0` normalization is not yet applied consistently across all adapters;
- the first real report-only release run is still required for calibration.
