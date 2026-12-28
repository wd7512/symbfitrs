# Contributing to symbfitrs

People and AI agents are both welcome. A change merges because a benchmark gate measured it,
not because a reviewer liked it. The priorities, in order, are **quality** (fits that
solve), **speed**, then **code quality**.

## Making a change

1. **Branch from `dev`:** `git fetch origin && git switch -c <topic> origin/dev`. One idea
   per branch. The gate can't tell two ideas apart in one PR.
2. **Check locally:** `uv run check` and `uv run gate` must exit 0.
3. **Open a PR into `dev`** with one gate-mode line in the description:

   | Line | Use it when | Passes when |
   |---|---|---|
   | `Gate: feature` | anything else (default) | no panel case lost, not slower |
   | `Gate: speed` | you made fitting faster | no panel case lost, S not lower, a clear speed-up overall, or 1% in one area with no slowdown overall |
   | `Gate: accuracy` | more problems solve | no panel case lost, S rises, no slower |
   | `Gate: simplify` | you removed code | no panel case lost, not slower, fewer production lines |
   | `Gate: memory` | you made fitting use less memory | no panel case lost, S not lower, not slower, 1% less peak memory over all scenarios or 10% less in one, no scenario up 5% |

   Timing is skipped when the compiled build is byte-identical to the base. Add `Perf: yes`
   to time it anyway. A speed-up under 1% can still merge as `Gate: feature`. A `Gate:` line
   naming any other mode fails the gate at once, so a typo can't fall back to feature. The
   mode is read when the PR is opened or pushed to, so after editing it push a new commit.
4. **Read the gate summary on the PR:** S (the solved count) for both builds, any lost case,
   and the timing test's M with its interval. **A failed test is final.** Don't rerun it,
   and don't resubmit the same build: the ledger rejects it. Come back with a different
   idea.

`dev` refuses direct pushes. A PR needs the **static** and **gate verdict** checks to merge.

## Share a use case

Start with [measured applications](docs/competitive-advantage.md#measured-applications).
If yours is missing, describe the model, data size, starting values and what counts as a
useful fit. A small [benchmark pilot](docs/how-to/how-to-add-a-benchmark.md) can show
where the solver works well and where a trade-off matters. Once the release sweep covers
it, [add the application to the guide](docs/competitive/methodology.md#adding-an-application).

The [opportunities for improvement](docs/competitive-advantage.md#opportunities-for-improvement)
are examples. Choose a question that matters to your workload. Publishing a measurement
doesn't commit anyone to changing the solver or the gate panel.

## Pick a target

Most PRs take one of two paths. Both start from the current baseline: the
[benchmark reports](docs/benchmarks.md) and the [competitive map](docs/competitive/methodology.md).
Both score each problem against one of three objectives: parameter recovery, a fixed
reference loss, or the best loss found.

**Make fitting faster.** Profile one of the panel's slower families or a frontier case and
change the solver. Open the PR with `Gate: speed`. It passes if no panel case is lost and
the long test shows either a speed-up of the full panel beyond the noise of four runners (no
minimum size), or one area at least 1% faster with the panel no slower. Every other area and
group still needs M >= 0.99. If the PR also solves more cases, being no slower is enough.
Run `uv run gate` first, and report
the cost in lines as described under [Keep it lean](#keep-it-lean).

**Take a box on the competitive map.** Boxes marked ▼ disadvantage, ◆ mixed, ◌ no strong
rival or ? unverified are open questions. How you answer one depends on the box:

1. **Reproduce it.** Run `uv run python -m bench.competitive list`, then rerun the box against
   its deciding competitor with `run <row> <bin> --against <id>`. See
   [Rerun a box](docs/competitive/methodology.md#rerun-a-box).
2. **A solver change** (▼ or ◆) is a normal gate PR, usually `Gate: speed` or
   `Gate: accuracy`. The gate judges the change. The map moves at the next release sweep,
   never in the solver PR.
3. **New evidence** (◌ or ?) means running a strong competitor where none was run, or
   covering a size that has no data. Add an experiment or suite under `bench/`, outside the
   package, and run it hosted. Commit its cases under `docs/competitive/evidence/` as a
   `[[source]]` in `taxonomy.toml`, then `python -m bench.competitive build`. A competitor
   counts as strong only if the row lists it and it gets exact derivatives.
4. **A changed verdict is a claim change** and needs the owner, whichever way it moves.
   Report the losses as plainly as the wins.

## What the gate measures

What a fit's `status` and `success` promise, and what counts as solved: [`docs/definitions.md`](docs/definitions.md).

- **Panel:** a fixed, versioned set of problems the last release solves comfortably. Losing
  any of them blocks the PR in every mode. Quality runs with a deadline far above what each
  case needs, on generic CPU code paths, so "solved" depends on the code, not the runner.
  S also counts a pinned frontier set of problems the last release doesn't solve.
- **Speed:** base and candidate run on the same runner, warmed up, case by case in A-B-B-A
  order. M is the geometric mean of per-case base/candidate time ratios (above 1 means
  faster). Four runners are pooled, and four more when the answer is close. Every change that
  does not claim a speed-up needs the same pooled M, accuracy changes included: run extra work
  only on the fits that need it. A short stage on a panel subset runs first; the full panel
  decides. A PR that changes nothing in the build skips the speed test.
- **The judge comes from the base branch:** gate code, panel and policy are taken from the
  PR's base commit, and only the two solver builds come from your branch. Changing the panel:
  [`docs/how-to/how-to-change-the-panel.md`](docs/how-to/how-to-change-the-panel.md).

Every threshold is in `bench/gate/policy.toml`. The values are final; changing one needs a new
calibration and the owner's approval ([`docs/calibration/gate-v2.md`](docs/calibration/gate-v2.md),
[`docs/plans/GATE_V2_VALIDATION.md`](docs/plans/GATE_V2_VALIDATION.md)).

## Merging

**Auto-merge is on** (`[automerge] enabled = true` in `bench/gate/policy.toml`). A PR that
passes STC and LTC, whose other checks all passed and that qualifies is merged by the gate.

A PR qualifies only in a mode where the gate proves a gain: `Gate: speed`, `Gate: accuracy`
or `Gate: simplify`. `Gate: feature` proves only that nothing got worse, so a feature PR
always waits for the owner. It also has to change only `src/`, new files in `tests/`,
`CHANGELOG.md` or `.github/changes/`, and stay within the line budgets in
`tests/unit/test_architecture.py`.
Anything else gets `needs-owner` and waits for the owner: the gate (`bench/`), workflows
(`.github/`), the Python wrapper (`python/symbfitrs/`) and bindings (`src/python.rs`), data,
dependencies, policy files, existing tests, or a raised line budget.

The gate checks speed and solved counts, not intent, so the added lines are also read
(`content_reasons` in `bench/gate/automerge.py`). Rust may use only plain computation: no
`unsafe`, `extern`, I/O, processes, network, environment, `include*!`, `#[path]`, pyo3, and
only the std modules in `STD_ALLOWED`. New test modules are `test_*.py` (or `tests/*.rs`),
import only `PY_TEST_ALLOWED`, and don't run code dynamically, write files or add pytest
hooks. Code that needs more is fine; it goes to the owner.

## Instructions for AI agents

Follow everything above. In addition:

1. **Never push to `dev` or `main`,** and don't look for a way around the branch rules.
2. **Stay in the auto-merge lanes** listed under Merging. Don't edit the gate, workflows,
   policy or existing tests: changing what judges your work defeats the gate.
3. **Find the deterministic cause.** When something is slower or a case stops solving,
   profile it or trace the fit. Never put a result down to noise or luck, and never retry
   until it passes.
4. **Leave a write-up when you stop,** on your last PR or issue: ideas tried, gate results,
   and leads for whoever comes next. #183 is the model.
5. **Leave `needs-owner` PRs alone.**

Good targets: speed on the panel's slower families, frontier cases, and open issues such as
#183.

### Keep it lean

A gate pass proves a gain, not that the code deserves to stay. The lean norm is tens of
lines — e.g. wrap-by-modulo (#213) was +38/−1. Larger diffs carry the burden of proof.

- **One mechanism, one proven gain per PR.** If two mechanisms each pass alone, split them.
- **Implement only what measured in this PR.** Patterns, links, arms or public APIs with
  zero measured gain are deleted before merge, not hidden behind a feature flag: flag-off
  dead code is still debt, and a flag that differs between the Rust and Python builds is
  two products.
- **Don't port explore branches wholesale.** Translate the proven algorithm fresh and
  compactly into the current architecture and budgets; a cherry-picked module imports its
  whole history with it.
- **Line budgets are ceilings, not targets.** Raising one (`tests/unit/test_architecture.py`)
  to fit new code is `needs-owner` and never rides along silently with a gain claim.
- **Report the cost of the gain:** production lines separately from tests/bench, plus lines
  per gained case (accuracy) or per % of M (speed). Around 200+ production lines needs a
  per-component justification in the PR body, or a split, or a smaller design.
- **Prefer deletion.** When behaviour is unchanged, `Gate: simplify` should shrink the code.

## Advice

- **Optional features should cost nothing when off. Decide per fit, not per step.** Choose
  the code path once per fit, for example through a generic parameter as the solver does for
  bounds (`const BOUNDED: bool`). A check inside the per-step loop is paid by every fit: #151
  cost 1.3–1.9% that way.

## Releases

Releases go from `dev` to `main` after a pre-release run against the last release:
[`docs/how-to/how-to-do-a-release.md`](docs/how-to/how-to-do-a-release.md).
