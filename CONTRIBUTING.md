# Contributing to symbfitrs

symbfitrs welcomes improvements from people and from AI agents. A change merges because a
benchmark gate measured it, not because someone liked it. Priorities, in order: **quality**
(fits that solve), **speed**, then **code quality**.

Every change reaches `dev` through a pull request: `dev` refuses direct pushes and requires
the **static** and **gate verdict** checks. AI agents: read
[Instructions for AI agents](#instructions-for-ai-agents) before you start.

## The rules

1. **One idea per PR.** Keep it small. Two ideas in one PR cannot be told apart by the gate;
   send them separately.
2. **Pick a gate mode.** Put one line in the PR description:

   | Line | Use it when | Passes when |
   |---|---|---|
   | `Gate: speed` | you made fitting faster | no panel case lost, solved count not lower, and a speed-up of at least 1% across three runners |
   | `Gate: accuracy` | you made more problems solve | no panel case lost, the solved count rises, and it is not more than 2% slower |
   | `Gate: simplify` | you removed code | no panel case lost, not slower, and production lines fall |
   | `Gate: feature` | anything else (default) | no panel case lost, not slower |

   Simplifications, even one-liners, are judged on non-regression: they need not be faster.
3. **Timing.** Timing is skipped only when the compiled build is byte-identical to the base
   (docs- or test-only changes); add `Perf: yes` to time it anyway. A speed-up below 1% can
   still merge through `Gate: feature`, as long as it is not slower. A speed-up's size
   depends on the machine, so speed mode's long stage runs on three hosted runners and
   combines them; each runner times base and candidate on itself.
4. **A failed test is final.** The gate uses a sequential test with designed error rates
   (5% each way); its decision stands. Do not rerun it, and do not resubmit the same code: a
   ledger of failed builds rejects it without running. Come back with a different idea.
5. **Passing is not the same as merging.** See below for what merges on its own.
6. **Run the local checks first:** `uv run gate` and `uv run check` must exit 0.

## What the gate measures

- **Panel.** A fixed, versioned set of problems that the last release solves comfortably.
  Every panel case must keep solving; losing one blocks in every mode. Quality is measured
  with a deadline far above what each case needs, so "solved" depends on the code, not on
  the runner's speed. The solved count S also counts a pinned frontier set of problems the
  last release does not solve.
  The quality run uses generic CPU code paths in numpy, OpenBLAS and libm, so S is the same
  on every hosted runner type.
- **Speed.** Base and candidate run side by side on the same runner, warmed up, case by case
  in A-B-B-A order.
  The score M is the geometric mean of per-case base/candidate time ratios (above 1 means
  faster). A sequential test (SPRT) adds passes until it decides.
- **The judge comes from the base branch.** On a PR, the gate's code, panel and policy are
  taken from the PR's base commit; only the two solver builds come from your branch. A
  change to the gate or the panel takes effect after it merges
  ([`docs/how-to/how-to-change-the-panel.md`](docs/how-to/how-to-change-the-panel.md)).
- **Two stages.** A short test on a small panel subset runs on every push (cheap filter); the
  full panel runs on the PR and is the one that counts.

## Advice

This is advice, not a gate rule.

- **Optional features should cost nothing when switched off; decide per fit, not per step.**
  Check once per fit whether a feature (tracing, a step limit) is on and choose the code path
  then, for example through a generic parameter as the solver does for bounds
  (`const BOUNDED: bool`). A check inside the per-step loop is paid by every fit, and the
  gate measures it: #151's first version cost 1.3–1.9% that way
  ([`docs/plans/GATE_V2_VALIDATION.md`](docs/plans/GATE_V2_VALIDATION.md), rows 6 and 7).

## What merges automatically

**Auto-merge is currently off** (`[automerge] enabled = false` in `bench/gate/policy.toml`).
A PR that qualifies gets the `gate-v2-would-merge` label instead, and the owner merges it.
The owner turns auto-merge on once the labels have matched their own judgement for a while.

When it is on, a PR into `dev` that passes the full-panel test merges by itself (merge commit) when it only
changes `src/**`, `python/symbfitrs/**`, `tests/**`, `CHANGELOG.md` or `.github/changes/**`,
stays within the per-file line budgets in `tests/unit/test_architecture.py`, and its
decision is in the ledger. Adding new tests is fine; changing or deleting an existing test
routes to the owner, so that a test cannot be bent to enforce behaviour nobody wanted.

Anything touching the gate (`bench/**`), workflows (`.github/**`), benchmark data
(`data/**`), dependencies (`pyproject.toml`, `Cargo.toml`, `Cargo.lock`) or policy files, or
going over a line budget, is labelled `needs-owner` and waits for the owner. A change may
raise its own file's line budget in the same PR, with a comment saying why; that also routes
it to the owner.

## Instructions for AI agents

You are welcome to work on this repository on your own for long stretches. The gate, not a
reviewer, decides whether your work is good enough, so work with it:

1. **Start from `dev`.** `git fetch origin && git switch -c <topic> origin/dev`. One branch
   per idea, named for the idea.
2. **Never push to `dev` or `main`.** Push your branch and open a pull request into `dev`.
   The branch rules refuse direct pushes; don't look for a way around them.
3. **One idea per PR, with a gate mode.** Put `Gate: speed`, `accuracy`, `simplify` or
   `feature` on its own line in the PR description (see [the rules](#the-rules)). Say in
   one or two sentences what you changed and why you expect it to help.
4. **Stay in your lane.** Change `src/`, `python/symbfitrs/` and `tests/` (new tests only),
   plus a `.github/changes/<topic>.md` note. Do not edit `bench/`, `data/`, `.github/`
   workflows, `policy.toml`, dependency files, or existing tests: those route to the owner,
   and changing what judges your work defeats the gate.
5. **Check locally first.** `uv run check` and `uv run gate` must exit 0 before you push.
6. **Read the result, don't fight it.** A failed gate is final: don't rerun it, and don't
   resubmit the same build (the ledger rejects it). Read the gate summary on the PR. It says
   which cases were lost or how much slower M was. Close the PR and come back with a
   different idea. A pass labelled `needs-owner` waits for the owner; leave it alone.
7. **Look for a deterministic cause.** When something is slower or a case stops solving,
   find out why (profile it, trace the fit). Never explain a result as noise or luck, and
   never retry until it passes.
8. **Report what you tried.** When you stop, leave a short summary on your last PR or issue:
   ideas tried, gate results, and leads for whoever comes next, as #172 does.

Good targets: speed on the panel's slower families, more frontier cases solved, open issues such
as #172, and leads in closed PRs' write-ups.

## Releases

Releases go from `dev` to `main` after gate v2's pre-release run against the last release, read by
the owner: [`docs/how-to/how-to-do-a-release.md`](docs/how-to/how-to-do-a-release.md).
