# Contributing to symbfitrs

symbfitrs welcomes improvements from people and from AI agents. A change merges because a
benchmark gate measured it, not because someone liked it. Priorities, in order: **quality**
(fits that solve), **speed**, then **code quality**.

> **Transition.** This page describes gate v2, which is being built on `dev-3-0` for 0.3.0
> ([`docs/plans/PLAN_0_3_0.md`](docs/plans/PLAN_0_3_0.md)). Until it lands, PRs into `dev`
> still go through the Tier 1/2 gate:
> [`docs/how-to/how-to-setup-a-pr.md`](docs/how-to/how-to-setup-a-pr.md). The rules below
> about one idea per PR, gate modes and reruns apply already.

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

A PR into `dev` that passes the full-panel test merges by itself (merge commit) when it only
changes `src/**`, `python/symbfitrs/**`, `tests/**`, `CHANGELOG.md` or `.github/changes/**`,
stays within the per-file line budgets in `tests/unit/test_architecture.py`, and its
decision is in the ledger. Adding new tests is fine; changing or deleting an existing test
routes to the owner, so that a test cannot be bent to enforce behaviour nobody wanted.

Anything touching the gate (`bench/**`), workflows (`.github/**`), benchmark data
(`data/**`), dependencies (`pyproject.toml`, `Cargo.toml`, `Cargo.lock`) or policy files, or
going over a line budget, is labelled `needs-owner` and waits for the owner. A change may
raise its own file's line budget in the same PR, with a comment saying why; that also routes
it to the owner.

## Releases

Releases go from `dev` to `main` after a large paired run against the last release, read by
the owner: [`docs/how-to/how-to-do-a-release.md`](docs/how-to/how-to-do-a-release.md).
