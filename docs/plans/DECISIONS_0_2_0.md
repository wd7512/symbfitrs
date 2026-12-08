# v0.2.0 Decisions

**Status:** Final
**Date:** 2026-12-05
**Owner:** @wd7512

Accepted in the v0.2.0 planning session. The owner's final instruction was:
"Go execute start with pushing updates to the plans, then sequentially run things."

This record fixes the scope and sequencing for the remainder of the v0.2.0 cycle. It
supersedes the narrower Phase C scope recorded in `HANDOVER_0_2_0.md` section 5 and
`PLAN_0_2_0.md` section 3.2 before this date.

## 1. Goal

Ship `symbfitrs` v0.2.0 from `dev-2-0` to `main`: a Rust-first repository that installs
from both Cargo and pip, is faster and at least as accurate as v0.1.3, and is about 15%
smaller in production lines.

## 2. Feature baseline

Required for v0.2.0:

- **#57** convergence and fit telemetry: `converged`, `steps`, `n_nonfinite`, and
  **opt-in** `history_ms` / `history_loss`.
- **#60** parameter bounds: `bounds={name: (lo, hi)}` on `Model.fit` and
  `Pool.fit_many`.
- **#61** `Model.diagnose`: rank, conditioning, unidentified directions, covariance,
  standard errors, correlations, and warnings; `weights` and `bounds`; no `prior`.
- **#62** `Model.profile`: fixed-parameter grid, single `p0`, optional `bounds`; no
  multi-start.

Already merged and part of the baseline:

- **#58** `Model.predict`, `Model.jacobian`, and compiled models in `Pool.fit_many`.
- **#59** `atan2`, `wrap`, `step`, `expwerfc`, and parameter-wins-over-`pi`.

Deferred beyond v0.2.0:

- #11 multi-start fitting.
- #14 accepted-step trace and `max_steps`.
- #19 Gaussian priors / MAP regularisation.

Discontinued:

- #63 `symbfitrs.empirical_bayes`.
- #64 built-in Adam (`method="adam"`, `lr=`).

## 3. #57 behaviour change

History becomes **opt-in**. v0.1.3 always recorded history; v0.2.0 records it only when
requested. This is a deliberate behaviour change and is listed in `CHANGELOG.md`.

- `FitResult.status` remains authoritative; `converged` derives from it.
- The default `fit` / `fit_many` path records no history and stays zero-overhead.
- A deadline fit with history off must still return usable best-so-far parameters and
  loss.
- Tests cover both the default path and the opt-in history path.
- The exact API shape (`fit_with_history` vs a `history` option) is an implementation
  detail for the #57 PR.

## 4. Size and packaging

- Production lines for the release candidate must be **at most 3,000**, about **6%
  fewer** than v0.1.3's 3,188. The owner relaxed the original 2,710 (~15%) ceiling after
  the four required features measured 2,998 lines; even their issue budgets summed to
  2,712, so the original cap could not coexist with the required scope.
- The release wheel must be **at least 10% smaller** than the published v0.1.3 wheel.
- The 3,000 ceiling is a release gate, not a per-PR budget. Per-file budgets in
  `tests/unit/test_architecture.py` remain in force.

## 5. Routing-first architecture

The solver dispatch is explicit, not scattered across branches.

- One `ProblemClass` / `Route` enum with three bins: `Linear`, `Separable`, `Full`.
- One classification point before any solver runs.
- `Linear` gets a dedicated `solve_linear` path that does not compute `U` and does not
  construct VarPro scaffolding.
- Rank-deficient linear problems stay in `Linear` and use the SVD/minimum-norm path.
- A bound on a linear parameter disables VarPro. A prior, if ever added, disables
  VarPro.
- Scaffolding comments state the routing-first rule: classify first; a bin exists only
  if it selects a materially different algorithm; add future bins at the classifier,
  never as one-off branches.
- The comments mark the extension points for `bounds`, `prior`, `profile`, and
  `diagnose`.

## 6. Router and bounds are separate changes

- The router and pure-linear path land as one standalone PR, gated as a speed change
  with a targeted linear-family benchmark.
- If that speed change fails its own gate, **park it**. Do not fold it into #60.
- #60 bounds lands as its own PR. If the router is parked, #60 uses the smallest local
  conditional needed to disable VarPro for bounded linear parameters. The router can
  replace that conditional later.

## 7. Build order

1. #57 telemetry.
2. Router and pure-linear path (standalone; park on a failed speed gate).
3. #60 bounds.
4. #61 `diagnose`.
5. #62 `profile`.
6. Staging sign-off.
7. Tier 3 against v0.1.3 on the exact frozen release candidate.

The router and #57 may proceed in parallel in separate worktrees. #61 and #62 follow
#60 because they use bounds.

## 8. Staging sign-off

`dev-2-0` is not ready for Tier 3 until all of the following are true:

- All in-scope features are merged, except a router that failed its own gate and was
  parked.
- `static`, Tier 1, and Tier 2 pass on the exact staging HEAD.
- Production lines are at most 3,000; the wheel size gate passes.
- The known-regression reproducers **pass**, not merely exist. This includes the five
  Stringer solved-to-unsolved cases and the worst loss, parameter-recovery, and
  deadline-loss regressions from the last Tier 3 report.
- No release-blocking issue or PR remains.
- Version, changelog, and documentation are frozen.

## 9. Tier 3

- Run the full Tier 3 sweep against published v0.1.3 on the exact frozen release
  candidate SHA.
- Do not run Tier 3 on unfinished staging or a moving branch.
- No changes during the run. If it fails, fix, re-freeze, and rerun on the new exact
  SHA.
- Tier 3 remains a hard gate: no waived per-case regressions, no threshold changes to
  make a candidate pass. §13 is the one owner-approved exception.

## 10. Validation

- `uv run gate` and `uv run check`.
- `cargo test --release --no-default-features` and `--features python`.
- Tier 1 and Tier 2 paired gates on the exact staging HEAD.
- Targeted known-regression reproducers.
- Full Tier 3 report on the exact release candidate.
- Wheel and production-line size gates.

## 11. Risks

- #57's timing floors are noisy and have repeatedly missed by small margins.
- The router may fail its standalone speed gate.
- #61 and #62's historical implementations exceed their target budgets; both need
  tighter rewrites.
- The measured feature total is 2,998 production lines, two lines under the relaxed
  3,000 ceiling. Further feature growth needs trimming or a new owner decision.
- Tier 3 will still surface unknown issues. The targeted reproducers reduce, but do not
  eliminate, that risk.

## 12. Gates block regressions, not drift

**Date:** 2026-12-06. Approved by the owner on #123.

- A per-case finding blocks only when the candidate loses something the baseline had:
  a solved case (`CASE_REGRESSION`), the baseline's loss target, a minimum-norm
  reference, or a fit without solver failure. The total solved count must not fall.
  Missing or invalid evidence still blocks.
- Loss, deadline loss, parameter error and non-finite evaluation counts are reported as
  drift in both directions and never block. Any change to a solver trajectory moves
  them, including on cases neither build solves, so blocking on them asked every change
  to improve or hold every case: an impossible goal that blocked #120 for matching
  v0.1.3 exactly.
- This restores the per-case rule in `PLAN_0_2_0.md` §8.5. It is fixed before freeze,
  as §9 requires; it is not a threshold change to pass a running Tier 3.

## 13. Tier 3 requires no slowdown, not a 1% median gain

**Date:** 2026-12-06. Decided by the owner after two failed promote runs on `0b3c4d6`.

- Tier 3's timing rule is now LCB₉₅ ≥ 1.00 on `wall_ms`, `rust_ms` and `batch_ms`: the
  release must be no slower than the published baseline. The median > 1.01 requirement
  is removed for Tier 3 only; a `Gate: speed` PR still needs it.
- This is a threshold change after a failing Tier 3, which §9 rules out. It is recorded
  as an explicit owner exception, not a correction.
- Evidence. On solver-identical code (`d291011`, `0b3c4d6`), five Tier 3 runs measured
  wall medians of 1.018, 1.021, 1.020, 1.008 and 1.009 against v0.1.3, and Rust medians
  1.016, 1.016, 1.019, 1.013 and 1.009. Every lower bound was ≥ 1.0058. The full-precision
  workload digest differed on the last run while every case matched to 3.4e-13 relative,
  so the runs landed on different runner hardware. A 1% per-fit median sits inside that
  spread. The two failed promote runs ([47664713932], [47670021043]) also had a
  `CASE_REGRESSION` on the first; that rule is unchanged, and the second had none.
- 0.2.0's gains are size (wheel −11.5%, 2,996 lines), batch throughput (2.6–3.3×) and
  features. Per-fit time is held at "no slower".

[47664713932]: https://github.com/wd7512/symbfitrs/actions/runs/47664713932
[47670021043]: https://github.com/wd7512/symbfitrs/actions/runs/47670021043

## 14. The production-line ceiling and wheel-size rule are removed after v0.2.0

On 2026-12-08, after v0.2.0 shipped at 2,996 lines, the owner removed the 3,000-line Tier 3
ceiling from §4 so that the deferred Phase C features (#11, #14, #19) can land. Tier 3 no
longer checks total production lines. Per-file budgets in `tests/unit/test_architecture.py`
stay in force; a feature that needs more room raises its file's budget in the same PR. The
`simplify` mode still requires fewer production lines, and reports still show the line delta.

The same day the owner also removed §4's rule that the release wheel be at least 10% smaller
than the published one. Tier 3 still reports both wheel sizes (`Wheel bytes base → candidate`)
but no longer fails on them, so a release that adds features may grow the wheel.
