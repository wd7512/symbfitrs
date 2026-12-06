# v0.2.0 Engineering Handover

## 1. Mission

Deliver `symbfitrs` v0.2.0 end to end: a **Rust-first repository** that installs from both Cargo and pip, whose stripped core is rebuilt through a **Stockfish-style, evidence-driven PR gate**, and which ships only after beating the published v0.1.3 on speed and quality.

Non-negotiable outcome: the published v0.2.0 is **faster, at least as accurate, and materially smaller** than v0.1.3.

## 2. If you get stuck — do not stop

Stopping is the one failure mode we cannot recover from.

1. Push the branch as-is and open a draft PR into `dev-2-0` with a comment: what you tried, the exact failing command and output, and the smallest question you need answered.
2. Comment on the issue and tag `@wd7512`. Do not sit idle waiting for a reply.
3. Switch to any unblocked Phase A/B/C issue and keep moving; leave the blocked one open with your notes.
4. Never bypass a gate, merge red, force-push, or publish to get unstuck. A failing gate is information, not a stop sign.
5. If the same root cause defeats two attempts, write a short note on the issue and hand it back for a pairing session — then continue elsewhere.

## 3. Where everything lives

| Item | Location |
| :--- | :--- |
| Integration branch | `dev-2-0` (pushed; HEAD `e8b549d` at the time of this update) |
| Last release | `main` = `v0.1.3` = `c0edad2` |
| Old development line | `dev` = `1d45439` (synced at release, not before) |
| Settled scope | `docs/plans/DECISIONS_0_2_0.md` |
| Plan (read §8 first) | `docs/plans/PLAN_0_2_0.md` |
| PR and release guides | `docs/how-to/how-to-setup-a-pr.md`, `docs/how-to/how-to-do-a-release.md` |
| Milestones and issues | GitHub milestones `v0.2.0 Core & Gate Overhaul`, `v0.2.x Core Math & Speed Re-entry`, `v0.2.x Feature Re-entry` |

Do not merge into `main` until the Tier 3 release gate passes on the exact candidate SHA.

## 4. Key decisions (do not relitigate without the owner)

1. **Rust-first root crate.** `Cargo.toml` and `src/` at the repository root. `default = []`; dependencies only `nalgebra`, `libm`, optional `pyo3`. No build script, no C/C++, no benchmark dependencies in the root crate.
2. **Python stays first-class.** `maturin` builds `symbfitrs._core` from `src/python.rs` behind `--features python`; the Python wrapper lives in `python/symbfitrs/`.
3. **Strip to v0.1.0, then re-earn everything.** The `dev-2-0` foundation is the v0.1.0 core (`3b42851`). Every later feature and every later numerical/speed improvement re-enters through its own PR and its own issue. Do not cherry-pick whole branches back; rewrite concisely under a LoC budget.
4. **`dev-2-0` is staging, not a release.** Phase B and the chosen Phase C issues must land before v0.2.0 goes to `main`. Never publish the stripped core.
5. **Complexity is a liability.** Zero-plumbing `FitOptions` struct; no function takes more than five arguments; per-file production LoC budgets; replace inferior code paths instead of stacking fallbacks; delete dead branches.
6. **The gate decides, not intuition.** Paired A/B, same runner, same fixed case list, per-case regressions reported, `wall_ms` and `rust_ms` and batch throughput, loss and parameter-recovery targets.
7. **Tier 3 runs unsharded on one runner.** Cross-VM CPU differences are larger than the effects being measured.
8. **`status` is authoritative.** `converged` derives from it. Benchmark "solved" is a case-specific loss/parameter target and is independent of `FitResult.success`.
9. **`0.2.0` may intentionally drop experimental `0.1.x` API.** Removals are listed in `CHANGELOG.md`; the required release surface is inventoried in plan §3.2.
10. **History is opt-in.** v0.1.3 always recorded history; v0.2.0 records it only when requested. This is a deliberate behaviour change. `status` stays authoritative, and deadline fits must still return usable best-so-far parameters and loss when history is off.
11. **Route first.** Solver dispatch is one explicit `Linear` / `Separable` / `Full` classifier. A new bin exists only if it selects a materially different algorithm. The router and `#60` bounds are separate PRs; if the router's speed gate fails, park it rather than folding it into `#60`.
12. **The release is smaller in production lines.** The ceiling is 3,000 lines (about 6% fewer than v0.1.3's 3,188), relaxed from 2,710 by the owner because the required feature set measures 2,998. The wheel must be at least 10% smaller. The old 25% line gate is retired.
13. **Diagnostics are in scope, deferred features are not.** `#61` supports `weights` and `bounds`, not `prior`. `#62` supports one `p0` and optional `bounds`, not multi-start.

## 5. Execution order

| Phase | Issues | Notes |
| :--- | :--- | :--- |
| A1 | #48 | Mechanical move as one commit, strip-back as a second commit. |
| A2 | #49 | `wills-agentic-tools`, architecture/LoC checks, packaging smoke tests. |
| A3 | #46 | Tier 1 (<10 s) and Tier 2 (~2 min), per-event baseline SHA, A/A calibration. |
| A4 | #47 | Tier 3 manual release gate and atomic publish. |
| B | #50–#56 | Core math and speed re-entry. All required before release. |
| C | #57, #58, #59, #60, #61, #62 | Required telemetry, bounds, diagnostics and profile. #58/#59 are merged. #11, #14 and #19 are deferred; #63 and #64 are discontinued. |
| Router | — | `Linear` / `Separable` / `Full` dispatcher and pure-linear path, separate from #60. Park it if its own speed gate fails. |
| Sign-off | — | All required work merged, static/Tier 1/Tier 2 green, known-regression reproducers passing, version/changelog/docs frozen. |
| Release | — | Tier 3 on the exact frozen candidate SHA vs published v0.1.3, tag `v0.2.0`, sync `dev`, delete `dev-2-0`. |

Start B only after Tier 2 exists: the re-entry PRs are the point of the exercise.
Do not start Tier 3 until the sign-off row is complete.

## 6. Definition of done

- `cargo test --release --no-default-features` and `--features python` pass.
- `uv run gate` and `uv run check` pass, including the architecture and packaging checks.
- A wheel built from the sdist installs in a clean venv and fits; a minimal external Rust consumer builds against the packaged crate with default features.
- Staging sign-off is complete: all in-scope features merged, `static`/Tier 1/Tier 2 green on the exact HEAD, and the known-regression reproducers **pass** rather than merely exist.
- Production lines are at most 3,000 (about 6% fewer than v0.1.3); the wheel is at least 10% smaller.
- Tier 3 passes on the exact frozen release candidate SHA against `v0.1.3`: no case regressions, quality at least equal, speed clearly better, size limits met.
- All Phase B issues merged; #57/#60/#61/#62 merged; #11/#14/#19 deferred and documented; #63/#64 discontinued.
- `CHANGELOG.md` and version updated; `dev` synced to the release commit; `dev-2-0` deleted.

## 7. Reference commits

Inspect with `git show <sha>`; rewrite, do not copy wholesale.

| Work | Reference |
| :--- | :--- |
| v0.1.0 core | `3b42851` |
| Tall Cholesky normal equations | `0510067`, `0c3bb3f`, `8fd027b` |
| `qrsolv` Givens sweep | `decdcc6` |
| Verified SVD + Jacobi fallback | `ed577eb` |
| VarPro rank-deficient handover | `ed577eb` |
| Tape binding + slot reuse | `04c5a07` |
| In-place scaling / nonlinear-only tape | `48c9cda`, `710b225`, `81254c6` |
| Worker wakeup | `c88a8d0` |
| Convergence and history | `0f3b0b4`, `d0203b5` |
| `predict` / `jacobian` / compiled jobs | `0f3b0b4`, `42ecd87` |
| Special functions | `cfeee78`, `0f3b0b4` |
| Bounds | `3d34c92` |
| Multi-start | `0477767` |
| Priors | `42ecd87` |
| Diagnostics | `9785460`, `0f4b5d9` |
| Profile | `b40f92d` |

Full detail, including target LoC budgets and exact file lists, is in plan §8.4.

## 8. Guardrails

- Never compare `HEAD` with itself: PRs use `pull_request.base.sha`; pushes to `dev-2-0`/`dev` use `github.event.before`; feature branches use the merge-base.
- Never accept an aggregate score that hides a lost case: report per-case changes and fail on any solved-to-unsolved transition.
- Never let the benchmark call `FitResult.success` "solved".
- Never add a dependency, build script, or native code to the root crate.
- Never stack a new solver path on an old one without deleting the loser.
- Never mix a directory move with numerical changes in the same commit.
- Never publish from `dev-2-0`.
- Never fold a failed router speed change into #60; park it and let #60 use the smallest local conditional.
- Never make history mandatory again: it is opt-in, and `status` stays authoritative.
- Never run Tier 3 on unfinished staging; freeze the exact candidate SHA first.
- Unit tests inside `#[cfg(test)]` do not count against LoC budgets; do not delete tests to hit a budget.

## 9. Ethos

Stockfish development treats complexity as a liability: every line must earn its place in measurable strength, simplifications that lose nothing are celebrated, and the test harness — not opinion — decides what merges. We are adopting that ethos directly:

- **Evidence over intuition.** A PR is a hypothesis; the gate is the experiment.
- **Small, isolated diffs.** One change, one measurable claim, one reviewable commit.
- **Deleting code is progress.** A simplification that holds speed and quality passes.
- **No free complexity.** A feature pays for itself with zero overhead when unused and a tight LoC budget.
- **The release is cumulative proof.** Individually gated changes still face one final full sweep against v0.1.3.

## 10. Current execution order

1. Read `docs/plans/DECISIONS_0_2_0.md` and this handover.
2. Land #57 telemetry with opt-in history and a zero-overhead default path.
3. Land the router and pure-linear path as a standalone speed change; park it if the
   gate fails.
4. Land #60 bounds separately.
5. Land #61 `diagnose` and #62 `profile` with the agreed reduced scope.
6. Complete staging sign-off, including the targeted quality reproducers.
7. Run Tier 3 on the exact frozen release candidate against v0.1.3.
