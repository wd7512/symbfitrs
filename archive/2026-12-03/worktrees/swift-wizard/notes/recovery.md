# Recovery state

- Primary worktree: `/Users/ky23812/.local/share/opencode/worktree/c7f661/swift-wizard`
- Branch: `Kimi-dev`
- Base: `origin/dev` / `1d4543976470d7cd8013ffb908402638388845f6`
- Session wrap head: `d310c7f` on `Kimi-dev`, 23 commits ahead of `origin/dev`; not pushed. Final validation: **46 Rust tests** both feature sets, **266 Python passed/15 skipped**, Ruff clean. Working tree only has intentional untracked `.kimi/` state.
- Initial source status: clean; process state lives under `.kimi/` and is not intended for upstream commits.
- Do not modify `main` or the user's `/Users/ky23812/Repos/symbfitrs` worktree.
- Current phase: session wrapped. E2 clock reuse and E3 LM-step scratch were rejected after controlled A/B. E6a differentiation memo and the queue PID-race fix are merged; E4 prior scratch, thin-LTO profile and LM-floor regression tests remain isolated and unmerged.
- Integrated experiment branches: pr41-runtime, pr42-validation, special-robustness, varpro-scratch, eb-posterior, build-slim, adversarial-linear, light-dev-install and wrap-doc. Agent diffs were reviewed, committed by the orchestrator and merged with `--no-ff`.
- Active worktrees: `kimi-prior-scratch` (E4 ready for EB A/B), `kimi-diff-array-memo` (E6a implementation/test), `kimi-queue-pid-race` (worker/child PID fix), `kimi-thin-release` (ready for build/runtime A/B), and `kimi-lm-floor-regression` (test-only).
- Rejected unmerged worktrees: `kimi-clock-reuse` and `kimi-lm-step-scratch`; preserve them for experiment evidence, do not merge.
- Resume by reading `.kimi/backlog.md` and `.kimi/experiments.md`, then `git status --short --branch`.
