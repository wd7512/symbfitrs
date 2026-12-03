# Cleanup archive — 2026-12-03

This branch preserves work that existed only as uncommitted changes in local
worktrees before the repository was reset to `dev` (and `main`) for a large
refactor. It is a preservation snapshot, not a buildable tree: several entries
edit the same files in mutually incompatible ways, so they are stored side by
side rather than merged.

## Layout

For each worktree under `worktrees/<name>/`:

- `status.txt` — exact `git status -sb` at capture time.
- `HEAD.txt` — commit the worktree was based on.
- `diff-unstaged.patch` — `git diff --binary` (HEAD → working tree).
- `diff-staged.patch` — `git diff --cached --binary` (HEAD → index).
- `files/` — full working-tree copy of every tracked file that was modified.
- `index-files/` — exact staged blob (`git show :path`) where something was staged.
- `untracked/` — untracked files, excluding empty directories, build output,
  and the 629 MB Kimi session workspace.
- `notes/` — hand-written markdown notes salvaged from `swift-wizard/.kimi/`.

## Restoring a change

    git switch --detach $(cat worktrees/<name>/HEAD.txt)
    git apply --3way worktrees/<name>/diff-unstaged.patch
    # and/or
    git apply --cached --3way worktrees/<name>/diff-staged.patch

Or simply copy `files/` over a matching checkout.

## Contents

| Worktree | Branch | Base | What was there |
|---|---|---|---|
| `bench-dev` | `HEAD (no branch)` | `1d4543976470` | ?? data; |
| `bench-fix` | `perf/upper-end-slowdowns` | `f650ce534cef` |  M rust/src/solvers/core.rs;?? data; |
| `bench-main` | `HEAD (no branch)` | `c0edad23ed94` | ?? data; |
| `dev-base` | `HEAD (no branch)` | `b5424a377148` |  M rust/Cargo.toml;?? bench/queue_quick.py;?? rust/examples/quickbench.rs; |
| `help_me_plan_this` | `help_me_plan_this` | `962382c55182` |  M .github/workflows/benchmark-sweep.yml; M .github/workflows/release.yml; M bench/gate.py; M bench/jobqueue.py; M bench/release_gate.py; M bench/sprt.py;?? doc |
| `idea-expneg` | `idea-expneg` | `efe3c00006e0` |  M rust/src/expr.rs; M rust/src/tape.rs; |
| `idea-gate8` | `idea/gate8` | `d95d30fd6523` |  M rust/src/linalg.rs; |
| `idea-smax` | `idea/smax` | `37716cc38b70` |  M rust/src/linalg.rs; |
| `merge-normal` | `test/normal-merge` | `6471dc90c4c5` | M  rust/src/linalg.rs;MM rust/src/solvers/varpro.rs; |
| `swift-wizard` | `Kimi-dev` | `d310c7fef100` | ?? .kimi/; |
| `symbfitrs-quick-baseline` | `HEAD (no branch)` | `94af6f79a953` | ?? rust/examples/; |

## Notes

- `merge-normal` was the most substantial: staged `linalg.rs` (+336) and
  `varpro.rs` (−95), plus further unstaged `varpro.rs` edits. Those blob hashes
  existed on no branch at capture time.
- `help_me_plan_this` also carries two commits on its own branch
  (`962382c`, `1a04817`) that were unpushed; the branch has been pushed to
  origin as part of this cleanup.
- `swift-wizard/.kimi/` was Kimi session state. Only `backlog.md`,
  `experiments.md`, and `recovery.md` were kept; the build copies, target
  directories, and A/B JSON were discarded.
- `bench-dev`, `bench-main`, `bench-fix`, `symbfitrs-quick-baseline` contained
  only empty `data/` dirs, a comment-only diff, or a superseded copy of
  `quickbench.rs`.

## Branch inventory

All local branches present at cleanup time were pushed to `origin`. The local
repository now keeps only `dev` and `main`; everything else is recoverable from
`origin/<branch>` or from this archive.

## Unpushed-commit branches captured at cleanup
- `backup-variant2` — 2 commit(s) not previously on any remote
- `baseline/pre-speedup` — 1 commit(s) not previously on any remote
- `experiments/v0-v15` — 1 commit(s) not previously on any remote
- `help_me_plan_this` — 2 commit(s) not previously on any remote
- `idea-fuse` — 1 commit(s) not previously on any remote
- `idea-lazyclock` — 1 commit(s) not previously on any remote
- `idea-target` — 1 commit(s) not previously on any remote
- `idea/alloc2` — 1 commit(s) not previously on any remote
- `idea/alloc3` — 1 commit(s) not previously on any remote
- `idea/clock` — 1 commit(s) not previously on any remote
- `idea/colnorm` — 1 commit(s) not previously on any remote
- `idea/factor` — 2 commit(s) not previously on any remote
- `idea/fjn` — 2 commit(s) not previously on any remote
- `idea/gate8` — 1 commit(s) not previously on any remote
- `idea/gram` — 4 commit(s) not previously on any remote
- `idea/gram2` — 2 commit(s) not previously on any remote
- `idea/gramrow` — 2 commit(s) not previously on any remote
- `idea/inline` — 1 commit(s) not previously on any remote
- `idea/jacscan` — 1 commit(s) not previously on any remote
- `idea/jnorm` — 1 commit(s) not previously on any remote
- `idea/lazytapes` — 1 commit(s) not previously on any remote
- `idea/lm-fusion` — 1 commit(s) not previously on any remote
- `idea/normal-equations` — 1 commit(s) not previously on any remote
- `idea/noscan` — 2 commit(s) not previously on any remote
- `idea/noscan2` — 1 commit(s) not previously on any remote
- `idea/outblock` — 1 commit(s) not previously on any remote
- `idea/refine` — 1 commit(s) not previously on any remote
- `idea/split2` — 1 commit(s) not previously on any remote
- `idea/tapeunsafe` — 1 commit(s) not previously on any remote
- `idea/target2` — 1 commit(s) not previously on any remote
- `idea/tau2` — 1 commit(s) not previously on any remote
- `idea/tau4` — 1 commit(s) not previously on any remote
- `idea/thresh` — 5 commit(s) not previously on any remote
- `idea/varpro` — 2 commit(s) not previously on any remote
- `idea/woodbury` — 1 commit(s) not previously on any remote
- `pr45-release-fixes` — 1 commit(s) not previously on any remote
- `pre-release-history` — 7 commit(s) not previously on any remote
- `test/cnorm` — 1 commit(s) not previously on any remote
- `test/factor-merge` — 1 commit(s) not previously on any remote
- `test/factor2-merge` — 2 commit(s) not previously on any remote
- `test/lm-merge` — 1 commit(s) not previously on any remote
- `test/native` — 1 commit(s) not previously on any remote
- `test/tol` — 1 commit(s) not previously on any remote
- `test/varpro-merge` — 1 commit(s) not previously on any remote
- `test/varpro-safe` — 2 commit(s) not previously on any remote
