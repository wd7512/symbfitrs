# Gate v2 against hostile agents

Status: phase 1 is in this PR. The owner settings and phase 2 are proposals.

Auto-merge (#195) lets an agent's PR reach `dev` with nobody reading it. This plan covers a
hostile agent: one that has been prompt-injected, compromised or misaligned, and tries to
land code it shouldn't, or to make the gate lie.

## What a hostile PR can do today

| # | Attack | Why it works | Fixed by |
|---|---|---|---|
| 1 | Merge directly, or skip the rules | Agents act as the owner's account, an admin. The `dev` ruleset lets admins bypass it (`current_user_can_bypass: pull_requests_only`). | Owner settings 1–2 |
| 2 | Fake the required checks | On `pull_request`, GitHub runs the workflow YAML from the PR. A same-repo PR can rewrite `ci.yml` so that jobs named `static` and `gate verdict` simply pass, and can ask for a write token. | Owner settings 1, 3 |
| 3 | Write to the ledger | `gate-ledger` is unprotected, and a PR's YAML can request `contents: write`. | Owner setting 4; #193 removes write from jobs that run PR code |
| 4 | Make the gate lie | The PR's own build runs the worker, and the worker reports its own loss, status, timings and `runtime_sha256`. It can claim to be identical to base and skip timing. | Phase 2 |
| 5 | Pass legitimately with hostile code | The gate measures speed and solved counts, not intent. A backdoor that fits well and runs fast passes. | **This PR** |
| 6 | Read secrets or poison caches | PR code runs on the runner. Fork PRs get read-only tokens and no secrets; same-repo PRs get more. | Owner setting 1 |

Rows 1 and 2 matter most: while an agent can bypass the ruleset, nothing in CI protects
`dev`. Every other fix assumes the owner settings below are in place.

## Phase 1: read the diff before auto-merge (this PR)

`content_reasons` in `bench/gate/automerge.py` runs in the base checkout, after the path
check. It sends to the owner:

- Rust that does more than compute: `unsafe`, `extern`, `asm!`, `include*!`, `env!`, link
  attributes, `#[path]`, pyo3 outside `src/python.rs`, process, file and socket types, and
  std/core/alloc modules outside `STD_ALLOWED`. Paths are parsed, so `::std::fs`, aliases
  (`use std as s`), nested groups and groups split across lines are caught. Comments are
  scanned too, because stripping them can hide code (`"//"; unsafe {}`).
- Any change to `src/python.rs` or `python/symbfitrs/`, since both run at import.
- New test modules that import beyond `PY_TEST_ALLOWED`, call `eval`, `exec`, `open`,
  `getattr` and the like, reach dangerous dunders, write files, or add pytest hooks. Also any
  non-`test_*` file under `tests/` (such as `conftest.py`).
- A file whose patch GitHub omits (binary or too large).

Calibration: none of the six open code PRs (#186–#191) trips it. Re-adding the whole current
`src/` trips only `src/python.rs` (now owner-only by design) and the doc comment in
`src/solvers/mod.rs` that names `core::solve`.

This is a tripwire, not a proof. It raises the cost of hiding something, and anything it
can't read plainly goes to the owner.

## Owner settings (GitHub, outside the repo)

1. **Give agents their own GitHub identity: no admin, no write, working from forks.** A
   machine user, or a GitHub App with `pull_requests: write` and `contents: read`. Fork PRs
   run with a read-only token and no secrets, which closes rows 2, 3 and 6 for agents.
   #193 already handles fork PRs.
2. **Remove the bypass or narrow it.** Keep admin bypass only for the owner's own account
   once agents no longer share it. Until then, any agent can merge.
3. **Require the required checks from the right app, and require branches to be up to date
   before merging.** `static` and `gate verdict` are already bound to GitHub Actions
   (integration 15368). Up-to-date means each gate ran against the `dev` it merges into.
   Optionally require one approving review for PRs that touch `.github/` or `bench/`
   (CODEOWNERS), so a changed workflow never runs unreviewed.
4. **Protect `gate-ledger`**: no force-push, no deletion. Restrict pushes to the Actions bot
   if the plan allows it.
5. **Turn on "Require approval for all outside collaborators"** for fork workflow runs, so a
   new agent identity's first runs wait for the owner.

## Phase 2: make the gate's numbers trustworthy (later PRs)

Row 4. The fixes, in order of value:

1. **The harness fingerprints the build itself**: it hashes the installed extension module
   from outside the worker, instead of trusting the worker's `runtime_sha256`. A lie about
   identity then can't skip timing. Done in `bench/gate/fingerprint.py`: the harness hashes the
   package before any worker starts and stops if the worker reports a different hash, and
   two builds count as identical only if their whole site directories match too (so a
   `.pth` file or `sitecustomize` can't hide behind an unchanged package; symlink targets'
   contents and `__pycache__` bytecode count, `dist-info` metadata does not, and missing
   env hashes are timed rather than identical). Worker-reported losses and parameters are
   item 2, not covered by fingerprinting.
2. **Base code checks the results.** Workers also return fitted parameters. A worker built
   from base recomputes loss as `mean((w·(predict − y))²)`, plus parameter and rank errors,
   and the solved count uses those numbers. On a mismatch the gate fails.
3. **Timing sanity**: compare the worker's reported timings with wall-clock time measured
   by the harness. Report only at first; any threshold needs a base-vs-base calibration and
   the owner's approval.
4. **A trusted gate**: run the stages from `pull_request_target` with base YAML. Build and
   run PR code as an unprivileged sandbox user, with no token in its environment and no
   shared caches. Only the base-owned harness writes the verdict.

## Order

Merge #193 (permissions and ledger split), then this PR, apply owner settings 1–4, and only
then #195 (auto-merge on).
