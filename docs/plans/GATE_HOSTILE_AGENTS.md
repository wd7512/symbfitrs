# Gate v2 against hostile agents

Status: phase 1 is merged (#196), and auto-merge is on (#195). The owner has decided the
settings below (2026-12-11). Phase 2 item 1 (build fingerprinting) is done in #210;
the rest of phase 2 is a proposal.

Auto-merge (#195) lets an agent's PR reach `dev` with nobody reading it. This plan covers a
hostile agent: one that has been prompt-injected, compromised or misaligned, and tries to
land code it shouldn't, or to make the gate lie.

## What a hostile PR can do today

| # | Attack | Why it works | Fixed by |
|---|---|---|---|
| 1 | Merge directly, or skip the rules | Agents act as the owner's account, an admin. The `dev` ruleset lets admins bypass it (`current_user_can_bypass: pull_requests_only`). | Accepted (owner setting 1) |
| 2 | Fake the required checks | On `pull_request`, GitHub runs the workflow YAML from the PR. A same-repo PR can rewrite `ci.yml` so that jobs named `static` and `gate verdict` simply pass, and can ask for a write token. | Owner setting 3 narrows it; phase 2 item 4 |
| 3 | Write to the ledger | `gate-ledger` is unprotected, and a PR's YAML can request `contents: write`. | Owner setting 4 (done); #193 removes write from jobs that run PR code |
| 4 | Make the gate lie | The PR's own build runs the worker, and the worker reports its own loss, status, timings and `runtime_sha256`. It can claim to be identical to base and skip timing. | Phase 2 |
| 5 | Pass legitimately with hostile code | The gate measures speed and solved counts, not intent. A backdoor that fits well and runs fast passes. | **This PR** |
| 6 | Read secrets or poison caches | PR code runs on the runner. Same-repo PRs, which agents use, get more than fork PRs. | Phase 2 item 4 |

Rows 1 and 2 matter most. Agents share the owner's admin account by the owner's decision,
so an agent can still bypass the ruleset: the rulesets guard against mistakes, not against a
hostile agent. Phase 1 and the agents' own rules (never merge without the owner, stay inside
the auto-merge paths) carry the rest.

## Phase 1: read the diff before auto-merge (#196)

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

Decided by the owner on 2026-12-11.

1. **Accounts: agents stay on the owner's account.** No separate agent identity, no forks,
   and the admin bypass stays. If a separate account is ever added, it gets Write access
   and works from in-repo branches, not forks, because #193 skips the ledger for fork PRs.
2. **Bypass:** unchanged, as part of setting 1.
3. **Done: `dev` requires branches to be up to date before merging.** Each gate ran against
   the `dev` it merges into. `static` and `gate verdict` are bound to GitHub Actions
   (integration 15368).
4. **Done: `gate-ledger` history cannot be rewritten.** Ruleset 29270138 forbids
   deletion and force-push, so past entries stay reachable. That does not stop an
   ordinary commit from editing earlier lines: entries stay unmodified by the gate's
   own behaviour (`bench/gate/ledger.py` only ever appends), not by the ruleset.
5. **Fork approval:** not needed while there are no fork PRs.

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

Done: #193 (permissions and ledger split), #196 (phase 1), owner settings 3–4, then #195
(auto-merge on). Phase 2 is next.
