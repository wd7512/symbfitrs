# Instructions for AI agents

Read and follow [CONTRIBUTING.md](CONTRIBUTING.md). Also:

- Gates are a hard stop. Never merge past a failed one or work around it.
- After a failed or unclear gate, don't rerun or resubmit the same build. Find the cause and try a
  different idea, or stop and write up what you tried.
- No gaming benchmarks: never change what is measured to make a result pass.
- Changes to a gate (`bench/`, `.github/`, thresholds, checks) go to the owner. Never auto-merge them.
- Fitting is always routed automatically: no optional fitting features and no dead code.
- Prefer simplicity over verbosity in every file.
- Keep PRs #295 and #298 open as references.
