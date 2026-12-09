# How to Set Up a PR

1. Branch off `dev` in a clean worktree and keep your diff within the issue's Target LoC Budget.
2. Run `uv run gate` and `uv run check` locally; every static, layout, and test check must exit 0.
3. Push your branch to trigger the **Tier 1 (<10s)** quick check against the merge-base.
4. Open a PR into `dev`; the **Tier 2 (~2m)** paired A/B gate must show no quality regressions and meet the speed/accuracy bar.

Set a line in the PR description to `Gate: speed`, `Gate: accuracy`, `Gate: simplify`, or
`Gate: feature`. For a change aimed at Rust compute or batch overhead, use
`Gate: speed rust_ms` or `Gate: speed batch_ms`. Add `Reproducer: reproducer/<name>` for every
targeted accuracy case. The gate defaults to feature mode.

Every threshold lives in `bench/tiers/policy.toml`; change one only together with its
recorded decision. The general rules (one idea per PR, failed tests are final) are in
[`CONTRIBUTING.md`](../../CONTRIBUTING.md).

Why each threshold has its value, with the hosted A/A runs behind it:
[`docs/calibration/tier-gate-0-2.md`](../calibration/tier-gate-0-2.md).

For feature and simplification checks, byte-identical installed package code
establishes timing equivalence. Speed and accuracy claims require distinct installed code.

All three tiers block on the same per-case regression rules and score the paired fit
records after measurement. A case blocks when the candidate loses something the
baseline had: a solved case, the baseline's loss target, a minimum-norm reference, or a
fit without solver failure; the total solved count must not fall. Loss, deadline loss,
parameter error and non-finite counts are reported as drift in both directions and do
not block, because any trajectory change moves them, including on cases neither build
solves (`DECISIONS_0_2_0.md` §12). A Tier 2 pass covers its sample. Tier 3 covers the full
workload. The JSON report records why a check did not apply and identifies rounds
with missing required evidence. Target reach uses the first recorded improvement
at or below the loss target, or the final result if the build has no usable history.
Every tier collects telemetry exposed by the same installed fit entry points.
If the baseline exposes a non-finite evaluation count, missing candidate counts
block the comparison. Fit history and telemetry are tracked separately in issue #57.
