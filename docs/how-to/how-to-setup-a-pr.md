# How to Set Up a PR

1. Branch off `dev-2-0` (or `dev`) in a clean worktree and keep your diff within the issue's Target LoC Budget.
2. Run `uv run gate` and `uv run check` locally; every static, layout, and test check must exit 0.
3. Push your branch to trigger the **Tier 1 (<10s)** quick check against the merge-base.
4. Open a PR into `dev-2-0` (or `dev`); the **Tier 2 (~2m)** paired A/B gate must show no quality regressions and meet the speed/accuracy bar.

Set a line in the PR description to `Gate: speed`, `Gate: accuracy`, `Gate: simplify`, or
`Gate: feature`. For a change aimed at Rust compute or batch overhead, use
`Gate: speed rust_ms` or `Gate: speed batch_ms`. Add `Reproducer: reproducer/<name>` for every
targeted accuracy case. The gate defaults to feature mode.

The artifact records the input commit SHAs, a hash of the workload, all per-case results,
and the paired timing bounds. Tier 1's speed finding is advisory during A/A calibration.
Tier 2 runs on staging integration pushes as well so a release candidate has evidence on
its exact SHA. Its helical valley case uses the principal-angle expression in the stripped
grammar. Tier 3 uses the suite's original `atan2` expression.
