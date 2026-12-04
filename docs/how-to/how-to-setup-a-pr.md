# How to Set Up a PR

1. Branch off `dev-2-0` (or `dev`) in a clean worktree and keep your diff within the issue's Target LoC Budget.
2. Run `uv run gate` and `uv run check` locally; every static, layout, and test check must exit 0.
3. Push your branch to trigger the **Tier 1 (<10s)** quick check against the merge-base.
4. Open a PR into `dev-2-0` (or `dev`); the **Tier 2 (~2m)** paired A/B gate must show no quality regressions and meet the speed/accuracy bar.
