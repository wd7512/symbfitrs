# How to Do a Release

Releases go from `dev` to `main`. The baseline is always the previous release: the newest
`v*` tag below the version in `Cargo.toml` (`python .github/version.py --previous`).

1. Merge the release's PRs into `dev`. Each must pass `static`, Paired Tier 1 and Tier 2.
   A patch release (0.x.y → 0.x.y+1) must not break the Python API or the crate-root Rust
   API.
2. Bump the version in root `Cargo.toml`, run `cargo update --workspace`, and turn the
   `CHANGELOG.md` Unreleased section into `## X.Y.Z (YYYY-MM-DD)`. Merge that PR into `dev`
   and wait for **static** and **Paired tier2** on the push to `dev`.
3. Dispatch **Wheels and release** from `dev` with `operation=report` and the full `dev`
   SHA. This gives the Tier 3 comparison against the previous release's PyPI wheel on the
   same runner, without promoting.
4. Dispatch the same workflow with `operation=promote` and the same SHA. Tier 3 requires
   no quality regressions and timing no slower than the previous release (95% lower bound
   ≥ 1.00 on wall, Rust and batch time). Production lines and wheel size are reported but
   not gated (DECISIONS_0_2_0.md §14). On success the workflow advances `main` and creates
   the tag in one fast-forward push.
5. The tag starts PyPI and crates.io publication (crates.io through trusted publishing;
   check it any time with `operation=crates-auth`). The publish run verifies the promotion
   run and its Tier 3 artifact before uploading. After both registries succeed it creates
   the GitHub release and fast-forwards `dev` to the release.

If registry publication is interrupted, rerun the tag's **Wheels and release** publish
operation with the same candidate SHA and successful promotion run ID. Unfinished
uploads resume using the original wheel and source artifacts.
