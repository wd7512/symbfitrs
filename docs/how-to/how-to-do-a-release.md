# How to Do a Release

Releases go from `dev` to `main`. The baseline is always the previous release: the newest
`v*` tag below the version in `Cargo.toml` (`python .github/version.py --previous`).

1. Merge the release's PRs into `dev`. Each passes gate v2 (STC and LTC) in its mode.
   A patch release (0.x.y → 0.x.y+1) must not break the Python API or the crate-root Rust
   API.
2. Bump the version in root `Cargo.toml`, run `cargo update --workspace`, and turn the
   `CHANGELOG.md` Unreleased section into `## X.Y.Z (YYYY-MM-DD)`. Merge that PR into `dev`
   and wait for **static** on the push to `dev`.
3. Dispatch **Wheels and release** from `dev` with `operation=report` and the full `dev`
   SHA. This runs gate v2's pre-release evidence against the previous release's PyPI wheel
   on one runner, without promoting (PLAN_0_3_0.md §6.9):
   - the panel quality run (S, and any lost panel case blocks);
   - 14 fixed LTC timing passes, M with its 95% interval (clearly slower blocks: the upper
     end below 1 − δ);
   - the full workload at normal budgets, with a one-sided sign test on lost against gained
     cases (blocks at p below 0.05; per-stratum tests are reported only);
   - batch throughput, reported only.
   The owner reads the report. A measured slowdown is a blocker unless the owner records an
   exception in the plan's decisions file.
4. Open a PR from `dev` into `main` titled `Release X.Y.Z`, and wait for its **release**
   and **static** checks. Don't merge it by hand. `main` only accepts changes through a PR,
   so GitHub accepts the promote's push only while it's the head of an open PR into `main`
   that has passed those checks. The push then marks the PR merged. Nothing may merge into
   `dev` until the release finishes, or the PR's head moves.
5. Dispatch the same workflow with `operation=promote` and the same SHA. It checks that the
   SHA's push CI run passed **static**, repeats the pre-release evidence, and on success
   advances `main` and creates the tag in one fast-forward push.
6. The tag starts PyPI and crates.io publication (crates.io through trusted publishing;
   check it any time with `operation=crates-auth`). The publish run verifies the promotion
   run and its pre-release evidence artifact before uploading. After both registries
   succeed it creates the GitHub release. A release from `dev` is already on `dev`;
   for a release made elsewhere, the run warns and the owner merges `main` into `dev` by PR.

If registry publication is interrupted, rerun the tag's **Wheels and release** publish
operation with the same candidate SHA and successful promotion run ID. Unfinished
uploads resume using the original wheel and source artifacts.

## After publication

When the new release's benchmark charts are available, use the same artifact to
[refresh the competitive map](../competitive/methodology.md#updating-the-map).
Check that the application table still reflects the published suites and review
the guide's examples against the new solve rates and timings.
