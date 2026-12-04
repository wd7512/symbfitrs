# How to Do a Release

1. Bump the version in root `Cargo.toml`, update `Cargo.lock` and `CHANGELOG.md`, and merge into `dev`.
2. Open a `Release vX.Y.Z` PR from `dev` into `main` and manually trigger the **Tier 3 (`G2`)** full release benchmark workflow.
3. Once Tier 3 and CI pass on the exact release SHA, merge into `main` with a merge commit.
4. Tag `vX.Y.Z` on `main` and push the tag to publish PyPI wheels and the GitHub release, then fast-forward `dev` to `main`.
