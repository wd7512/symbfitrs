# Branches and releases

Feature PRs target `dev`. The `main` branch advances to the tested release commit
when the Release dev to main workflow promotes it. Add a line under
`## Unreleased` in [CHANGELOG.md](../CHANGELOG.md) for each package change.

## Release X.Y.Z

1. On a branch from `dev`, set `version = "X.Y.Z"` in `rust/Cargo.toml` and run
   `cargo update --workspace --manifest-path rust/Cargo.toml`. Rename the changelog's
   `## Unreleased` section to `## X.Y.Z (YYYY-MM-DD)`, add a fresh Unreleased
   section, and merge the version change into `dev`.
2. When `dev` is ready to ship, open **Actions → Release dev to main → Run workflow**
   and select `dev`. Its release commit must descend from `main`. The workflow
   pins both commits, validates the version and changelog, and builds the wheels
   and source distribution. Leave the optional speedup input blank for a normal release.
3. Python and Rust CI run on the pinned candidate. The full suite tests the two versions on the same cases. After all jobs pass,
   the workflow checks that the branch tips still match, fast-forwards `main`
   and creates `vX.Y.Z` in one Git push. It then publishes the built artifacts to
   PyPI and creates the GitHub release from the changelog section.

The workflow token needs permission to fast-forward `main` and create the
release tag under the repository's branch and tag rules. The PyPI trusted publisher
uses `release.yml` and the `pypi` environment, which should allow only the `dev` branch. Restricting it to `dev` also blocks
historical versions of the workflow that publish on tag pushes.
If publishing fails after promotion, rerun the failed job in the same Actions run
to reuse the pinned, tested artifacts.

## Benchmark policy

The [release manifest](../bench/configs/release.toml) declares datasets, cases,
budgets, thread counts, repeats, numerical tolerances and the routine speed floor.
To add a throughput suite, add its experiment TOML and an entry in the release
manifest. To extend a gate tier, update its registered suites or fixtures.
Each job runs both versions with the candidate harness in isolated environments
and verifies case identities. The x86-64 Linux wheel under test is an artifact of
the same run that publishes it.

A new numerical failure or a settled fit whose loss worsens beyond tolerance fails
the release. Deadline-limited fits compare the achieved loss within the wall-clock budget.
The manifest allows a 5% clock margin by default, so the candidate has to match
loss that the baseline achieved by 95% of the budget. A separate 5% loss
tolerance applies to this comparison. Time-sensitive regressions, including missed checkpoints, block release
when they recur in a majority of paired repetitions. Routine releases require
paired timing evidence against the configured slowdown floor, which defaults to
0.95×. An explicit speedup target also requires the measured ratio to meet the
requested target. An inconclusive speed decision blocks promotion.
