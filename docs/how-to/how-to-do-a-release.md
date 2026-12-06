# How to Do a Release

1. Land all Phase B work and the required Phase C surface in `dev-2-0`: #57 convergence and
   opt-in fit telemetry, #60 bounds, #61 diagnostics, and #62 profile. Record the final
   status of every API change in `CHANGELOG.md`. History is opt-in in v0.2.0; the default
   path records none.
2. Complete staging sign-off before Tier 3: `static`, Tier 1 and Tier 2 pass on the exact
   staging HEAD, production lines are at most 3,000, and the known-regression reproducers
   pass. Then bump the version in root `Cargo.toml`, update `Cargo.lock` and `CHANGELOG.md`,
   and merge the version PR into staging. Wait for **static** and **Paired tier2** on that
   integration push.
3. Dispatch **Wheels and release** from `dev-2-0` with `operation=report` and the full
   frozen candidate SHA to obtain the Tier 3 comparison without promotion. Do not run this
   on unfinished staging. The runner uses the installed v0.1.3 PyPI wheel and the
   candidate's release wheel on the same machine.
4. Dispatch the same workflow with `operation=promote` and the full candidate SHA. Tier 3
   verifies the exact SHA, staging ref, and v0.1.3 baseline. It requires no quality
   regressions, timing no slower than v0.1.3 (95% lower bound ≥ 1.00 on wall, Rust and
   batch time), at most 3,000 production lines (about 6% fewer
   than v0.1.3), and a wheel at least 10% smaller. On success the workflow advances `main`
   and creates the tag in one fast-forward push.
5. The verified tag starts PyPI and crates.io publication. The publishing workflow verifies
   the completed promotion run and its Tier 3 artifact before uploading. After both registries
   succeed it creates the GitHub release, fast-forwards `dev`, and removes `dev-2-0`.

For the first crates.io release, put a short-lived `publish-new` token in the GitHub
Actions `crates-io` environment as `CRATES_IO_INITIAL_TOKEN`. Allow the staging branch and
release tag in that environment. The promotion job checks for the secret before advancing
`main`. After the first upload, revoke the initial token and configure crates.io trusted
publishing for `wd7512/symbfitrs`, workflow `release.yml`, environment `crates-io`.
[crates.io trusted publishing](https://blog.rust-lang.org/2025/07/11/crates-io-development-update-2025-07/).

If registry publication is interrupted, rerun the tag's **Wheels and release** publish
operation with the same candidate SHA and successful promotion run ID. Unfinished
uploads resume using the original wheel and source artifacts.
