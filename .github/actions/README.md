# Vendored GitHub Actions

These five actions are vendored copies of their upstream repos at exact pinned
SHAs, referenced by the workflows as `./.github/actions/<name>`. Local actions
are read from the checked-out repo, so no workflow job downloads action
tarballs from `codeload.github.com` at run time. That matters: every gate job
otherwise re-downloads the same actions on a fresh runner, and a single
HTTP 429 during setup fails the whole run before any measurement happens
(#216: PR #215's gate died in the `ledger` job, and `gate verdict` then
reported "STC not run, LTC not run").

| Directory | Upstream | SHA | Version tag in workflows |
|---|---|---|---|
| `checkout/` | `actions/checkout` | `11d5960a326750d5838078e36cf38b85af677262` | v4.4.0 |
| `download-artifact/` | `actions/download-artifact` | `d3f86a106a0bac45b974a628896c90dbdf5c8093` | v4.3.0 |
| `upload-artifact/` | `actions/upload-artifact` | `ea165f8d65b6e75b540449e92b4886f43607fa02` | v4.6.2 |
| `setup-uv/` | `astral-sh/setup-uv` | `d0cc045d04ccac9d8b7881df0226f9e82c39688e` | v6.8.0 |
| `rust-toolchain/` | `dtolnay/rust-toolchain` | `e3de266d830a87de7ef0d2a8fd0427848d6e58f1` | stable |

Each copy is byte-faithful to its upstream tarball at that SHA — do not edit
vendored code. To verify a copy, download the same tarball (`gh api
repos/<owner>/<repo>/tarball/<sha>`, or the codeload URL), unpack it, and
`diff -qr` it against the directory here; the diff must be empty.

The root `.gitignore` has a blanket `dist/` rule (Python packaging); the
`dist/` directories these JS actions execute from are un-ignored under
`.github/actions/` — do not remove that exception, or the actions will not
be present in the repo at all.

## Refreshing a vendored action

1. Download the new tarball for the desired upstream SHA:
   `gh api repos/<owner>/<repo>/tarball/<new-sha> > /tmp/<name>.tgz`
   (the authenticated API path avoids codeload rate limits).
2. Unpack it, replace `.github/actions/<name>/` wholesale with the new tree.
3. `diff -qr` the replaced directory against the unpacked tarball — empty.
4. Update the table above (SHA and version tag) and the workflow comments
   (`# vX.Y.Z` after each `uses:`), in the same commit.
5. Review the diff against upstream before merging: vendored bumps are
   owner-lane changes, like any workflow change.

## Not vendored

`PyO3/maturin-action`, `pypa/gh-action-pypi-publish`, and
`rust-lang/crates-io-auth-action` stay referenced by SHA from upstream.
They are release-only and low-frequency, so a rate limit there cannot kill a
PR gate; vendoring them would add size for no gate benefit. `actions/cache`
(the benchmark-data cache) likewise stays upstream — it caches data, not
actions.
