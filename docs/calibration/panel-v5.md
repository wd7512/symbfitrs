# Panel v5: piecewise frontier addition (#264)

Panel v5 widens the frontier only. The timed panel, its STC subset and the
repeat counts are retained verbatim from v4 (digests unchanged); twelve
deterministic synthetic cases using ordered comparisons, `where` and `clip`
join the frontier, so a build that adds the syntax (#265) earns accuracy
credit (S) for solving them. No gate threshold changes are proposed.

## What changed and why

- `bench/gate/workload.py`: `_piecewise_cases()` — four asymmetric
  double-width Gaussians (`where(wrap(x-c)>=0, wr, wl)`, widths starting
  equal), four segmented linears (`where(x>=0.4, ...)`) and four clipped
  exponentials (`clip(x,0,1)`), each noiseless with known truth, sizes
  64–512. A dedicated seed keeps the v4 rows byte-identical;
  `build_compact_v5_workload()` is the v4 rows plus these twelve, pinned by
  `COMPACT_V5_SHA256`. The v4 builder and pin stay intact for history.
- `bench/gate/worker.py`: a case whose expression does not compile now
  records as unsolved (`status: failure`, no loss) instead of aborting the
  whole quality run. Builds predating the syntax cannot compile the new
  cases at all; without this they could never be scored.
- `bench/gate/panel.py`: the active panel is `panel-v5.json`, built from the
  pinned v4 file by `with_piecewise_frontier` (the builder checks the
  evidence below entry by entry). `select()`/v4 selection code is retained
  for history and unit tests.

## Counts (per stratum)

| Set | v4 | v5 |
| --- | ---: | ---: |
| Panel (LTC timed) | 1016 | 1016 (digest unchanged) |
| STC timed | 117 | 117 (digest unchanged) |
| Frontier (LTC) | 227 | 239 (+4 asym_gaussian, +4 segmented_linear, +4 clipped_exp) |
| Frontier (STC) | 23 | 24 |
| Workload rows | 3343 | 3355 |

Frontier cases are quality-scored, never timed, and the timed sets are
unchanged, so the panel did not change materially in the sense of
`how-to-change-the-panel.md` step 4: no recalibration, thresholds frozen.

## Evidence

`docs/calibration/piecewise-panel-v5-evidence.json`: three quality runs
(deadline multiplier 20) per build over the twelve cases, local arm64 —
candidate #265@070b50c solves all twelve in every run (worst fit 0.123 ms
against the 6.25 ms comfort bound, worst parameter error ~1e-12); base
(pypi 0.3.4) records a compile failure for all twelve in every run. Release
evidence cannot qualify these cases under `select()` (no finished record
exists), so — like the weighted reproducer in v3/#191 — they are admitted
by explicit addition on corrected-build evidence only, with the v4
membership otherwise untouched. No fresh full-workload evidence was taken,
so no membership churn from timing noise is possible.

## Sequence

This PR is judged on panel v4 (the gate runs from the base commit). Once
merged, v5 is the active panel for later PRs; #265 is then rebased onto the
new `dev` and its gate line changed to `Gate: accuracy`, where the base
build fails the twelve frontier cases and the candidate solves them.
