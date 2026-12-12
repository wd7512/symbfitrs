# How to Change the Panel

The panel is the gate's benchmark: the cases every change must keep solving and the cases
it is timed on. It changes only as a new version (`panel-v3`, `panel-v4`, …) that the owner
approves. Never edit a published panel in place: its digests are pinned, and the gate fails
loudly if they move.

Reasons to make a new version:

- **Widening:** new kinds of equations added to the workload.
- **Ratcheting:** frontier cases that a release now solves comfortably move into the panel,
  so the improvement can't be lost again.
- **Repair:** a case turns out to depend on the machine rather than the code.

## Membership rules

These are the rules [panel v2](../calibration/panel-v2.md) used (`bench/gate/panel.py`, DECISIONS_0_3_0.md §5.1). Keep
them unless the owner decides otherwise, and record any change in the version's decision
note.

- **Panel:** cases the last release solves in every evidence run, using at most 25% of the
  case's budget (`COMFORT`). Real benchmark groups (`WHOLE_GROUPS`) are kept whole. Other
  strata keep at most 64 cases (`STRATUM_CAP`).
- **STC subset:** every 10th panel case of each stratum, with at least one per stratum.
- **Frontier:** cases the last release never solves but that still finish within 25% of the
  budget, so their outcome depends on the code. Solving one earns accuracy credit (S).

## Steps

1. **Add new cases to the workload** (`bench/gate/workload.py`) if you're widening, and
   pin the new workload separately. Keep the active panel builder and its pin
   (`COMPACT_SHA256` for v2) intact in this first PR. Preserve `WORKLOAD_SHA256` for v1.
2. **Record evidence from the last release's wheel** on a hosted runner. Use the
   proposed workload in the evidence command and the same runner image as the gate.
   `python -m bench.gate.panel evidence --python <release venv python> --runs 3 --out ev-N.json`.
3. **Build the new version:** switch the panel builder to the new workload, update the
   output version and point `PANEL_FILE` at `panel-vN.json`. Run
   `python -m bench.gate.panel build ev-*.json --source <release version>`, and pin the new
   `PANEL_SHA256`, `STC_SHA256`, `FRONTIER_SHA256` and `PANEL_FILE_SHA256`.
4. **Recalibrate if the panel changed materially**, meaning many more cases or a different
   mix of slow cases. Run the A/A calibration batch (docs/calibration/gate-v2.md):
   identical builds, at least 10 runs on each of STC and LTC. If the measured spread moves
   the σ floors or pass limits, update `bench/gate/policy.toml` in the same PR. Threshold
   values change only with the owner's sign-off.
5. **Open one PR** with the new panel files, the pins, any policy change, and a short
   decision note in that version's plan or decisions file: what changed and why, and case
   counts per stratum before and after. It touches `bench/`, so it routes to the owner.
6. **The owner reviews and merges.** The gate can't judge this PR. On a PR, the gate runs
   from the base commit, so this PR is measured on the old panel. The new panel takes effect
   for PRs opened or updated after the merge.

## What changes when the panel does

- **M and S aren't comparable across versions.** Each ledger entry records the panel's
  digest (`panel`), so compare entries only within one version.
- **Failed builds may be tried again.** The ledger rejects a build only for a failure on the
  same panel. A new panel is a new test.
- **The pre-release check uses the new panel for both sides.** It runs base and candidate
  on the current panel, so a release made right after a panel change still compares like
  with like.

## Panel v3 note (#191)

Panel v3 was created in the same PR as the workload change it pins, deviating from the
two-step sequence above for a single-case addition: it retains the v2 membership verbatim
plus one deterministic weighted reproducer (`weighted/linear-cancellation`, added for the
weighted-residual correctness fix). Regenerating the whole membership from fresh evidence
would have churned unrelated strata through machine-dependent timing, so only the new
case's eligibility (solved and within `COMFORT` in 3 worker runs on the corrected build)
and its `repeats` (200, the cap, at a slowest fit of ~0.01 ms) come from evidence; the
provenance is recorded in `source.addition` in `panel-v3.json`. Frontier lists and all
calibrated thresholds are unchanged. As step 6 describes, the gate on the #191 PR itself
runs from the base commit and therefore on panel v2; v3 takes effect after merge.
