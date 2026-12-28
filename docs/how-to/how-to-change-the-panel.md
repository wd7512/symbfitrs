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

## Area cases

`bench/gate/areas.py` generates them, so there is no evidence file: edit `CASES`, check that
each case solves, keep at least 13 to an area, and re-pin `SHA256` to `workload.canonical` of
the built rows.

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

## Panel v4: consolidated empirical upgrade

Panel v4 widens the workload with the five empirical suites (soil retention,
E. coli growth, XPS spectra, Hansen PSTR investment, measured impedance
physics) as **one consolidated upgrade**: all five are integrated and measured
before any activation, rather than recalibrating per suite. The steps above
still govern; this section records what v4 adds. The [calibration record](../calibration/panel-v4.md) includes the
comparison with v3 and the evidence needed for owner approval.

### Principles (owner decisions for v4)

- **Fresh evidence decides membership.** Re-derive panel/frontier from new
  evidence runs on the proposed workload (step 2), not by editing v3 lists.
  Explicit regression reproducers are always retained.
- **Diversity and runtime over case count.** Allocations are starting points,
  not quotas. Tune per-stratum caps (`panel.select(caps=...)`) so measured
  STC, LTC and pre-release runtimes stay within ~5% of v3 while keeping
  numerical coverage broad. Cheap synthetic volume is kept where the runtime
  budget allows.
- **Measure, don't predict, the finalists.** Evidence-based pass-time
  estimates are for screening neighbouring allocations only. The chosen
  candidate is measured with A/A batches (below) on the calibrated runner
  (`ubuntu-26.04`, paired builds) in the same window as a v3 baseline.
- **Thresholds stay frozen** unless the A/A spread moves the σ floors, and
  then only with the owner's sign-off (step 4).
- **STC stays a representative subset of LTC:** at least one timed case per
  LTC stratum, roughly proportional per group, with two recorded exceptions
  in v4 — all reproducers are forced into STC (`stc_all`), and empirical
  suites with many small strata take their STC subset suite-globally
  (`stc_suite_global`) instead of one-per-stratum inflation.

### Promotion completeness

Each suite climbs the ladder in
[How to Add a Benchmark](how-to-add-a-benchmark.md) (fixtures+smoke → charts
→ gate workload) before its cases are eligible for panel evidence. For v4 all
five suites must reach gate eligibility before the panel is finalised:

- Soil, E. coli, XPS: bundled verified fixtures restored by `bench.prepare`.
- Impedance physics: in-tree fixtures (CC BY 4.0); fixed-time problems carry
  exact weighted-OLS `given` references, free-time/RLC problems are
  `best_found` competitive cases.
- PSTR: **fetched-only**. The archive states no licence, so nothing is
  bundled or redistributed; jobs fetch the SHA-256-pinned archive in-job
  (`bench.fetch_pstr`, fail-closed) and convert locally. PR gate, pre-release, smoke and chart
  workflows therefore need that fetch step, and public distribution of the
  suite stays blocked until written permission is obtained (see
  `bench/PSTR.md`). Its nonlinear problems enter the panel only if they pass
  the normal eligibility rules — failing that, they remain in the standard
  benchmark and the pre-release workload without being forced into the
  timed panel.

### Deterministic case construction (new requirement)

Anything a loader *computes* that enters a pinned case — starts, reference
losses, transformed design data — must be platform-deterministic. BLAS
`matmul`/`lstsq`/`dot` last digits differ between CPU kernels and can flip
the six-significant-digit canonical rounding (`workload.canonical`), making
the workload digest runner-dependent. Use the helpers in
`bench/suites/_det.py` (`ols`, `loss`: `math.fsum` accumulation plus
fixed-order elimination) and `fsum`-based transforms for such quantities, as
the PSTR and impedance loaders now do. Verify a new computed suite by
building the workload on at least two different runner CPUs and comparing
digests before recording evidence.

**Evidence runs must span runner CPUs.** `repeats` target a fixed measurement
duration from the *slowest* evidence time; a single fast runner calibrates
them too hot and pass times inflate ~1.4× on slower runner types (measured
in the panel-v4 A/A round 1). Run the evidence runs as separate jobs on
separate runners and combine them, as panel v2 did.

### Measurement protocol for the candidate

1. **Evidence (screening):** 3 runs of the last release wheel on
   `ubuntu-26.04` over both the v3 compact and v4 candidate workloads in the
   same window (step 2). Simulate allocations from it (`panel.select` with
   candidate `caps`/`stc_all`/`stc_suite_global`); report predicted pass
   seconds calibrated against the same-window v3 baseline.
2. **A/A batches (decisive):** identical builds (base = candidate SHA), at
   least 10 runs per stage run to the pass caps (STC 30, LTC 16), for both
   the v3 baseline and the v4 candidate. Record per job: quality seconds,
   timing seconds, per-pass log-ratios, CPU, panel digest, solved count,
   bench signature (the `docs/calibration/panel-v2-aa.json` schema).
3. **Pre-release comparison:** run the pre-release evidence path for both
   panels and compare total time (timing passes + full-workload sign test),
   since the v4 pool is larger than v3's.
4. **Analysis:** within-job SD vs the σ floors in `bench/gate/policy.toml`;
   SPRT replay at the existing design plus ±1% shifted replay; bench-signature
   uniqueness per stage; S identity across sides; median pass/quality times
   v4 vs v3 per stage.

### Activation review

Use the [recorded panel and evidence](../calibration/panel-v4.md) to check
resolved digests, per-stratum counts and paired runtime changes. Compare
the standard gate with the paired experiment and inspect individual
incorrect or inconclusive outcomes. A reviewer should be able to regenerate
the panel file byte for byte, including its source metadata. Keep the
published gate thresholds unless the owner approves a separate change.
Defer the full chart sweep to release preparation.

- [x] Confirm all five empirical suites appear in LTC and STC.
- [x] Reproduce resolved pins on multiple CPUs and regenerate from six evidence files.
- [x] Record caps and compare v3 and v4 coverage by stratum.
- [x] Verify the pre-release gate against the published 0.3.2 wheel.
- [x] Owner review of timing, spread and replay sensitivity. Activation is conditional on passing required checks and the final setup comparison.
