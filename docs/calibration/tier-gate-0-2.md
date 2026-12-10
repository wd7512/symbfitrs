# Tier gate calibration (0.2.x)

Why the Tier 1/2 thresholds in `bench/tiers/policy.toml` have the values they do. This is the
record for the paired-tier gate (`DECISIONS_0_2_0.md` §9–§14), which gate v2 replaces in 0.3.0
(`docs/plans/PLAN_0_3_0.md`). Gate v2's calibration will be recorded separately.

The artifact records the input commit SHAs, a hash of the workload, all per-case results,
and the paired timing bounds. The hosted A/A runs compared two installs of commit
`77de4bdd` and finished measurement in 1.05 seconds (Tier 1) and 5.99 seconds (Tier 2).
The greatest one-sided deviations from equal speed were 0.385% and 2.025%, respectively.
The non-regression floors use noise margins of 1.5% and 2.1%. For Tier 1 non-regression
checks, a timing-only miss adds one balanced set of rounds if every metric's confidence
interval reaches the original floor. The reported decision uses all rounds and the same
floor. The repeated hosted A/A calibration measured Tier 1 deviations of 0.617%, 0.684%,
and 10.916% on byte-identical builds. Tier 1 repeats each case's compile and fit twice within
every block and uses the median; the non-regression floor is 0.985 and the case list and the
ten-second cap are unchanged. Hosted A/A LCBs were 0.9799, 0.9880, 0.9924, 0.9868 and 0.9977,
and a deliberate 0.5% control was indistinguishable from noise; the operator chose the 0.985
floor instead of a longer confirmation. Tier 2 keeps its borderline retry within one additional
noise margin. Tier 2 uses a separate 0.95 non-regression floor for `batch_ms`: five hosted A/A
runs on `74621ca` gave batch lower bounds of 0.9583, 0.9777, 0.9833, 0.9874 and 0.9734, while
wall and rust stayed at or above 0.9948. The other Tier 2 metrics keep the 0.979 floor. The 0.95
batch floor is an operator ruling: a 5% runtime increase (ratio 0.9524) sits just above it and a
5.3% increase (0.9497) fails; a deliberately slowed build at about 8.5% fails at 0.8879.
[Tier 1 A/A](https://github.com/wd7512/symbfitrs/actions/runs/47241941366)
[Repeated Tier 1 A/A](https://github.com/wd7512/symbfitrs/actions/runs/47303922280)
[Tier 2 A/A](https://github.com/wd7512/symbfitrs/actions/runs/47241951065).
Tier 2 runs on staging integration pushes as well so a release candidate has evidence on
its exact SHA. Tier 2 is a fixed, stratified subset of the actual Tier 3 workload, so its
MGH helical-valley case uses the same original `atan2` expression as Tier 3 (the earlier
principal-angle rewrite has been removed).

In A/A calibration, quality differences are reported as observations. Invalid or
missing required fit evidence still blocks the run.
