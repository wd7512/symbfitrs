# Panel v4 calibration (experiment — not yet approved for activation)

Status: **draft**. Panel v4 is evaluated on the experiment branch
`panel-v4-experiment`; `dev` remains on panel v3. Nothing here activates a
panel or changes calibrated thresholds. This note records the evidence and
the decision procedure from `docs/how-to/how-to-change-the-panel.md`
(panel-v4 section); measured A/A and pre-release numbers are filled in as
the batches complete.

## What v4 is

One consolidated widening: the five empirical suites (soil retention,
E. coli growth, XPS spectra, Hansen PSTR investment, measured impedance
physics) join the gate workload alongside the existing synthetic, shapes,
synthetic-scaling, MGH, NIST, FitBenchmarking, Stringer and reproducer
groups. Membership is re-derived from fresh hosted evidence (0.3.2 wheel,
`ubuntu-26.04`, run 49048079993) under the usual eligibility rule (solved in
every run within 25% of budget), with v4 selection parameters: per-group
stratum caps, all reproducers forced into STC, empirical suites taking STC
suite-globally. The weighted reproducer is admitted by the panel-v3
corrected-build addition (`source.addition` in `panel-v4.json`), because the
0.3.2 evidence wheel predates the #191 fix.

PSTR is fetched-only (no licence stated for its archive; nothing bundled;
jobs fetch the SHA-256-pinned archive in-job). Its linear problems carry
exact within-OLS `given` references and are panel-eligible; its smooth
problems are not quick enough for the timed panel (8–25 ms vs the 6.25 ms
comfort bound) and remain in the benchmark/pre-release workload only.
Promotion of PSTR into any publicly distributed bundle still awaits written
permission from the rights holders.

Case construction for PSTR and impedance is platform-deterministic
(`bench/suites/_det.py`, Decimal transcendentals in the impedance loader):
BLAS/libm last-digit differences otherwise flip the pinned workload digest
between runner CPUs, which hosted evidence demonstrated twice.

## Evidence-based screening (predictions, not decisions)

From run 49048079993 (same-window v3 baseline: 1,081 LTC / 122 STC selected
from fresh evidence, predicted pass 14.23 s / 1.67 s):

| Candidate | LTC | STC | Pred. LTC pass | Pred. STC pass |
|---|---:|---:|---:|---:|
| A′′ (synth 44, shapes 14, soil 24, step 10) | 1,092 | 136 | +7.1% | +15.2% |
| D2 (synth 40, shapes 12, soil 20, step 15) | 1,039 | 122 | +2.3% | +4.6% |
| Additive (no cuts) | 1,476 | 180 | +44.9% | +58.4% |

Frontier is 285 cases for both candidates (vs 255 fresh-evidence v3 / 201
published v3). Impedance yields 46 panel + 3 frontier of 50 cases; PSTR
yields its 16 linear cases.

## Measured A/A — round 1 (repeats lesson)

Hosted A/A batches (10 jobs/stage to pass caps, identical builds; v3 dev
`2fef4be`, A′′ `baba4a1`, D2 `45ba5e4`; records in `panel-v4-aa.json`):

| Panel | Stage | Per-pass median | Quality median | Pooled SD | Identity replay |
|---|---|---:|---:|---:|---|
| v3 | STC | 1.82 s | 1.21 s | 0.00497 | 10/10 pass |
| v3 | LTC | 13.32 s | 4.41 s | 0.00444 | 10/10 pass |
| A′′ | STC | 3.16 s | 1.59 s | 0.00672 | 10/10 pass |
| A′′ | LTC | 19.78 s | 7.32 s | 0.00896 | 10/10 pass |
| D2 | STC | 2.12 s | 1.25 s | 0.00539 | 10/10 pass |
| D2 | LTC | 23.10 s | 8.81 s | 0.00644 | 9 pass, 1 capped |

Bench signatures unique per stage; no lost panel cases; S identical both
sides in every job. Sensitivity replay (−1% shift = simulated 1% slowdown):
v3 detects 10/10 in both stages; A′′ 9/10 STC, 10/10 LTC; D2 7/10 STC,
10/10 LTC (n=10 per cell, so ±1–2 jobs is noise-level).

**But the runtime criterion fails in round 1**: CPU-matched per-pass ratios
are ~1.4–1.6× v3 for both candidates, not the predicted +2–8%. Root cause:
the first evidence set ran all 3 runs on one fast runner (EPYC 9V45), so
empirical-case `repeats` (targeting 4 ms measurements) are calibrated to
that CPU and inflate on slower runner types (per-pass medians vary up to
1.8× across CPU models for the same panel). Panel v2's repeats came from
multi-runner evidence. Round 2 therefore re-runs evidence as a 3-job matrix
(one run per runner), rebuilds the candidates from multi-CPU slowest times,
and re-measures. Pre-release single samples (v3 313 s, A′′ 275 s, D2 374 s
on differing runners) are likewise runner-dominated and are repeated.

### Round 2: D2 rebuilt from multi-CPU evidence (finalist)

Evidence: six runs across five CPU types (9V45, 9V74 ×2, Xeon 6975P,
EPYC 7763, Xeon 8573C; runs 49051382094 + 49051834318). D2 unchanged caps;
panel 1,016 / STC 117 / frontier 227. Slowest-time prediction vs published
v3: LTC −2.6%, STC −1.3%.

Measured A/A (10 jobs/stage, identical builds at `03f17a6`; v3 baseline
from round 1, same runner pool):

| Panel | Stage | Per-pass median | Quality median | Pooled SD | Identity | −1% replay |
|---|---|---:|---:|---:|---|---|
| v3 | STC | 1.82 s | 1.21 s | 0.00497 | 10/10 pass | 10/10 fail |
| v3 | LTC | 13.32 s | 4.41 s | 0.00444 | 10/10 pass | 10/10 fail |
| D2r | STC | 1.73 s | 1.13 s | 0.00606 | 10/10 pass | 9/10 fail |
| D2r | LTC | 16.49 s | 5.89 s | 0.00571 | 10/10 pass | 10/10 fail |

Batch medians are confounded by CPU draw (D2r LTC drew 4/10 slowest-EPYC
7763 runners vs v3's 1/10). **CPU-matched** per-pass ratios (weighted mean
of per-CPU median ratios): **STC 1.063, LTC 1.039** — LTC within the ±5%
aim; STC ~+6% on small matched samples (per-CPU ratios 0.99–1.06 except
one single-job 1.26). Pooled SDs: STC at the 0.006 floor, LTC 0.00571 vs
0.0048 floor — SPRT variance floors at the sample value, decisions still
land at the 4-pass minimum in replay with sensitivity intact, so no
threshold change is proposed (see Decision criteria).

Pre-release totals (identical paired builds; rounds are separate runs):
v3 samples 313/352/243/272/272 s (median 272 s); D2r samples 304/272 s
(median 288 s, +6% vs the v3 median, well inside the ±15% single-round
runner noise — v3's own range is 243–352 s). The dominant 14-pass timing
component tracks the A/A LTC result (+3.9% CPU-matched). The full-workload
sign test itself costs ~18 s (v3 pool) vs ~24 s (v4 pool) for both builds
from evidence fit times (+6 s).

### Measurement caveats (read before quoting numbers)

- **Download discipline:** always fetch artifacts by explicit run ID into a
  per-run directory and verify the run's identity *inside* each summary
  (`cand_sha`, panel digest) before use. Twice during this experiment a
  shell word-splitting bug (`set -- $pair` does not split in zsh) made
  `gh run download` fetch the *latest* run instead of the intended one
  (detected via an implausible 742 MB download and missing summaries);
  those downloads were discarded and no evidence was taken from them.
  The analysis script downloads via argv lists (no shell splitting) and
  records the run ID per job.
- **Runner heterogeneity dominates single runs:** per-pass medians vary up
  to ~1.8× across hosted CPU types (EPYC 7763 slowest, 9V45 fastest).
  Compare panels by medians over ≥10 jobs and/or CPU-matched subsets, never
  by single jobs. Pre-release totals are quoted as medians over repeated
  rounds for the same reason.

## Decision criteria

- Runtime: measured STC, LTC and pre-release totals within ~5% of v3.
- Statistical sensitivity retained: pooled SD at/below current floors (or
  owner-approved floor change), replay acceptance unchanged.
- Coverage: every empirical suite represented in the timed panel by its
  eligible cases; reproducers all in STC; NIST/MGH/FitBenchmarking whole
  groups retained.

## Recommendation

**Adopt D2-rebuilt** (caps synthetic 40 / shapes 12 / compact_scale 16 /
soil 20 / ecoli 20 / xps 6; impedance and PSTR uncapped beyond eligibility;
suite-global STC step 15; reproducers all in STC; weighted via addition):
CPU-matched measured runtime +4% LTC / ~+6% STC vs v3, sensitivity intact
at current thresholds, all five empirical suites represented (impedance
46 timed, PSTR 16 exact-reference linear, soil 40, E. coli 40, XPS 71).
A′′ measured slower (round-1 repeats) with no coverage advantage that
survives the runtime budget. Outstanding before activation: two further
pre-release samples for D2r (in progress), and the PSTR redistribution
permission (fetched-only operation is unaffected).

## Activation

Not proposed until the measurements above are recorded and reviewed.
Landing then follows the how-to ladder as separate owner-approved PRs
(smoke/fixtures → charts → workload → activation), with this note completed
(pins, per-stratum counts, threshold keep/change decision).
