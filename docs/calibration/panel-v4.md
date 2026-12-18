# Panel v4 calibration

Panel v4 is the activation candidate in #243. The final candidate
**D2-rebuilt-trim** preserves D2-rebuilt membership and reduces timing
repeats. No gate threshold changes are proposed. See [the final paired
comparison](#final-paired-comparison) and [the per-stratum counts](#coverage-by-stratum).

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
`2fef4be`, A′′ `baba4a1`, D2 `45ba5e4`; records in `panel-v4-aa-round1.json`):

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

## Final paired comparison

The owner approved activation subject to green required checks and a final
setup comparison within 5%. The target is parity with v3. Retain all existing
thresholds, including the STC and LTC floors of 0.006 and 0.0048.
D2-rebuilt-trim keeps the same 1,016 timed cases, 117 short-check cases,
227 frontier cases and 23 short-check frontier cases. For each measurement
with n fits, remove floor(n / 6) fits except for regression reproducers.
This preserves every measurement of five fits or fewer. Every timed case
retains equal weight. One STC pass uses 37,272 fits instead of 43,460,
and LTC uses 306,516 instead of 364,792.

[Twenty paired jobs](https://github.com/wd7512/symbfitrs/actions/runs/49095085425)
ran both panels on the same host, alternating which panel ran first.
Four CPU models were represented, including nine EPYC 7763 hosts. The
first six jobs also compared pre-release runs. Each ratio below is the
median of v4/v3 ratios calculated separately on each runner. Wall time
includes case generation and process startup inside the gate command.
It excludes dependency installation, the source download and wheel builds.

| Measurement | Pairs | v3 median | v4 median | Paired change |
|---|---:|---:|---:|---:|
| STC pass | 20 | 1.627 s | 1.510 s | −7.0% |
| LTC pass | 20 | 14.217 s | 12.977 s | −8.9% |
| STC wall, 30 passes before concurrent setup | 20 | 90.5 s | 96.5 s | +11.4% |
| LTC wall, 16 passes before concurrent setup | 20 | 288.5 s | 264.5 s | −8.7% |
| Pre-release wall | 6 | 310 s | 263.5 s | −15.4% |
| Pre-release internal timer | 6 | 271.94 s | 237.12 s | −13.2% |
| STC wall, four passes with concurrent setup | 10 | 46.5 s | 33 s | −23.5% |

The initial STC wall time exceeded budget even though the passes were
faster. The PR gate now overlaps native case generation with generation
in the separate portable interpreter. Both must complete and verify their
pins before the first fit. The [four-pass check](https://github.com/wd7512/symbfitrs/actions/runs/49096196239)
was faster on all ten machines. The [30-pass confirmation](https://github.com/wd7512/symbfitrs/actions/runs/49097872846)
checks the same setup at the pass limit.

### Sensitivity

Replay the stored records with `uv run --no-sync python -m docs.calibration.replay_panel_v4`.
The script adds log(1 + shift) to each observed log speed ratio before
replaying the policy. These are simulations on measured data. No cases
were lost and each version had a single quality signature across stages.

| A/A source | Stage | Within-job pooled SD | Identical accepted | −1% detected |
|---|---|---:|---:|---:|
| Paired v3 | STC | 0.00602 | 20/20 | 15/20 |
| Paired v4 | STC | 0.00520 | 18/20 | 20/20 |
| Paired v3 | LTC | 0.00545 | 19/20 | 20/20 |
| Paired v4 | LTC | 0.00427 | 19/20 | 20/20 |
| [Standard v3](https://github.com/wd7512/symbfitrs/actions/runs/49096756959) | STC | 0.00541 | 10/10 | 10/10 |
| [Standard v4](https://github.com/wd7512/symbfitrs/actions/runs/49096752140) | STC | 0.00580 | 10/10 | 10/10 |
| [Standard v4](https://github.com/wd7512/symbfitrs/actions/runs/49097132056) | LTC | 0.00491 | 10/10 | 10/10 |

The paired STC means moved in opposite directions (v3 +0.357%, v4 −0.222%).
Two v4 jobs falsely rejected identical builds, and one LTC job reached
the pass cap without a decision. The standard workflow's STC means were
+0.071% and +0.070%. The cause of the difference is unresolved. The
standard LTC spread was 2.3% above the configured floor, while the paired
spread was below it. The policy uses the larger of the squared floor and sample
variance. Retain the current policy and review
future false rejections. Ten independent jobs cannot establish a 5%
error rate precisely.

On the standard v4 LTC runs, the pooled speed test passed 0 of 120
unchanged three-runner combinations, 79 of 120 at +0.5% and all 120 at
+1% and +2%. The combinations overlap. The ordinary report workflow
[completed on the pre-bump branch](https://github.com/wd7512/symbfitrs/actions/runs/49095939119)
using its previous-tag rule. A separate [0.3.2 comparison](https://github.com/wd7512/symbfitrs/actions/runs/49096479642)
explicitly selected the published 0.3.2 wheel and passed the 3,343-case
pre-release gate. No version or release selection rule changed on dev.

The [final reconstruction and SVD cross-check](https://github.com/wd7512/symbfitrs/actions/runs/49096564794)
verified all eight investment and twelve impedance fixed references.
Conditional-start residual norms agreed to relative error below 8e−16.
The full panel file has SHA-256
`ce263f6ceac060210ed0fc2a7f7c8a703dbb4fae97c2183dfa50444d2f823ffa`.

## Reproduction and provenance

The [hosted reconstruction](https://github.com/wd7512/symbfitrs/actions/runs/49095114120)
recreated both timing allocations byte for byte. Download the three
`panel-v4-evidence-<run>-<index>` artifacts from each of runs 49051382094 and
49051834318 into `records/<run>/<artifact>/`. Preserve the original bytes of
each `ev-v4.json`. The evidence hash covers the concatenation in sorted path
order, first by run ID and then by index. A different input order in the
original experiment produced a different provenance hash with identical
membership, timing repeats and case digests. The generator now includes
the candidate name in the serialized file.

Run this in a clean checkout with the locked dependencies installed.

```bash
uv run --offline --no-sync -m bench.prepare
uv run --no-sync python -m bench.fetch_pstr
uv run --no-sync python -m bench.gate.panel build records/*/*/ev-v4.json \
  --source "$(jq -r .source.build bench/panel/panel-v4.json)"
git diff --exit-code -- bench/panel/panel-v4.json
uv run --no-sync python -m pytest -q tests/unit/test_gate_panel.py
```

| Resolved data | SHA-256 |
|---|---|
| Workload | `421b919cee82c6e4ff0eb923cf0108395e271f16159b1c96ace025c84349f7e0` |
| LTC | `82d28333a6bfa30782f0cf9e280fea1b38af3ce3f970a1af42a5750c3b1561a6` |
| STC | `317f7e77c8088ab78d467faf4c8821d2bbb183e325730d1a693f166b7dac721a` |
| Frontier | `ed3d00fbd7a32348053c483b176c4f48f29e55a233de6ad0d7b7095a66c37703` |

### Diagnosing variance and setup time

In [the ten D2r LTC runs](https://github.com/wd7512/symbfitrs/actions/runs/49052457802),
one job accounts for 41.4% of the sum of within-job variances. All ten jobs
remain in the analysis. Centering the per-case log ratios within each job,
the covariance of each suite's contribution with the total pass score,
divided by score variance, attributed 45.4% to synthetic cases, 14.5% to
shapes and 1.6% to XPS. This includes shared runner effects. It does not
identify a causal source of noise. XPS had 31 cases with at most two repeats,
but its per-case RMS deviation was only 0.0189 versus 0.0274 for synthetic.

The LTC quality signature needs only the pinned STC membership. Reading
the IDs avoids building the same portable workload twice. Pre-release now
builds a single native workload and reuses it for timing, batch throughput
and the sign test. Quality still uses the separate portable workload.
Compare wall time as well as pass time since case generation falls outside
the pass timer.

### Deployment and data handling

The preparation sequence above is shared by the smoke, charts, PR gate and
pre-release workflows. Only the verified source conversion runs on the host.
A missing or changed dataset blocks evaluation. The benchmark never silently
drops the PSTR cases. Both PSTR working directories are excluded from smoke
and chart artifacts because the fitter exports transformed observations.
If redistribution is authorized later, verify that offline restoration
reproduces the CSV and all four resolved digests before removing the fetch.
The [isolated restoration trial](https://github.com/wd7512/symbfitrs/actions/runs/49095236212)
used the runner's own conversion without uploading the fixture.

The stack promotes bundled data (#239), PSTR smoke (#240), the default
suite list (#241), the candidate workload (#242), then the gate (#243).
The full chart sweep is deferred to 0.3.3 preparation. To roll back the
activation, revert the #243 merge, retaining the workload builder and
benchmark suites. Confirm the v3 pins before resuming automated decisions.

## Coverage by stratum

| Stratum | v3 LTC | v4 LTC | v3 STC | v4 STC | v3 frontier | v4 frontier |
|---|---:|---:|---:|---:|---:|---:|
| `compact_scale/coupled_tanh_p2` | 20 | 16 | 2 | 2 | 0 | 0 |
| `compact_scale/coupled_tanh_p32` | 20 | 16 | 2 | 2 | 0 | 0 |
| `compact_scale/coupled_tanh_p64` | 20 | 16 | 2 | 2 | 0 | 0 |
| `compact_scale/coupled_tanh_p8` | 20 | 16 | 2 | 2 | 0 | 0 |
| `compact_scale/coupled_tanh_p99` | 16 | 16 | 2 | 2 | 0 | 0 |
| `compact_scale/exp_mixture_p2` | 20 | 16 | 2 | 2 | 0 | 0 |
| `compact_scale/exp_mixture_p32` | 0 | 0 | 0 | 0 | 19 | 18 |
| `compact_scale/exp_mixture_p64` | 0 | 0 | 0 | 0 | 4 | 5 |
| `compact_scale/exp_mixture_p8` | 8 | 8 | 1 | 1 | 9 | 10 |
| `compact_scale/sin_mixture_p2` | 16 | 16 | 2 | 2 | 4 | 4 |
| `compact_scale/sin_mixture_p32` | 0 | 0 | 0 | 0 | 20 | 20 |
| `compact_scale/sin_mixture_p64` | 0 | 0 | 0 | 0 | 3 | 3 |
| `compact_scale/sin_mixture_p8` | 8 | 8 | 1 | 1 | 10 | 10 |
| `ecoli_growth/gompertz` | 0 | 20 | 0 | 1 | 0 | 0 |
| `ecoli_growth/logistic` | 0 | 20 | 0 | 2 | 0 | 0 |
| `fitbenchmarking` | 69 | 69 | 7 | 7 | 0 | 0 |
| `impedance/fixed_rc1` | 0 | 4 | 0 | 1 | 0 | 0 |
| `impedance/fixed_rc10` | 0 | 4 | 0 | 0 | 0 | 0 |
| `impedance/fixed_rc2` | 0 | 4 | 0 | 0 | 0 | 0 |
| `impedance/fixed_rc4` | 0 | 4 | 0 | 1 | 0 | 0 |
| `impedance/fixed_rc6` | 0 | 4 | 0 | 0 | 0 | 0 |
| `impedance/fixed_rc8` | 0 | 4 | 0 | 0 | 0 | 0 |
| `impedance/free_rc1` | 0 | 2 | 0 | 0 | 0 | 2 |
| `impedance/free_rc10` | 0 | 4 | 0 | 0 | 0 | 0 |
| `impedance/free_rc2` | 0 | 4 | 0 | 0 | 0 | 0 |
| `impedance/free_rc4` | 0 | 4 | 0 | 0 | 0 | 0 |
| `impedance/free_rc6` | 0 | 3 | 0 | 1 | 0 | 1 |
| `impedance/free_rc8` | 0 | 3 | 0 | 0 | 0 | 0 |
| `impedance/parallel_rlc` | 0 | 2 | 0 | 1 | 0 | 0 |
| `mgh` | 86 | 86 | 9 | 9 | 15 | 15 |
| `nist` | 54 | 54 | 6 | 6 | 0 | 0 |
| `pstr_investment/fixed_effects` | 0 | 16 | 0 | 2 | 0 | 0 |
| `reproducer` | 6 | 6 | 1 | 6 | 0 | 0 |
| `shapes/am_carrier` | 11 | 11 | 2 | 2 | 9 | 9 |
| `shapes/chirp` | 13 | 12 | 2 | 2 | 7 | 7 |
| `shapes/gompertz` | 20 | 12 | 2 | 2 | 0 | 0 |
| `shapes/hill` | 19 | 12 | 2 | 2 | 1 | 1 |
| `shapes/interaction` | 19 | 12 | 2 | 2 | 1 | 1 |
| `shapes/lorentzian` | 12 | 12 | 2 | 2 | 8 | 8 |
| `shapes/power_product` | 20 | 12 | 2 | 2 | 0 | 0 |
| `shapes/pseudo_voigt` | 10 | 10 | 1 | 1 | 10 | 10 |
| `shapes/ridge` | 20 | 12 | 2 | 2 | 0 | 0 |
| `shapes/substrate_inhibition` | 20 | 12 | 2 | 2 | 0 | 0 |
| `soil_retention/logistic` | 0 | 20 | 0 | 1 | 0 | 0 |
| `soil_retention/van_genuchten` | 0 | 20 | 0 | 2 | 0 | 0 |
| `stringer2019/double_gaussian` | 9 | 9 | 1 | 1 | 40 | 40 |
| `stringer2019/idea_125` | 0 | 0 | 0 | 0 | 2 | 2 |
| `stringer2019/idea_132` | 10 | 7 | 1 | 1 | 11 | 12 |
| `stringer2019/idea_138` | 4 | 4 | 1 | 1 | 18 | 18 |
| `stringer2019/idea_60` | 3 | 2 | 1 | 1 | 9 | 8 |
| `stringer2019/paper` | 0 | 0 | 0 | 0 | 1 | 1 |
| `synthetic/damped` | 64 | 40 | 7 | 4 | 0 | 0 |
| `synthetic/exp` | 64 | 40 | 7 | 4 | 0 | 0 |
| `synthetic/gaussian` | 64 | 40 | 7 | 4 | 0 | 0 |
| `synthetic/linear` | 64 | 40 | 7 | 4 | 0 | 0 |
| `synthetic/multivariate` | 64 | 40 | 7 | 4 | 0 | 0 |
| `synthetic/power` | 64 | 40 | 7 | 4 | 0 | 0 |
| `synthetic/rational` | 64 | 40 | 7 | 4 | 0 | 0 |
| `synthetic/sigmoid` | 64 | 40 | 7 | 4 | 0 | 0 |
| `weighted/linear-cancellation` | 1 | 1 | 1 | 1 | 0 | 0 |
| `xps_spectra/gaussian_1` | 0 | 6 | 0 | 2 | 0 | 2 |
| `xps_spectra/gaussian_2` | 0 | 6 | 0 | 2 | 0 | 3 |
| `xps_spectra/gaussian_3` | 0 | 6 | 0 | 0 | 0 | 3 |
| `xps_spectra/gaussian_4` | 0 | 6 | 0 | 0 | 0 | 1 |
| `xps_spectra/gaussian_6` | 0 | 2 | 0 | 0 | 0 | 1 |
| `xps_spectra/gaussian_8` | 0 | 1 | 0 | 0 | 0 | 0 |
| `xps_spectra/lorentzian_1` | 0 | 6 | 0 | 0 | 0 | 2 |
| `xps_spectra/lorentzian_2` | 0 | 6 | 0 | 0 | 0 | 3 |
| `xps_spectra/lorentzian_3` | 0 | 6 | 0 | 0 | 0 | 3 |
| `xps_spectra/lorentzian_4` | 0 | 6 | 0 | 0 | 0 | 0 |
| `xps_spectra/lorentzian_6` | 0 | 2 | 0 | 0 | 0 | 0 |
| `xps_spectra/pseudo_voigt_1` | 0 | 6 | 0 | 0 | 0 | 2 |
| `xps_spectra/pseudo_voigt_2` | 0 | 6 | 0 | 0 | 0 | 2 |
| `xps_spectra/pseudo_voigt_3` | 0 | 5 | 0 | 1 | 0 | 0 |
| `xps_spectra/pseudo_voigt_4` | 0 | 1 | 0 | 0 | 0 | 0 |
| **Total** | 1066 | 1016 | 119 | 117 | 201 | 227 |
