# Panel v6 candidate for owner review

Keep every v5 case, repeat count and frontier assignment. Add one timed
[noisy fit](../../bench/NOISE_AUDIT.md) for each family and law. Each of
the twelve new strata contributes five LTC cases and one STC case. Rotate
the first law across families so STC sees all five. Cycle sizes and scales
among starts that need improvement to reach the reference. The gate checks
finished, finite fits against generator MSE with the existing suite slack.
Parameter recovery remains a report metric for these noisy fits.

| Stage | v5 timed | v6 timed | Frontier in both |
|---|---:|---:|---:|
| STC | 117 | 129 | 24 |
| LTC | 1,016 | 1,076 | 239 |

The pre-release workload adds the same 60 cases. The v6 file stores only
the ordered additions and repeats. The v5 file, resolved v5 blocks and new
block have independent pins. The ledger key hashes the ordered pair of
timed block digests. Compare results only within a version.

## Local evidence

On a Linux x86-64 Xeon Platinum 8573C, the published 0.4.0 wheel solved all
60 cases in [three runs](panel-v6-evidence.json). Slowest fit 1.75 ms,
below 6.25 ms (25% of 25 ms). Native and portable generation agreed on the
digest. Portable A/A quality gave 60 solves on each side and equal signatures.

Ten fixed A/A passes **on the additions alone**, including worker startup,
gave the following screening measurements.

| Stage | Median seconds/pass | M | SD of log M |
|---|---:|---:|---:|
| STC | 0.256 | 1.0042 | 0.01038 |
| LTC | 0.855 | 0.9992 | 0.00704 |

These small samples cannot establish whole-panel overhead or justify changing
the timing policy. Before merging, confirm the pins and release eligibility
on multiple hosted CPUs and compare full v5/v6 STC and LTC A/A batches
using the [panel protocol](../how-to/how-to-change-the-panel.md). The PR gate
itself runs v5 from the base branch. Local access to the PSTR archive returned
HTTP 403, so the full comparison is outstanding.

## Reproduction

Rebuild the committed addition from the recorded evidence with the first
command. The second collects fresh measurements using an isolated release
interpreter. Times and derived repeats may change across machines.

```sh
python -m bench.gate.panel build-noise docs/calibration/panel-v6-evidence.json --source 'symbfitrs 0.4.0 PyPI, local Linux x86_64'
python -m bench.gate.panel evidence --workload noise --python /path/to/release/bin/python --runs 3 --out fresh.json
```
