# Panel v6 candidate for owner review

Keep every v5 case, repeat count and frontier assignment. Add one timed
[noisy fit](../../bench/NOISE_AUDIT.md) for each family and law. Each of
the twelve new strata contributes five LTC cases. Take every tenth case
suite-wide for STC, as each family alone is smaller than the stride. The
six cases cover all five laws, three sizes and both scales. Cycle sizes and scales
among starts that need improvement to reach the reference. The gate checks
finished, finite fits against generator MSE with the existing suite slack.
Parameter recovery remains a report metric for these noisy fits.

| Stage | v5 timed | v6 timed | Frontier in both |
|---|---:|---:|---:|
| STC | 117 | 123 | 24 |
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

Ten fixed A/A passes **on the initial additions alone**, including worker startup,
gave the following screening measurements.

| Stage | Median seconds/pass | M | SD of log M |
|---|---:|---:|---:|
| STC | 0.256 | 1.0042 | 0.01038 |
| LTC | 0.855 | 0.9992 | 0.00704 |

## Hosted screening

The first STC candidate took one case per family. Across ten hosted jobs of
30 passes each, median seconds per pass rose from [1.364 on v5](https://github.com/wd7512/symbfitrs/actions/runs/50415087330)
to [1.597 on the 129-case candidate](https://github.com/wd7512/symbfitrs/actions/runs/50415048785).
Four candidate jobs would have rejected identical builds under sequential
replay. The shift also appeared on the original cases. Halving the added
STC sample restores the standard one-in-ten fraction without cutting LTC
coverage. Keep policy fixed and check the final hosted comparison in PR
#299 before approval. The PR gate itself uses v5 from the base branch.

## Reproduction

Rebuild the committed addition from the recorded evidence with the first
command. The second collects fresh measurements using an isolated release
interpreter. Times and derived repeats may change across machines.

```sh
python -m bench.gate.panel build-noise docs/calibration/panel-v6-evidence.json --source 'symbfitrs 0.4.0 PyPI, local Linux x86_64'
python -m bench.gate.panel evidence --workload noise --python /path/to/release/bin/python --runs 3 --out fresh.json
```
