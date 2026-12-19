# Panel v6 candidate for owner review

Keep every v5 case, repeat count and frontier assignment. Add one timed
[noisy fit](../../bench/NOISE_AUDIT.md) for each family and gated noise law:
Gaussian, uniform, Laplace and multiplicative. Cauchy is reported by the audit
but not gated, because least squares has no stable optimum under infinite
variance. Each of the twelve new strata contributes four LTC cases. Take every
tenth case suite-wide for STC, as each family alone is smaller than the stride.
The family law order rotates so the five STC cases cover all four laws and both
scales. Cycle sizes and scales among starts that need improvement to reach the
reference.

The gate scores a noisy case like any recovery case. The fit must reach the
sample's least-squares optimum loss within the suite slack. It must also match
that optimum's parameters to 1e-4, up to the family's exchange, sign and phase
symmetries. Only cases whose optimum converged and passed the conditioning screen
are eligible.

| Stage | v5 timed | v6 timed | Frontier in both |
|---|---:|---:|---:|
| STC | 117 | 122 | 24 |
| LTC | 1,016 | 1,064 | 239 |

The pre-release workload adds the same 48 cases. The v6 file stores only
the ordered additions and repeats. The v5 file, resolved v5 blocks and new
block have independent pins. The ledger key hashes the ordered pair of
timed block digests. Compare results only within a version.

## Local evidence

On a Linux x86-64 container, the published 0.4.0 wheel solved all 48 cases in
[three runs](panel-v6-evidence.json). The slowest fit took 1.28 ms, below
6.25 ms (25% of 25 ms). The largest parameter error against the stored optimum
was 2.4e-6. Hosted screening of this addition follows.

## Hosted screening

The 48-case addition was compared with v5 on identical solver builds (9f07dac
as base and candidate). Each run had ten hosted jobs: 30 passes for STC and
16 for LTC. Replays apply the gate's own SPRT pass by pass to each job's
recorded passes. A simulated 1% slowdown shifts every pass by log 0.99.

| Stage | Panel | Run | Median s/pass | Pass SD | Identical builds accepted | 1% slowdowns detected | Solved both sides |
|---|---|---|---:|---:|---:|---:|---:|
| STC | v5 | [reference](https://github.com/wd7512/symbfitrs/actions/runs/50415087330) | 1.361 | 0.0049 | 10/10 | 10/10 | 121 |
| STC | v5 | [control, same day as v6](https://github.com/wd7512/symbfitrs/actions/runs/50525382895) | 1.575 | 0.0053 | 10/10 | 10/10 | 121 |
| STC | v6 | [48 cases](https://github.com/wd7512/symbfitrs/actions/runs/50524403845) | 1.542 | 0.0072 | 9/10 | 10/10 | 126 |
| LTC | v5 | [reference](https://github.com/wd7512/symbfitrs/actions/runs/50415094132) | 11.068 | 0.0045 | 10/10 | 10/10 | 1,071 |
| LTC | v6 | [48 cases](https://github.com/wd7512/symbfitrs/actions/runs/50524405975) | 15.195 | 0.0052 | 10/10 | 9/10 | 1,119 |

Each v6 stage gave one portable quality signature across runners. Raw pass
times follow the runner mix. Six LTC jobs landed on the EPYC 7763, which takes
about 16 s per pass. On the EPYC 7763, EPYC 9V74 and Xeon 6975P-C, v6 LTC
pass times are within 1% of the earlier 60-case run. The single EPYC 9V45 job
took 9.9 s, against 8.9 s and 9.6 s before.

The one STC rejection of identical builds (an Intel Xeon 8573C job, decided at
the fourth pass) is not caused by the noise cases. Replaying that job on its v5
cases alone, per pass, gives the same rejection at the same pass. The same holds
for the single rejection in the earlier 60-case screening. Removing the noise
cases leaves the median pass SD unchanged (0.0072). Across all 40 STC A/A jobs,
the v5 cases alone rejected identical builds in 2 jobs (5%), the designed α.
The one undetected LTC slowdown passed at the minimum four passes, on a job
whose pass SD (0.0064) was close to the stage median.

The earlier screening of the first 60-case addition is kept below for the record.
[The 129-case STC](https://github.com/wd7512/symbfitrs/actions/runs/50415048785)
falsely rejected identical builds in 4 of 10 replays. Halving the added STC
sample to the standard one-in-ten fraction fixed that.

## Reproduction

Rebuild the committed addition from the recorded evidence with the first
command. The second collects fresh measurements using an isolated release
interpreter. Times and derived repeats may change across machines.

```sh
python -m bench.gate.panel build-noise docs/calibration/panel-v6-evidence.json --source 'symbfitrs 0.4.0 PyPI, local Linux x86_64'
python -m bench.gate.panel evidence --workload noise --python /path/to/release/bin/python --runs 3 --out fresh.json
```
