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
was 2.4e-6. The A/A screening below predates the switch to optimum recovery and
the removal of Cauchy. Rerun it before approval.

## Hosted screening

The first STC candidate took one case per family. Across ten hosted jobs of
30 passes each, median seconds per pass rose from [1.364 on v5](https://github.com/wd7512/symbfitrs/actions/runs/50415087330)
to [1.597 on the 129-case candidate](https://github.com/wd7512/symbfitrs/actions/runs/50415048785).
Four candidate jobs would have rejected identical builds under sequential
replay. The shift also appeared on the original cases. Halving the added
STC sample restores the standard one-in-ten fraction without cutting LTC
coverage. Keep policy fixed and check the final hosted comparison in PR
#299 before approval. The PR gate itself uses v5 from the base branch.

The hosted figures above were measured on the earlier 60-case addition. Repeat
the hosted comparison for the 48-case addition before approval.

## Reproduction

Rebuild the committed addition from the recorded evidence with the first
command. The second collects fresh measurements using an isolated release
interpreter. Times and derived repeats may change across machines.

```sh
python -m bench.gate.panel build-noise docs/calibration/panel-v6-evidence.json --source 'symbfitrs 0.4.0 PyPI, local Linux x86_64'
python -m bench.gate.panel evidence --workload noise --python /path/to/release/bin/python --runs 3 --out fresh.json
```
