# Experiments behind the red boxes, re-run on 0.5.1

2026-12-28. symbfitrs 0.5.1 (built from 409ab23) and every rival on one cloud container
(Intel Xeon 2.80 GHz, 4 vCPU, 15 GiB), up to three fits at a time, one per CPU. Not a GitHub runner.

| File | Cases of | Rows |
|---|---|---:|
| `r1n.csv.gz` | r1n-0.4.0 | 2,496 |
| `r3.csv.gz` | r3-0.4.0 | 672 |
| `r3-native.csv.gz` | r3-native-0.4.0 | 864 |
| `r4.csv.gz` | r4-0.4.0 | 942 |
| `r10-mixtures.csv.gz` | r10-mixtures-324 | 716 |
| `structured.csv.gz` | structured-0.4.0 | 384 |

Each file has the same cases, solvers and caps as the source it replaces (`bench.competitive.replay`,
and `structured_recovery.run_one` for the structured cases). 96 fits that failed or were still to run
were run again one at a time; those that still failed are recorded as `error`.

Not re-run, so their boxes still report 0.4.0: the release sweep, the batched experiments
(r6-0.4.0, r10-native-0.4.0), small-mid-0.4.0 and the pilot.

At n = 10⁷ with 32 parameters the fit peaks near 10 GiB, the harness's address-space limit, so it
can abort. Peak memory at n = 2 × 10⁶ is the same (2.1 GiB) on 0.4.0, 0.4.1 and 0.5.0.
