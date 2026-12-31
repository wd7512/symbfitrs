# The competitive map on 0.5.5

2026-12-30 to 31. symbfitrs 0.5.5 from PyPI and every rival, timed in one session on one cloud
container (Intel Xeon 2.10 GHz, 4 vCPU, 16 GiB). Not a GitHub runner.

| File | Cases of | Rows |
|---|---|---:|
| `sweep.csv.gz` | sweep-300-0.4.0 | 57,096 |
| `small-mid.csv.gz` | small-mid-0.4.0 | 1,428 |
| `r1n.csv.gz` | r1n-0.4.0 | 2,496 |
| `r3.csv.gz` | r3-0.4.0 | 672 |
| `r3-native.csv.gz` | r3-native-0.4.0 | 864 |
| `r4.csv.gz` | r4-0.4.0 | 948 |
| `r6.csv.gz` | r6-0.4.0 | 2,040 |
| `r10-native.csv.gz` | r10-native-0.4.0 | 4,080 |
| `r10-mixtures.csv.gz` | r10-mixtures-324 | 716 |
| `structured.csv.gz` | structured-0.4.0 | 384 |

Same cases, solvers and caps as the sources they replace (`bench.figure`,
`bench.competitive.replay`, `structured_recovery.run_one`, the R6 and R10 batched runners). `r4` adds
six cases 0.5.1 could not attempt: 0.5.5 solves the three local-peak ones and rejects the three
splines (5,000 parameters, 320,000 points: `expression tape exceeds the 31-bit buffer limit`).
The pilot was not re-run, nor R6's timing of whole queues.

**How it was timed.** Up to three fits at once, one per CPU. Fits above 999 parameters (sparse: over
0.8 GB as a dense Jacobian) and at 10⁷ points ran alone, except that on R1's dense problems the
solvers other than symbfitrs and L-BFGS-B mostly ran two at a time.

**Stalls.** In R1, R3, R4, R10's mixtures and the structured cases, a fit of any solver that took
over twice its time in the 0.5.1 run plus 1 ms, or no longer solved, was run three more times alone
and the median kept (57 rows). Structured problems from 2,000 parameters ran during a slow patch of
the host, so symbfitrs and L-BFGS-B were both re-timed on all of them.

## Against the 0.5.1 map

Boxes by parameter count:

| Target | Ahead | Level | Behind |
|---|---|---|---|
| Strict | 29 to 32 | 7 to 5 | 10 to 8 |
| Loose | 24 to 27 | 6 to 5 | 14 to 12 |

No box that was ahead is now behind. Sparse models at 501–1,000 parameters moved from behind to level
on both targets, through the sparse solve added in 0.5.3. Two changes need care:

- **Structured, above 5,000 parameters** is no longer counted as behind, but it is not a win: three
  shared cases are too few to judge, and symbfitrs takes 29–30 s and L-BFGS-B 27–30 s.
- **Large observation counts, 9–32 parameters, loose target** went from mixed to behind Ceres with
  Cholesky.

By observations per parameter, large dense above 64 went from level to behind L-BFGS-B.

At n = 10⁷ with 32 parameters a fit sits at the harness's memory limit, so some solvers, symbfitrs
included, are recorded as `error` there.

The noise audit's strict parameter target passes 305 of 362 fits, against 306 on 0.5.2 and 249 on
0.5.3 and 0.5.4.
