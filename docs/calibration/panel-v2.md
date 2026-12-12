# Panel v2 for the compact workload

[Three hosted runs](https://github.com/wd7512/symbfitrs/actions/runs/49006239061)
of the 0.3.2 PyPI wheel on ubuntu-26.04 determined the [membership](../../bench/panel/panel-v2.json).
The selection rule is unchanged. A timed case must solve in every run within a quarter
of its budget. A frontier case must finish within that margin and miss on all three runs.
The frontier contributes to the solve count. Its STC sample takes every tenth case
globally, whereas timed STC sampling takes every tenth case within each stratum.

The pre-release sign test compares 2,768 starts, down from 6,778. It retains the
1,536 gate synthetics, six reproducers and 226 MGH, NIST and FitBenchmarking starts.
The compact configs supply 500 Stringer starts (50 cells across ten equations) and
500 synthetic starts including 200 from ten new families. The p=128–999 scaling probes
run separately because a single evaluation can exceed a gate case budget.

All ten new families reach both timed panels. Sampling fewer cells and starts gives
less sensitivity to rare failures. Stringer idea_125 moves from timed to frontier,
idea_60 enters timing and four equations remain exclusive to the full workload.
The p=64 exponential and sine mixture misses still reach LTC but drop out of STC.
Compare scores only within a panel digest. The ledger still assigns old unversioned
records to v1.

## Membership by stratum

Each entry shows v1 → v2. The table groups v2's `compact_scale` under the old
`scale` name for comparison. The counts include different draws and release versions.

| Stratum | STC timed | LTC timed | STC frontier | LTC frontier |
| --- | ---: | ---: | ---: | ---: |
| `fitbenchmarking` | 7 → 7 | 68 → 69 | 0 → 0 | 0 → 0 |
| `mgh` | 9 → 9 | 86 → 86 | 2 → 2 | 15 → 15 |
| `nist` | 6 → 6 | 54 → 54 | 0 → 0 | 0 → 0 |
| `reproducer` | 1 → 1 | 6 → 6 | 0 → 0 | 0 → 0 |
| `scale/coupled_tanh_p2` | 7 → 2 | 64 → 20 | 0 → 0 | 0 → 0 |
| `scale/coupled_tanh_p32` | 7 → 2 | 64 → 20 | 0 → 0 | 0 → 0 |
| `scale/coupled_tanh_p64` | 7 → 2 | 64 → 20 | 0 → 0 | 0 → 0 |
| `scale/coupled_tanh_p8` | 7 → 2 | 64 → 20 | 0 → 0 | 0 → 0 |
| `scale/coupled_tanh_p99` | 7 → 2 | 64 → 16 | 0 → 0 | 0 → 0 |
| `scale/exp_mixture_p2` | 7 → 2 | 64 → 20 | 0 → 0 | 0 → 0 |
| `scale/exp_mixture_p32` | 0 → 0 | 0 → 0 | 13 → 2 | 129 → 19 |
| `scale/exp_mixture_p64` | 0 → 0 | 0 → 0 | 6 → 0 | 52 → 4 |
| `scale/exp_mixture_p8` | 5 → 1 | 44 → 8 | 7 → 1 | 75 → 9 |
| `scale/exp_mixture_p99` | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| `scale/sin_mixture_p2` | 7 → 2 | 64 → 16 | 3 → 1 | 36 → 4 |
| `scale/sin_mixture_p32` | 0 → 0 | 0 → 0 | 13 → 2 | 134 → 20 |
| `scale/sin_mixture_p64` | 0 → 0 | 0 → 0 | 5 → 0 | 47 → 3 |
| `scale/sin_mixture_p8` | 6 → 1 | 52 → 8 | 8 → 1 | 76 → 10 |
| `scale/sin_mixture_p99` | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| `shapes/am_carrier` | 0 → 2 | 0 → 11 | 0 → 1 | 0 → 9 |
| `shapes/chirp` | 0 → 2 | 0 → 13 | 0 → 0 | 0 → 7 |
| `shapes/gompertz` | 0 → 2 | 0 → 20 | 0 → 0 | 0 → 0 |
| `shapes/hill` | 0 → 2 | 0 → 19 | 0 → 0 | 0 → 1 |
| `shapes/interaction` | 0 → 2 | 0 → 19 | 0 → 0 | 0 → 1 |
| `shapes/lorentzian` | 0 → 2 | 0 → 12 | 0 → 1 | 0 → 8 |
| `shapes/power_product` | 0 → 2 | 0 → 20 | 0 → 0 | 0 → 0 |
| `shapes/pseudo_voigt` | 0 → 1 | 0 → 10 | 0 → 1 | 0 → 10 |
| `shapes/ridge` | 0 → 2 | 0 → 20 | 0 → 0 | 0 → 0 |
| `shapes/substrate_inhibition` | 0 → 2 | 0 → 20 | 0 → 0 | 0 → 0 |
| `stringer2019/double_gaussian` | 5 → 1 | 47 → 9 | 18 → 3 | 162 → 40 |
| `stringer2019/idea_125` | 1 → 0 | 1 → 0 | 0 → 1 | 0 → 2 |
| `stringer2019/idea_132` | 1 → 1 | 3 → 10 | 0 → 2 | 11 → 11 |
| `stringer2019/idea_138` | 1 → 1 | 1 → 4 | 0 → 2 | 4 → 18 |
| `stringer2019/idea_148` | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| `stringer2019/idea_35` | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| `stringer2019/idea_37` | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| `stringer2019/idea_60` | 0 → 1 | 0 → 3 | 0 → 1 | 1 → 9 |
| `stringer2019/idea_88` | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| `stringer2019/paper` | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 1 |
| `synthetic/damped` | 7 → 7 | 64 → 64 | 0 → 0 | 0 → 0 |
| `synthetic/exp` | 7 → 7 | 64 → 64 | 0 → 0 | 0 → 0 |
| `synthetic/gaussian` | 7 → 7 | 64 → 64 | 0 → 0 | 0 → 0 |
| `synthetic/linear` | 7 → 7 | 64 → 64 | 0 → 0 | 0 → 0 |
| `synthetic/multivariate` | 7 → 7 | 64 → 64 | 0 → 0 | 0 → 0 |
| `synthetic/power` | 7 → 7 | 64 → 64 | 0 → 0 | 0 → 0 |
| `synthetic/rational` | 7 → 7 | 64 → 64 | 0 → 0 | 0 → 0 |
| `synthetic/sigmoid` | 7 → 7 | 64 → 64 | 0 → 0 | 0 → 0 |
| **Total** | 147 → 118 | 1322 → 1065 | 75 → 21 | 742 → 201 |

## Hosted calibration

[The A/A batch](https://github.com/wd7512/symbfitrs/actions/runs/49006684091)
installed the same 0.3.2 wheel into separate environments on ubuntu-26.04. Ten jobs
per stage ran to the pass limit. The [recorded passes](panel-v2-aa.json) include
each job ID, CPU, digest, solve count, quality time and timing observations.
`xs` holds log(base time / candidate time) per pass. `seconds` covers timing only.
The quality time excludes workload construction, dependency setup and CI overhead.

For each stage, take the square root of the mean of the ten within-job sample
variances. Compare this with the previous calibration's 0.00602 for STC and
0.00484 for LTC. The test uses the larger of the observed sample SD and the
configured floor. Replay each sequence from its first pass up to the first
decision using `bench.gate.sprt.state` and the existing stage design. For the
sensitivity check, shift each log ratio by log(0.99) or log(1.01). These shifts
simulate uniform effects. They cannot establish sensitivity to regressions
confined to the omitted cases.

| Metric | STC | LTC |
| --- | ---: | ---: |
| Passes | 300 | 160 |
| Solved per side on every runner | 118 | 1,065 |
| Distinct bench signatures within stage | 1 | 1 |
| Geometric mean M | 1.00031 | 0.99958 |
| Within-job SD | 0.00648 | 0.00408 |
| Median quality time | 0.92 s | 4.33 s |
| Median runner time per pass | 1.66 s | 13.60 s |
| Mean passes to A/A non-regression decision | 5.3 | 4.0 |
| A/A accepted | 10/10 | 10/10 |
| Simulated 1% slowdown rejected | 10/10 | 10/10 |

STC's gainer rejected all unchanged runs and accepted all simulated 1% gains.
LTC's pooled gainer did the same for all 120 combinations of three runners
using their first eight passes. Those combinations overlap.

**Decision.** Keep the thresholds, floors, caps and 14 pre-release passes.
At the measured within-job SD, the existing Gaussian model (100,000 sequences
per stage and shift, NumPy default_rng seed 225) gives 98.9% and 99.9% correct
decisions at both no change and a 1% slowdown. Both clear the 95% design target.
The 14-pass LTC interval has an estimated half-width of 0.21%.

Midpoint decisions remain uncertain. At a simulated 0.5% slowdown, the Gaussian
model predicts 0.64% STC and 3.74% LTC reach the cap. Resampling the observed
passes within each job with replacement (1,000 sequences per job and shift)
instead gives 1.5% and 8.2%, above the earlier model estimates of 1% and 5.7%.
This sensitivity to individual runners merits monitoring. The same bootstrap
accepts 99.4% and 99.6% of unchanged builds and rejects 98.6% and 99.6% of
1% slowdowns. Ten jobs give limited evidence about rare events.

The pre-release rehearsal in the same batch passed. Each side solved 2,188
of 2,768 starts with zero lost and zero gained (sign-test p = 1).
The command reported 312.4 seconds after portable case preparation.
