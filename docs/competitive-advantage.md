# Where symbfitrs shines

<!-- generated:release -->
Release sweep · [symbfitrs 0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) · 2026-12-17
<!-- /generated -->

The strongest results come from **many small fits**, **separable models** and
**large datasets with relatively few parameters**. If your problem
looks like one of these, the measurements below give you a starting point for a trial
with your own data.

## Match your workload

| Your workload | What the 0.4.0 experiments found | What to check on your data |
|---|---|---|
| Many small nonlinear fits | At 1–8 parameters, symbfitrs led every compared solver on the small dense row. At 9–32 it was level with native MINPACK. | Include setup time if you only fit a model once. |
| A queue of related fits | A 500-fit queue took 0.5–2.0 s and reached the strict target 495 times. SciPy LM and Ceres took 4.5–18 s and reached it 363–413 times with matching worker counts, but both used finite differences, so no strong competitor has been measured on this row yet. | Try reusing the compiled model and time the whole queue, including preparation. |
| A sum of exponentials with unknown amplitudes and rates | Up to 100 parameters, symbfitrs led the variable projection and native LM solvers. Above 100, it was 8× faster than L-BFGS-B, but variable projection has not been measured there, so those boxes have no strong competitor yet. | Check whether you need the individual rates. Several parameter sets can produce almost the same curve. |
| Many observations, few parameters | With 4 or 32 parameters and up to ten million observations, symbfitrs led on time. At ten million, it used 2.7 GB against 4.5 GB for the other LM solvers and 0.3 GB for SARAH. | Measure peak memory alongside time if you have a tight RAM budget. |

## Measured applications

Each row compares symbfitrs with the deciding competitor for that parameter count
(`p`): the least favourable of the strong competitors declared for the workload, or any
competitor that beats symbfitrs. **Success** lists symbfitrs first, then the
competitor, at the strict target within 25 ms. **Time ratio** divides competitor time
by symbfitrs time on shared solves. Larger than 1 favours symbfitrs. Brackets give the
95% interval. A dash means too few shared solves to compare speed.

<!-- generated:applications -->
| Application | p bin | Status | Deciding competitor | Problems / cases | Success | Time ratio |
|---|---|---|---|---|---|---|
| Biology (E. coli growth) | 1–8 | advantage | MINPACK (Rust) | 40 / 80 | 98% vs 88% | 1.68× [1.58, 1.79] |
| Electrical physics (measured impedance) | 1–8 | advantage | MINPACK (Rust) | 13 / 26 | 100% vs 100% | 3.15× [2.54, 3.88] |
| Electrical physics (measured impedance) | 9–32 | advantage | MINPACK (Rust) | 12 / 24 | 50% vs 50% | 5.13× [3.65, 9.98] |
| Soil physics (Hohenbrink retention) | 1–8 | mixed | VarProPy | 80 / 160 | 91% vs 99% | 84.75× [74.40, 95.99] |
| Chemistry (XPS spectra) | 1–8 | advantage | GSL LM (native) | 35 / 70 | 59% vs 60% | 3.76× [3.38, 4.14] |
| Chemistry (XPS spectra) | 9–32 | unverified | Ceres C++ autodiff, tight tol. | 84 / 168 | 8% vs 7% | – |
| Chemistry (XPS spectra) | 33–100 | parity | Ceres C++ autodiff, tight tol. | 7 / 14 | 0% vs 0% | – |
<!-- /generated -->

Read the success rates first. For soil retention, symbfitrs was about 85× faster on
shared solves but missed 14 starts that VarProPy solved. For XPS with 9–32 parameters,
even the better result reached the strict target only 8% of the time. These results
describe the tested datasets, starts and time limits.

## Runtime and success map

<img alt="Runtime and success at the strict target by problem structure and parameter count. Small dense: advantage at p 1–8, parity at 9–32. Separable: advantage from p 1 to 100, no strong competitor above. Structured: advantage at p 1–32, disadvantage from 33. Large dense: parity at p 33–100, disadvantage from 101. Sparse: advantage at p 33–250, disadvantage from 251. Large observation counts: advantage at every measured size. Batched throughput: no strong competitor." src="competitive/runtime-map.svg">

Each workload declares its **strong** competitors in advance: the state of the art for
that problem, run with exact derivatives. The least favourable strong comparison sets the
box colour and is named under the verdict. A weaker competitor can still decide a box by
beating symbfitrs, but never by losing to it, so ◌ marks boxes where only weak competitors
were measured. **Worst** names a less favourable comparison when there is one. Each square
represents one competitor, with strong ones outlined. The horizontal axis counts fitted
parameters.

**Try your build.** From the repository root, run
`uv run python -m bench.competitive run large_dense 101-250 --against scipy_l_bfgs --quick`
to sample one red box. [Rerun a box](competitive/methodology.md#rerun-a-box)
explains how to compare the entire field and interpret the result.

[Accessible tables and time limits](competitive/methodology.md#runtime-and-success-map) ·
[Memory and RAM budgets](competitive/methodology.md#memory-map) ·
[How comparisons are scored](competitive/methodology.md#what-the-statuses-mean)

## Where to compare alternatives

- **Large, well-conditioned models.** With hand-written NumPy gradients, SciPy L-BFGS-B
  was 3.4–28× faster on dense problems with 101–5,000 parameters and 1.7–13× faster
  on structured problems with 33–5,000. The derivative implementation changed the
  outcome, so use the derivatives you would actually deploy.
- **Sparse models.** At 251–1,000 parameters, sparse Ceres and SciPy TRF with LSMR were
  13–67× faster. At 10,000 parameters the dense fit ran out of memory under a 12 GiB cap.

## Opportunities for improvement

Choose a question that matches a workload you care about. These examples are unranked.

- **Understand a strength.** Separating linear amplitudes from nonlinear rates through
  variable projection may explain the mixture results. Compare the same model with and
  without that separation, holding starts and targets fixed.
- **Try a new application.** Repeated relaxation curves may share the structure of the
  mixture benchmark. Test a representative dataset and compare both curve error and
  recovery of known rates before drawing conclusions.
- **Explore a trade-off.** In the 0.4.0 soil data, 12 of the 14 missed starts above were
  displaced from the initial estimate. Compare convergence traces from both starts on
  the same samples to see where the fits diverge.
- **Investigate a limit.** R7 measured about 12 µs of extra time per step on small dense
  fits. A trace with and without the benchmark's indicator columns could separate
  harness costs from solver costs.

[Add a use case](competitive/methodology.md#adding-an-application) ·
[Read the experiments](competitive/methodology.md#experiments-and-findings) ·
[Inspect the evidence register](competitive/register.csv)
