# Where symbfitrs shines

<!-- generated:release -->
Release sweep · [symbfitrs 0.5.5](https://github.com/wd7512/symbfitrs/blob/dev/docs/competitive/evidence/v0.5.5/report.md) · 2026-12-31
<!-- /generated -->

The strongest results come from **many small fits**, **small separable models** and
**large datasets with 9–32 parameters**. If your problem
looks like one of these, the measurements below give you a starting point for a trial
with your own data.

## Match your workload

| Your workload | What the 0.5.5 experiments found | What to check on your data |
|---|---|---|
| Many small nonlinear fits | At 1–8 parameters, symbfitrs was faster than every compared solver on the small dense row, though native GSL recovered more noisy fits. At 9–32 it led native MINPACK on recovery and best-found loss and was level on fixed reference loss. | Include setup time if you only fit a model once. |
| A queue of related fits | In the 0.4.0 run, a 500-fit queue reached the strict target 495 times, against 448–449 for native Ceres and MINPACK, and took 0.5 s on 4 workers against 2.8–3.3 s with their models precompiled. A rival that could stop the moment it hit the target, which a real caller cannot, would take as little as 0.33 s. Fit by fit, speed is unsettled at 1–8 parameters; against Ceres with Cholesky, symbfitrs 0.5.5 was 1.7× faster at 9–32 and level at 33–100 on the strict target, and about half as fast on the loose one. | Try reusing the compiled model and time the whole queue, including preparation. |
| A sum of exponentials with unknown amplitudes and rates | Up to 5,000 parameters symbfitrs led or matched every strong solver, 1.1–3.6× faster than variable projection. At 5,200 it reached the target in 4 s against 35 s or more, but this size is not scored because a fit can run past its time budget. | Check whether you need the individual rates. Several parameter sets can produce almost the same curve. |
| Many observations, few parameters | With 4 parameters, symbfitrs was level with native MINPACK and Ceres on the strict target and about 0.7× as fast on the loose one. With 32, it was over 2× faster than every LM solver on the strict target and behind Ceres with Cholesky on the loose one. In an earlier run at ten million observations it used 2.7 GB, against 4.5 GB for the other LM solvers and 0.3 GB for SARAH. | Measure peak memory alongside time if you have a tight RAM budget. |

## Measured applications

Each row compares symbfitrs with the deciding competitor for that parameter count
(`p`): the least favourable of the strong competitors declared for the workload, or any
competitor that beats symbfitrs. **Success** lists symbfitrs first, then the
competitor, at the strict target within 10 ms. **Objective** is how success is judged:
`fixed` against a reference loss, `competitive` against the best loss any solver found. **Time ratio** divides competitor time
by symbfitrs time on shared solves. Larger than 1 favours symbfitrs. Brackets give the
95% interval. A dash means too few shared solves to compare speed.

<!-- generated:applications -->
| Application | Objective | p bin | Status | Deciding competitor | Problems / cases | Success | Time ratio |
|---|---|---|---|---|---|---|---|
| Biology (E. coli growth) | competitive | 1–8 | advantage | MINPACK (Rust) | 40 / 80 | 98% vs 88% | 2.64× [2.49, 2.79] |
| Electrical physics (measured impedance) | fixed | 1–8 | advantage | MINPACK (Rust) | 8 / 16 | 100% vs 100% | 2.36× [1.86, 3.03] |
| Electrical physics (measured impedance) | fixed | 9–32 | unverified | Ceres C++ autodiff, Cholesky | 4 / 8 | 100% vs 100% | – |
| Electrical physics (measured impedance) | competitive | 1–8 | advantage | MINPACK (Rust) | 5 / 10 | 100% vs 100% | 4.11× [3.20, 5.02] |
| Electrical physics (measured impedance) | competitive | 9–32 | advantage | Ceres C++ autodiff, Cholesky | 8 / 16 | 44% vs 12% | – |
| Soil physics (Hohenbrink retention) | competitive | 1–8 | advantage | GSL LM (native) | 80 / 160 | 91% vs 95% | 6.04× [5.49, 6.60] |
| Chemistry (XPS spectra) | competitive | 1–8 | advantage | GSL LM (native) | 35 / 70 | 60% vs 63% | 9.88× [9.04, 10.67] |
| Chemistry (XPS spectra) | competitive | 9–32 | advantage | MINPACK (Rust) | 84 / 168 | 26% vs 6% | – |
| Chemistry (XPS spectra) | competitive | 33–100 | unsolved | Ceres C++ autodiff, Cholesky | 7 / 14 | 0% vs 0% | – |
<!-- /generated -->

Read the success rates first. For soil retention, native GSL solved 95% of starts against
symbfitrs' 91%, inside the 5-point margin, so the 6.0× time ratio decides it. For XPS with
9–32 parameters, even the better result reached the strict target only 26% of the time.
These results describe the tested datasets, starts and time limits.

## Runtime and success map

<img alt="Runtime and success at the strict target by problem structure and parameter count, in four panels. Parameter recovery: small dense mixed at p 1–8 (faster, but fewer noisy fits recovered than native GSL), small dense advantage at 9–32, separable advantage at p 1–32, parity at 33–100, advantage at 101–5,000 and unsolved above, structured advantage at p 1–500 and 1,001–5,000, unsettled at 501–1,000 and unverified above. Fixed reference loss: small dense advantage at p 1–8 and parity at 9–32, separable advantage at p 1–5,000 and unsettled above, structured advantage at p 1–32. Best found: small dense and structured advantage at p 1–32, structured unsolved at 33–100. Loss target only, from before the split: large dense advantage at p 33–100 and disadvantage from 101 against L-BFGS-B, sparse advantage at p 33–250, parity at 501–1,000 and disadvantage at 251–500 and from 1,001, large observation counts parity at p 1–8 and advantage at 9–32, batched throughput unsettled at p 1–8, advantage at 9–32 and parity at 33–100, and separable with no strong rival (older runs)." src="competitive/runtime-map.svg">

Each workload declares its **strong** competitors in advance: the state of the art for
that problem, run with exact derivatives. The least favourable strong comparison sets the
box colour and is named under the verdict. A weaker competitor can still decide a box by
beating symbfitrs, but never by losing to it. The box names that competitor as **Next
best** (advantage), **Beaten by** (disadvantage), **Parity with** or **Trade-off with**
(mixed). ◌ **no strong rival** marks boxes where only weaker solvers have been run, so the
result there is not yet a fair test. Each square represents one competitor, with strong
ones outlined. The horizontal axis counts fitted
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
  was 1.4–2.9× faster on dense problems with 101–5,000 parameters, and at 5,200 symbfitrs
  missed the 60 s limit. On structured problems symbfitrs was 1.7–2.9× faster from 33 to
  5,000 parameters. The derivative implementation changed the outcome, so use the
  derivatives you would actually deploy.
- **Very large separable models.** At 5,200 parameters, a whole fit can run past 60 s even
  though the target is reached early.
- **Sparse models.** SciPy TRF with LSMR was 1.7× faster at 251–500 parameters, level at
  501–1,000 and 3–7× faster above. symbfitrs was faster than sparse Ceres throughout and
  used less memory than both from 251 to 5,000. A 5,000-parameter spline with 320,000
  points is still too large to compile.

## Opportunities for improvement

Choose a question that matches a workload you care about. These examples are unranked.

- **Understand a strength.** Separating linear amplitudes from nonlinear rates through
  variable projection may explain the mixture results. Compare the same model with and
  without that separation, holding starts and targets fixed.
- **Try a new application.** Repeated relaxation curves may share the structure of the
  mixture benchmark. Test a representative dataset and compare both curve error and
  recovery of known rates before drawing conclusions.
- **Explore a trade-off.** In the 0.4.0 soil data, 13 of the 15 missed starts above were
  displaced from the initial estimate. Compare convergence traces from both starts on
  the same samples to see where the fits diverge.
- **Fix a stopping rule.** On the noise audit's recovery problems, symbfitrs reaches the
  strict parameter target on 84% against native GSL's 98%, while running 8.8× faster. In
  the 0.4.0 run it reported convergence on the misses after a median of 17 evaluations,
  typically 1.2–3× outside the 1e-6 parameter tolerance, where GSL took 38 and got
  there. A noisy sample has a nonzero optimum loss, which noise-free problems never
  test. Compare when each solver stops on the same samples.
- **Investigate a limit.** R7 measured about 12 µs of extra time per step on small dense
  fits. A trace with and without the benchmark's indicator columns could separate
  harness costs from solver costs.

[Add a use case](competitive/methodology.md#adding-an-application) ·
[Read the experiments](competitive/methodology.md#experiments-and-findings) ·
[Inspect the evidence register](competitive/register.csv)
