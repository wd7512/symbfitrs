# Where symbfitrs shines

<!-- generated:release -->
Release sweep · [symbfitrs 0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) · 2026-12-19
<!-- /generated -->

The strongest results come from **many small fits**, **small separable models** and
**large datasets with 9–32 parameters**. If your problem
looks like one of these, the measurements below give you a starting point for a trial
with your own data.

## Match your workload

| Your workload | What the 0.4.0 experiments found | What to check on your data |
|---|---|---|
| Many small nonlinear fits | At 1–8 parameters, symbfitrs was faster than every compared solver on the small dense row, though native GSL recovered more noisy fits. At 9–32 it led native MINPACK on recovery and best-found loss and was level on fixed reference loss. | Include setup time if you only fit a model once. |
| A queue of related fits | A 500-fit queue reached the strict target 495 times, against 448–449 for native Ceres and MINPACK, and took 0.5 s on 4 workers against 2.8–3.3 s with their models precompiled. A rival that could stop the moment it hit the target, which a real caller cannot, would take as little as 0.33 s. Fit by fit, speed is unsettled at 1–8 parameters; against Ceres with Cholesky, symbfitrs was 1.6× faster at 9–32 and level at 33–100 on the strict target, and about half as fast on the loose one. | Try reusing the compiled model and time the whole queue, including preparation. |
| A sum of exponentials with unknown amplitudes and rates | Up to 100 parameters, symbfitrs led or matched every strong solver. From 101 to 5,000, with large-fit kernels not yet released, it was between 0.9 and 3.4 times as fast as variable projection (0.4.0 was 2–4× slower); at 5,200 parameters it ran past its time budget. | Check whether you need the individual rates. Several parameter sets can produce almost the same curve. |
| Many observations, few parameters | With 4 parameters, native MINPACK and Ceres were faster, mostly at 300–1,000 observations. With 32, symbfitrs was over 3× faster. In an earlier run at ten million observations it used 2.7 GB, against 4.5 GB for the other LM solvers and 0.3 GB for SARAH. | Measure peak memory alongside time if you have a tight RAM budget. |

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
| Biology (E. coli growth) | competitive | 1–8 | advantage | MINPACK (Rust) | 40 / 80 | 98% vs 88% | 1.83× [1.76, 1.89] |
| Electrical physics (measured impedance) | fixed | 1–8 | advantage | MINPACK (Rust) | 8 / 16 | 100% vs 100% | 2.85× [2.41, 3.24] |
| Electrical physics (measured impedance) | fixed | 9–32 | unverified | Ceres C++ autodiff, Cholesky | 4 / 8 | 100% vs 100% | – |
| Electrical physics (measured impedance) | competitive | 1–8 | advantage | MINPACK (Rust) | 5 / 10 | 100% vs 100% | 3.00× [2.49, 3.45] |
| Electrical physics (measured impedance) | competitive | 9–32 | advantage | GSL LM (native) | 8 / 16 | 69% vs 38% | – |
| Soil physics (Hohenbrink retention) | competitive | 1–8 | advantage | GSL LM (native) | 80 / 160 | 91% vs 95% | 4.47× [4.09, 4.86] |
| Chemistry (XPS spectra) | competitive | 1–8 | advantage | MINPACK (Rust) | 35 / 70 | 66% vs 70% | 3.59× [3.30, 3.91] |
| Chemistry (XPS spectra) | competitive | 9–32 | advantage | MINPACK (Rust) | 84 / 168 | 25% vs 7% | – |
| Chemistry (XPS spectra) | competitive | 33–100 | unsolved | Ceres C++ autodiff, Cholesky | 7 / 14 | 0% vs 0% | – |
<!-- /generated -->

Read the success rates first. For soil retention, native GSL solved 95% of starts against
symbfitrs' 91%, inside the 5-point margin, so the 4.5× time ratio decides it. For XPS with
9–32 parameters, even the better result reached the strict target only 25% of the time.
These results describe the tested datasets, starts and time limits.

## Runtime and success map

<img alt="Runtime and success at the strict target by problem structure and parameter count, in four panels. Parameter recovery: small dense mixed at p 1–8 (faster, but fewer noisy fits recovered than native GSL), small dense advantage at 9–32, separable advantage at p 1–32, parity at 33–250, advantage at 251–5,000 and unsolved above, structured advantage at p 1–100. Fixed reference loss: small dense advantage at p 1–8 and parity at 9–32, separable advantage at p 1–100, parity at 101–500, advantage at 501 and above (above 5,000 not reliable, see below), structured advantage at p 1–32. Best found: small dense and structured advantage at p 1–32, structured unsolved at 33–100. Loss target only, from before the split: structured and large dense disadvantage from p 101 against L-BFGS-B, sparse advantage at p 33–250 and disadvantage from 251, large observation counts disadvantage at p 1–8 and advantage at 9–32, batched throughput unsettled at p 1–8, advantage at 9–32 and parity at 33–100, and separable with no strong rival (older runs)." src="competitive/runtime-map.svg">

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
  was 3.4–28× faster on dense problems with 101–5,000 parameters and 1.7–13× faster
  on structured problems with 33–5,000. The derivative implementation changed the
  outcome, so use the derivatives you would actually deploy.
- **Very large separable models.** At 5,200 parameters, variable projection finished the
  exponential mixtures within 60 s. symbfitrs, with the unreleased kernels, reached the target early
  but ran about 26 s past that budget, and on slower machines is killed.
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
- **Explore a trade-off.** In the 0.4.0 soil data, 13 of the 15 missed starts above were
  displaced from the initial estimate. Compare convergence traces from both starts on
  the same samples to see where the fits diverge.
- **Fix a stopping rule.** On the noise audit's recovery problems, symbfitrs reaches the
  strict parameter target on 85% against native GSL's 98%, while running 6.0× faster. On
  the misses it reports convergence after a median of 17 evaluations, typically 1.2–3×
  outside the 1e-6 parameter tolerance, where GSL takes 38 and gets there. A noisy sample
  has a nonzero optimum loss, which noise-free problems never test. Compare when each
  solver stops on the same samples.
- **Investigate a limit.** R7 measured about 12 µs of extra time per step on small dense
  fits. A trace with and without the benchmark's indicator columns could separate
  harness costs from solver costs.

[Add a use case](competitive/methodology.md#adding-an-application) ·
[Read the experiments](competitive/methodology.md#experiments-and-findings) ·
[Inspect the evidence register](competitive/register.csv)
