# symbfitrs

A fast CPU fitter for nonlinear equations, written in Rust, for symbolic regression. `uv pip install symbfitrs` (Linux, macOS), then `symbfitrs.compile("a*exp(-b*x) + c").fit(x, y, budget_ms=5)`, or `symbfitrs.Pool(threads=8).fit_many([(expr, x, y), ...])` for batches.

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-dark.png"><img alt="Share of fits reaching the target against time per fit, one panel per suite at a loose and a strict target. symbfitrs leads every suite: at 1 ms it reaches 100% / 98% on NIST against 87% / 85% for native Ceres with autodiff, and 80% / 78% on the synthetic suite against 48% / 39%; symbfitrs Adam reaches 20-52% of loose targets at the full budget while PyTorch Adam, identical step for step but about 300 times slower per step, reaches almost none" src="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-light.png"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-threads-dark.png"><img alt="Share of symbfitrs fits reaching the target against time per fit with 1 to 5 fits running in parallel, mean of four suites: 72% at 1 ms, 93% at 5 ms and 99% at 25 ms with one at a time; 71%, 89% and 98.5% with five in parallel on four CPUs" src="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-threads-light.png"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-throughput-dark.png"><img alt="Speed-up in clearing a queue of 5,133 fits with 1 to 5 workers: 1.98x with 2 workers, 2.97x with 3, 3.90x with 4 and 4.19x with 5; wall time 139 s with one worker, 33 s with five" src="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-throughput-light.png"></picture>

Five suites (NIST StRD, Moré–Garbow–Hillstrom, FitBenchmarking, Stringer 2019, synthetic up to 99 parameters; SAGE-Fit when fetched), one thread per fit, each suite's loose target on top and strict target below. Each library appears at its best setting: Ceres in C++ with automatic differentiation on the same compiled expressions, with tolerances tightened to 1e-15 (its defaults stop at a relative change of 1e-6); iminuit with `tol=1e-6`; SciPy, GSL, lmfit and Optimistix at their defaults. Solid lines are native with exact derivatives; dashed lines are driven from Python with finite-difference Jacobians, except PyTorch, which differentiates each model with autograd. Both Adams run at the usual defaults (lr 1e-3): symbfitrs's follows `torch.optim.Adam` step for step (`bench/adam_check.py`) at 2.6–180× less time per step. Setup (compiling, building Ceres's problem, PyTorch's first step) is not timed for any solver. More solvers and settings are in `results/<suite>_rust/summary.md`; see `bench/baselines.py`. The second chart reruns symbfitrs through the package with 1 to 5 fits in parallel on a machine with 4 CPUs, on the four suites whose problems are single expressions (not MGH). The third queues 5,133 fits on N workers (100 ms budget each); every fit that settles on its own gives the same loss at every N. All three charts come from one sweep on one machine (an Intel Xeon at 2.3 GHz with 4 CPUs; the single-thread runs pinned to one core), recorded in `docs/benchmark-manifest.json` with the commit and library versions. SAGE-Fit data is Python code the benchmark executes, so fetch only data you trust. The benchmark needs [uv](https://docs.astral.sh/uv/) and [cargo](https://rustup.rs/).


### Many curves of one equation: `empirical_bayes`

```python
eb = symbfitrs.empirical_bayes("a*exp(-k*x) + c", [(x1, y1), (x2, y2), ...])
eb.params, eb.mean, eb.cov  # shrunken fits, and the population prior they share
```

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-eb-dark.png"><img alt="Error of the fitted curves against points per curve for three synthetic equations and against training trials for 300 Stringer 2019 V1 cells. On the synthetic suites empirical_bayes is within 10 percent of fits under the true prior at 10 to 50 points and 10 to 40 percent below one fit per curve; with 6 points on the Gaussian peak every method but the true prior fails; on the Stringer cells one pooled fit is best below 50 trials and all per-cell methods agree from 100 trials" src="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-eb-light.png"></picture>

`empirical_bayes` fits every curve, estimates a Gaussian population prior from the fits (Laplace-approximation EM) and refits each curve to its MAP estimate under it. `bench/eb.py` scores it on accuracy rather than speed: synthetic populations with known truth (200 curves per setting, three repeats; error of the fitted function on a dense grid, in units of the noise variance) and 300 V1 cells of Stringer et al. (2019) fitted on 12 to 400 trials and scored on held-out trials. Against one fit per curve (symbfitrs or SciPy `curve_fit`), one pooled fit, classic two-stage empirical Bayes (shrinking the independent estimates by their standard errors) and fits under the true prior:

- Short, noisy synthetic curves: 10–40% lower error than one fit per curve (most at 6–10 points), within 10% of the true-prior bound from 10 points on, and below two-stage empirical Bayes everywhere it works.
- Where the data cannot tell shapes apart (a Gaussian peak seen at 6 points 2 apart: a tall narrow peak between the points fits as well as the true one) every method but the true prior fails, and the prior learned from the data can make it worse.
- Stringer cells: with 12–25 trials one pooled fit beats every per-cell method; `init="pooled"` (prior, starts and noise from that pooled fit) recovers part of the gap; from 100 trials all per-cell methods match the fit on all trials.

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-eb-stringer-dark.png"><img alt="Held-out error against training trials for all ten candidate Stringer equations on 150 cells. One pooled fit is best at 12 to 50 trials for nine or ten of the ten equations; empirical_bayes keeps per-cell fits near 1.5 to 2 times the all-trials error where one symbfitrs fit per cell reaches up to over 50; at 100 trials empirical_bayes with init=pooled is best for seven equations, and at 400 trials every per-cell method matches the all-trials fit" src="https://raw.githubusercontent.com/wd7512/symbfitrs/main/docs/benchmark-eb-stringer-light.png"></picture>

The same comparison on all ten candidate equations of the Stringer suite, written as that suite writes them (150 cells; `--suites stringer_all`). Across the ten (median over equations of each method's held-out error ÷ the all-trials fit):

| trials | one fit per cell | SciPy, per cell | pooled | two-stage | `empirical_bayes` | `init="pooled"` | best |
|--:|--:|--:|--:|--:|--:|--:|:--|
| 12 | 9.4 | 1.52 | **1.25** | 50 | 1.68 | 1.44 | pooled for 10 of 10 |
| 25 | 1.91 | 1.37 | **1.20** | 2.16 | 1.58 | 1.42 | pooled for 10 of 10 |
| 50 | 1.31 | 1.21 | **1.17** | 1.46 | 1.28 | 1.24 | pooled for 9 of 10 |
| 100 | 1.14 | **1.12** | 1.13 | 1.18 | 1.13 | **1.12** | `init="pooled"` for 7 of 10 |
| 400 | 1.01 | 1.01 | 1.10 | 1.02 | 1.01 | 1.01 | per-cell methods tie |

On real cells with few trials, one shared shape is the safest fit, and `empirical_bayes` is the way to keep per-cell parameters without the blow-ups of one fit per cell (9.4 → 1.44–1.68 at 12 trials); with enough trials per cell it matches or beats the rest.

Put widths and other sign-symmetric or positive parameters on a log scale (`exp(-lw)`); the prior is Gaussian.

```bash
uv sync && uv run python -m bench.fetch nist fitbenchmarking sagefit stringer2019  # 860 MB
for s in nist_strd mgh fitbenchmarking synthetic_scale sagefit_spb stringer2019_gratings; do
  uv run python -m bench run $s && uv run python -m bench run $s --fitter; done
uv run python -m bench.figure
uv run python -m bench.eb run && uv run python -m bench.eb figure  # empirical Bayes
```

MIT licence; downloaded benchmark data keeps its own.
