# Many curves of one equation: `empirical_bayes`

```python
eb = symbfitrs.empirical_bayes("a*exp(-k*x) + c", [(x1, y1), (x2, y2), ...])
eb.params, eb.mean, eb.cov  # shrunken fits, and the population prior they share
```

<picture><source media="(prefers-color-scheme: dark)" srcset="benchmark-eb-dark.png"><img alt="Error of the fitted curves against points per curve for three synthetic equations and against training trials for 300 Stringer 2019 V1 cells. On the synthetic suites empirical_bayes is within 10 percent of fits under the true prior at 10 to 50 points and 10 to 40 percent below one fit per curve; with 6 points on the Gaussian peak every method but the true prior fails; on the Stringer cells one pooled fit is best below 50 trials and all per-cell methods agree from 100 trials" src="benchmark-eb-light.png"></picture>

`empirical_bayes` fits every curve, estimates a Gaussian population prior from the fits (Laplace-approximation EM) and refits each curve to its MAP estimate under it. `bench/eb.py` scores it on accuracy rather than speed: synthetic populations with known truth (200 curves per setting, three repeats; error of the fitted function on a dense grid, in units of the noise variance) and 300 V1 cells of Stringer et al. (2019) fitted on 12 to 400 trials and scored on held-out trials. Against one fit per curve (symbfitrs or SciPy `curve_fit`), one pooled fit, classic two-stage empirical Bayes (shrinking the independent estimates by their standard errors) and fits under the true prior:

- Short, noisy synthetic curves: 10–40% lower error than one fit per curve (most at 6–10 points), within 10% of the true-prior bound from 10 points on, and below two-stage empirical Bayes everywhere it works.
- Where the data cannot tell shapes apart (a Gaussian peak seen at 6 points 2 apart: a tall narrow peak between the points fits as well as the true one) every method but the true prior fails, and the prior learned from the data can make it worse.
- Stringer cells: with 12–25 trials one pooled fit beats every per-cell method; `init="pooled"` (prior, starts and noise from that pooled fit) recovers part of the gap; from 100 trials all per-cell methods match the fit on all trials.

<picture><source media="(prefers-color-scheme: dark)" srcset="benchmark-eb-stringer-dark.png"><img alt="Held-out error against training trials for all ten candidate Stringer equations on 150 cells. One pooled fit is best at 12 to 50 trials for nine or ten of the ten equations; empirical_bayes keeps per-cell fits near 1.5 to 2 times the all-trials error where one symbfitrs fit per cell reaches up to over 50; at 100 trials empirical_bayes with init=pooled is best for seven equations, and at 400 trials every per-cell method matches the all-trials fit" src="benchmark-eb-stringer-light.png"></picture>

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

Reproduce with:

```bash
uv run python -m bench.eb run && uv run python -m bench.eb figure
```
