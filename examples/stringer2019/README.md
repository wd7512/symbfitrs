# Stringer et al. (2019): how reliable are tuning-curve fits?

This example uses symbfitrs to test how reliable published-style analyses of orientation tuning are: which equations, which fitters, and which claims about their parameters the data actually support.

**Data.** The drifting-gratings recording of Stringer, Michaelos & Pachitariu (2019). The notebook downloads it from figshare and checks its checksum. It is 860 MB and is stored under `data/`, which git ignores.

> Stringer C, Michaelos M, Pachitariu M (2019). High precision coding in visual cortex. *bioRxiv* 679324. Recording: figshare, file 15479246 (CC BY-NC 4.0).

**Context.** Recent work on the same recording proposes that V1 orientation tuning is *peakier* than a Gaussian, modelled with a generalised Gaussian whose exponent p sets the peak shape:

> Preprint: *(title and authors to be added)*, bioRxiv [10.1101/2025.11.12.688086](https://www.biorxiv.org/content/10.1101/2025.11.12.688086v3).

The related equation-discovery code, [EDGAR](https://github.com/reillytilbury/EDGAR), fits candidate equations with Adam in JAX: `optax.adam`, learning rate 3e-3, up to 1,000 steps, keeping the best training loss. The "paper" model in this notebook is the generalised Gaussian (BZ15 model) from the analysis notebook this example started from. That notebook fitted with Adam and early stopping on held-out data.

## Why this example exists

Speed is not the main point. **Research claims about fitted parameters need the fits to be checked**, and symbfitrs makes those checks possible:

1. **Converged fits make the result a property of the data.** The default fitter, Levenberg–Marquardt, runs to an optimum. With early-stopped Adam, a cell's fitted exponent moves by a median of 0.57 when only its *starting* value changes from 1.5 to 3; run to its step limit, Adam moves by 0.002. So the start-dependence comes from the stopping rule (section 8).
2. **Fast fits make the reliability checks affordable.** The notebook runs split halves, multi-start, start-sensitivity and bootstrap analyses, which together take over 20,000 fits. The default fitter matches Adam's result to within 1% in 86% of fits and takes about 17 times less time.
3. **The outcome is a claim with a stated reliability.** For each parameter the notebook reports how reproducible it is, and for the exponents it reports which cells can be called non-Gaussian and the population's typical value with an interval.

## Findings

* **Equation.** The 5-parameter double Gaussian is the most reproducible. Its parameters keep their ranking across cells between data halves (Spearman 0.88–0.96). The richer equations predict held-out trials only about 1% better.
* **The paper model needs bounds.** Unbounded, 29% of cells fit a negative amplitude. Bounded, it predicts best, but its parameters reproduce poorly (rank agreement 0.14–0.66).
* **Exponents.**
  * The population-level claim holds: the typical cell's stronger peak has p ≈ **1.55** (95% interval 1.40–1.73), which is peakier than a Gaussian.
  * Per-cell exponents are not measurable from this recording. The median bootstrap 95% interval is 2.5 wide, and 76% of cells are consistent with p = 2.
  * Per-cell exponent histograms, and the early-stopped fits behind them, should not be used for claims.

Key figures are in `figures/`. Every number above comes from the executed notebook.

## Not a like-for-like reproduction

* **Adam settings.** This notebook's Adam runs use learning rate 1e-2 and 3,000 steps. EDGAR uses 3e-3 for 1,000 steps, keeping the best training loss.
* **Early stopping.** Section 8 re-implements the two-validation-set procedure on trials, not angle bins. Neither run is a numerically exact copy of the published fits.
* **Cells.** The selection matches EDGAR's thresholds: active on more than 40% of trials, concentration above 0.55. But each cell uses all of its trials, not only its active ones.
* **Not compared with the preprint.** The notebook does not compare against the preprint's reported numbers.
* **Scope.** One recording, 80 strongly tuned cells, and one random split per cell.

## Running it

```bash
pip install symbfitrs numpy pandas matplotlib jupyter
```

```bash
jupyter notebook stringer_fit_reliability.ipynb
```

* **Run time.** The first run downloads the data and does all the fits, which takes about 40 minutes on 4 cores. Results are cached in `data/external/stringer2019/`, so later runs take a few minutes.
* **Code.** All the code is in `reliability_helpers.py`. The notebook is the narrative.
