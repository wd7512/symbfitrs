# Stringer et al. (2019): how reliable are tuning-curve fits?

This example uses symbfitrs to test how reliable published-style analyses of orientation tuning are: which equations, which fitters, and which claims about their parameters the data actually support.

**Data.** The drifting-gratings recording of Stringer, Michaelos & Pachitariu (2019). The notebook downloads it from figshare and checks its checksum. It is 860 MB and is stored under `data/`, which git ignores.

> Stringer C, Michaelos M, Pachitariu M (2019). High precision coding in visual cortex. *bioRxiv* 679324. Recording: figshare, file 15479246 (CC BY-NC 4.0).

**Context.** Tilbury et al. used LLM-driven equation discovery ([EDGAR](https://github.com/reillytilbury/EDGAR)) on this recording:

> Tilbury R, Kwon D, Haydaroğlu A, Ratliff J, Schmutz V, Carandini M, Miller K, Stachenfeld K, Harris KD (2025). AI-discovered tuning laws explain neuronal population code geometry. *bioRxiv* [10.1101/2025.11.12.688086](https://doi.org/10.1101/2025.11.12.688086) (v3).

* **The model.** The winning equation is the sum of two asymmetric generalised-Gaussian peaks, b + Σᵢ Aᵢ exp(−½ (|θ − φᵢ| / σᵢ±)^pᵢ), with 11 parameters per cell. This notebook's "paper" model is the same equation, with the second peak's centre written as φ₁ + π + δ.
* **The claim.** The exponent p sets the peak shape: p < 2 is "peaky". The preprint reports that fitted min(p₁, p₂) is "centered around 1" (its Fig. 3d). This is consistent with its other finding, that the population eigenspectrum follows a power law with exponent ≈ 4, since theory gives 2(p + 1).
* **How it was fitted.** Adam, started from an AI-generated parameter estimator. For the scientific fits, the starting p is estimated from the half-height and quarter-height widths. Fitting stops when the validation error stops improving, then reruns for that many steps on training plus validation data. This is the procedure that section 8 tests.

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
  * Per-cell exponent histograms, such as the preprint's Fig. 3d, show the shape of the population, not measurements of individual cells. Early-stopped fits partly return their starting exponent.

Key figures are in `figures/`. Every number above comes from the executed notebook.

## Not a like-for-like reproduction

* **Early stopping.** Section 8 follows the preprint's procedure: validation-based stopping, then a refit on training plus validation data. It differs in two ways:
  * it uses learning rate 1e-2 and up to 3,000 steps, where EDGAR's code uses `optax.adam` at 3e-3 for up to 1,000;
  * its starting exponents are fixed (1.5, 2 or 3). The preprint uses an exponent estimated from each tuning curve, so its early-stopped values are pulled toward that estimate rather than toward a fixed number.
* **Cells.** The preprint uses concentration ≥ 0.4 and activity ≥ 0.4. This notebook uses the stricter thresholds in EDGAR's code (concentration > 0.55, activity > 0.4) and samples 80 cells, using all of each cell's trials.
* **The exponent's value.** The two estimates differ. The preprint's per-cell min(p) is centred around 1. Here, the start-independent fits put the population median of min(p) at about 1.45–1.65, and the stronger peak's typical exponent at 1.55 (1.40–1.73).
  * Both estimates are below 2, so the qualitative claim agrees.
  * The difference could come from the starting points, early stopping, cell selection, or the weaker peak's poorly determined exponent entering the minimum.
  * This notebook does not resolve which. A preprint-style rerun would use its cell thresholds and its estimated starting exponents.
* **The eigenspectrum is not repeated here.** The preprint's population evidence (eigenspectrum exponent ≈ 4) does not depend on single-cell fits, and this notebook does not re-examine it.
* **Scope.** One recording, 80 strongly tuned cells, and one random split per cell.

## Running it

This notebook reproduces a 0.1.x analysis that uses the built-in Adam solver and empirical Bayes. Use the published v0.1.3 package for these historical results.

```bash
pip install 'symbfitrs==0.1.3' numpy pandas matplotlib jupyter
```

```bash
jupyter notebook stringer_fit_reliability.ipynb
```

* **Run time.** The first run downloads the data and does all the fits, which takes about 40 minutes on 4 cores. Results are cached in `data/external/stringer2019/`, so later runs take a few minutes.
* **Code.** All the code is in `reliability_helpers.py`. The notebook is the narrative.
