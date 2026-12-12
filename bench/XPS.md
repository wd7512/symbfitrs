# Optional experimental XPS spectral decomposition

Measured spectra: Longo, Nikolic & Borgschulte, [deep core level hard X-ray
photoelectron spectroscopy for catalyst characterization](https://doi.org/10.1002/sia.7267)
(data: [Zenodo 10.5281/zenodo.10003052](https://doi.org/10.5281/zenodo.10003052)).
The dataset licence is **CC BY 4.0** per the Zenodo record's rights metadata
(verified 2026-12-12; this is the data licence, independent of the article's).
The 34 source CSVs are SHA-256-pinned in `bench/fetch_xps.py` and verified
fail-closed before parsing; run `uv run python -m bench.fetch_xps` to prepare
`data/external/xps_spectra/` (gitignored, nothing redistributed). Each source
file concatenates region blocks (index, sample, region, replicate, then
`energy,intensity` rows); each block becomes one prepared spectrum.

## Selection and eligibility

Only narrow core-level regions are kept: Al1s, Si1s, Al2p, Si2p, O1s, Ni2p
(the 2p spin-orbit doublet plus satellites — genuinely overlapping peaks) and
the Ni2p3 sub-region. Wide surveys (Su1s, 0–5000 eV) and Auger KLL blocks are
excluded: peak decomposition with an affine background applies per narrow
region, not across a 5000 eV survey. The prepared corpus is 47 spectra /
20,347 points (Al1s 7, Si1s 7, Al2p 7, Si2p 7, O1s 11, Ni2p 7, Ni2p3 1;
201–941 points each). The loader drops non-finite rows, averages duplicate
energies (never double-weighting them), keeps spectra with at least 64
distinct energies and non-constant intensity, and sorts stably by energy.
Energy is affinely normalised per spectrum to [-1, 1]; raw intensities and
the best-found reference convention (not certified minima) are preserved.

## Models

Basis: Shinotsuka et al. (2020), [spectral decomposition and BIC model
selection](https://pmc.ncbi.nlm.nih.gov/articles/PMC7476551/), equations 1–4.
Competing peak counts 1, 2, 3, 4, 6, 8 (the paper's BIC candidate set) crossed
with Gaussian, Lorentzian and sum-type pseudo-Voigt
`h·(r·L + (1−r)·G)` peaks sharing centre/HWHM per peak. Counts above the
peaks observed in a region are deliberate redundancy controls: their
near-collinearity is diagnosed, not hidden (below). Unlike the paper, the
background is affine (not the integral Shirley background) and `r` is
unbounded (the paper bounds it in [0, 1] via its prior); heights are
unconstrained. This is a numerical benchmark, not a physically constrained
chemical-state analysis. Parameter counts are 5–26 (single-shape, 2+3K) and
6–34 (pseudo-Voigt, 2+4K); conditionally linear coefficients are the
background (2) plus one height per peak. The default sample is region-stratified
(seed 42: permuted region order, one spectrum per region round-robin), so the
7-spectrum default covers every core region — including the overlapping
Ni2p/Al2p/Si2p doublets — → 126 problems, 252 fits per solver. Prepared
measurements are written with shortest-round-trip float formatting (the
source carries 4 decimals; parsing at any precision is lossless).

Starts are identical across solvers and data-driven: background from outer-5%
medians, centres from prominence-filtered peaks of the smoothed detrended
spectrum (grid-filled between detected peaks), widths measured at half
prominence. The far start perturbs only the nonlinear parameters (centres by
~1 HWHM, log-widths, `r`) — the meaningful perturbation under variable
projection, which eliminates the linear coefficients exactly.

## Identifiability

`jacobian_diagnostics` reports analytic-Jacobian rank and *unscaled*
condition number (raw parameter units, no column scaling — sensitive to
parameterisation scales, a within-suite diagnostic only).
At the estimate starts of the shipped 126 problems all are full-rank; median
unscaled condition ≈ 2.2×10³, 90th percentile ≈ 7.2×10⁴, max ≈ 1.8×10¹² — the tail
quantifies the redundant-peak starts the 6/8-peak models induce. Coincident-
centre starts are flagged rank-deficient by test. Variable projection here
never faces duplicate Gaussian+Lorentzian columns (the pseudo-Voigt is one
combined column per peak); near-collinearity instead appears through
overlapping peaks, which the conditioning report tracks.

## Objective and validation

Loss is normalised mean-square error in raw intensity units (unweighted):

`L(θ) = [ (1/m) Σᵢ (fθ(xᵢ) − yᵢ)² ] / max( (1/m) Σᵢ yᵢ², 1e-12 )`

with success at relative target `t` meaning `L − R ≤ t · max(R, 1e-12)`
against the best-found reference `R` (#235 competitive optimisation; no
certified minima). No smoothing of the fitted data (smoothing is used only
inside start detection). Validation: fetcher + loader counts above, then
`uv run python -m bench run xps_spectra --no-plot` and `--fitter --no-plot`
at the merged head (see PR #231 for tables). Budgets [1, 10, 100, 500, 1000] ms
keep short checkpoints for the 5–18 parameter models while giving the
26–34 parameter pseudo-Voigt models an empirically used upper rung; no
gate, smoke, chart or production-solver changes.
