# Fixed runner inputs

From a checkout, run `uv run -m bench.prepare` with the
benchmark dependencies installed. This verifies all six bundled fixtures and restores them
into the ignored `data/external` directory without network access. The `nist`
alias uses the same snapshot. FitBenchmarking includes the four sets selected by
`bench/configs/fitbenchmarking.toml`. Use a separate upstream clone for other sets.

Rebuild from [Ceres](https://github.com/ceres-solver/ceres-solver)
(public-domain NIST StRD files) and [FitBenchmarking](https://github.com/fitbenchmarking/fitbenchmarking)
(BSD-3-Clause, see LICENSE.txt). Run from this directory with both clones available.

```bash
git -C "$CERES" archive --format=zip 85331393dc0dff09f6fb9903ab0c4bfa3e134b01:data/nist > nist.zip
git -C "$FITBENCHMARKING" archive --format=zip c894cdafc67581c11877f45ebb62182dd833889e LICENSE.txt examples/benchmark_problems/{Neutron,Muon,simple_tests,Mantid_System_Test_Data} > fitbenchmarking.zip
unzip -p fitbenchmarking.zip LICENSE.txt > LICENSE.txt
sha256sum *.zip
```

Check the extracted files against the pinned sources before updating DIGESTS in
`bench/prepare.py`. ZIP metadata and compression may vary by Git version.

## Stringer research data

The compressed arrays in `stringer2019.npz` are adapted from Marius Pachitariu,
Michalis Michaelos and Carsen Stringer, [Recordings of ~20,000 neurons from V1 in
response to oriented stimuli](https://doi.org/10.25378/janelia.8279387.v3),
[Figshare file 15479246](https://ndownloader.figshare.com/files/15479246).
These data retain the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
licence and are for noncommercial use only. The repository software licence
does not cover these data.

The existing preprocessing selects 2,110 orientation-tuned cells, keeps the
first 1,712 active trials per cell, and scales each response vector to norm 100.
The archive preserves the original cell IDs, row order and float64 angles and
responses. Sampling still happens in the suite. To rebuild from a local copy
of the original, run from the repository root with the locked NumPy version.

```bash
uv run -m bench.rebuild_stringer "$RECORDING" /tmp/gratings.npz
sha256sum /tmp/gratings.npz
```

The rebuild checks the recording digest before unpickling. Normal preparation
only copies the verified compressed arrays. No raw recording or network is needed.
The separate `uv run -m bench.fetch_sagefit` command explicitly clones an optional
external codebase outside the default benchmark suite.


## Hohenbrink 2023 soil retention (optional empirical pilot)

T. L. Hohenbrink, C. Jackisch, W. Durner, K. Germer, S. C. Iden,
J. Kreiselmeier, F. Leuther, J. C. Metzger, M. Naseri and A. Peters (2023),
[Soil hydraulic characteristics in a wide range of saturation and soil properties](https://doi.org/10.5880/fidgeo.2023.012),
GFZ Data Services. Associated [paper](https://doi.org/10.5194/essd-15-4417-2023).
Dataset documentation specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The measured `RetMeas.csv` is bundled as `soil_retention.csv` in this directory under
that licence (with attribution here) and restored offline by `bench.prepare`; the
original download route below remains the provenance record.

Download the [original 7z archive](https://datapub.gfz-potsdam.de/download/10.5880.FIDGEO.2023.012-Necwzbu/2023-012_Hohenbrink-et-al_DataFiles.7z)
and extract `RetMeas.csv` into `data/external/soil_retention/RetMeas.csv`.
Do not substitute `HydCurves.csv` (which contains model predictions). The default
config verifies the CSV against SHA-256
`f1a9e6a577c6f9705ae25353ce002b3026ab4b10a3eaf038ef2fce0ffc2efa06`.
The archive can be extracted with 7-Zip, for example:

```bash
mkdir -p data/external/soil_retention
curl -fL 'https://datapub.gfz-potsdam.de/download/10.5880.FIDGEO.2023.012-Necwzbu/2023-012_Hohenbrink-et-al_DataFiles.7z' -o /tmp/soil.7z
7z e /tmp/soil.7z -r -o"$PWD/data/external/soil_retention" RetMeas.csv
```

```bash
uv run python -m bench run soil_retention
uv run python -m bench run soil_retention --fitter
```

This opt-in pilot samples up to 100 eligible sample IDs with seed 42. It keeps
finite HyProp and WP4 measured rows, excludes AirEntry derived points and
requires at least eight distinct pF values and nonconstant theta. It uses the
observed pF and theta without rescaling or averaging. It fits two retention
models (van Genuchten and logistic) with two fixed starts each; the proposed
workload is up to 400 fits. References are best-found losses, not certified
parameters. Solvers use retention-only MSE with WP4 dewpoint points carrying
10× term weight (residual multiplier √10; HyProp points weigh 1), the paper's
factor for countering the ~1% share of dewpoint rows — still not the paper's
joint retention/conductivity objective. Shape parameters are log-transformed;
offset and amplitude remain unconstrained. This is not a calibrated gate or
release chart suite. The initial **unweighted** [2026-12-12 validation run](https://github.com/wd7512/symbfitrs/actions/runs/49015141349)
confirmed 572 eligible samples and 111,734 measured points across them, 200
sample/model problems and 400 fits per solver, and passed the loader test and
both runners for the original unweighted objective. [Full results and manifest](https://github.com/wd7512/symbfitrs/actions/runs/49015141349/artifacts/16634033676).
For the weighted objective, use the current configuration and compare only
results from the same weighting and reference set. The original run establishes
data provenance and eligibility, not weighted solver performance. See
[PR #229](https://github.com/wd7512/symbfitrs/pull/229) for weighted validation evidence.
The pilot is not part of the calibrated panel or default release sweep.

## Hansen (1999) investment panel (optional observational pilot)

B. E. Hansen (1999), *Threshold effects in non-dynamic panels*, replication
archive `joe_99m.zip` from https://users.ssc.wisc.edu/~behansen/progs/joe_99.html
(deriving from Hall & Hall pstar data). The archive states **no data licence**;
nothing is redistributed by this repository (see `bench/PSTR.md`).

```bash
uv run python -m bench.fetch_pstr
uv run python -m bench run pstr_investment
uv run python -m bench run pstr_investment --fitter
```

The fetcher verifies the pinned archive SHA-256 and converts `invest.txt`
(565 firms x 15 years) locally; the loader builds the 1974-1987 lagged panel
(16 slopes, 8 firm folds, linear vs smooth-transition models). Observational
data, opt-in pilot only.

## E. coli growth curves

E. coli growth dataset (Figshare, **CC BY 4.0** for the data; see `bench/ECOLI.md`).
The prepared arrays are bundled as `ecoli_growth.npz` in this directory (exact bytes
SHA-256-pinned in `bench/prepare.py`) and restored offline by `bench.prepare`; the
original workbooks remain pinned source-side by `bench.fetch_ecoli`.

```bash
uv run -m bench.prepare ecoli_growth
uv run python -m bench run ecoli_growth
uv run python -m bench run ecoli_growth --fitter
```

## Longo et al. HAXPES spectra (empirical suite)

F. Longo, M. Nikolic and A. Borgschulte, [deep core level hard X-ray
photoelectron spectroscopy for catalyst characterization](https://doi.org/10.1002/sia.7267);
data at [10.5281/zenodo.10003052](https://doi.org/10.5281/zenodo.10003052),
**CC BY 4.0** per the Zenodo record's rights metadata. The prepared spectra and
manifest are bundled as `xps_spectra.zip` in this directory under that licence
(with attribution here) and restored offline by `bench.prepare`; `bench.fetch_xps`
remains the provenance route from the original Zenodo files.

```bash
uv run -m bench.prepare xps_spectra
uv run python -m bench run xps_spectra
uv run python -m bench run xps_spectra --fitter
```

The fetcher downloads the 34 pinned source CSVs, verifies each SHA-256
fail-closed, splits the concatenated region blocks, and writes prepared
`energy_ev,intensity` CSVs plus a checksum manifest into
`data/external/xps_spectra/` (47 narrow core-level spectra, 20,347 points;
surveys and Auger blocks excluded — see `bench/XPS.md`). The pilot samples
7 spectra (seed 42, region-stratified) and fits competing Gaussian/Lorentzian/pseudo-Voigt
peak counts (1, 2, 3, 4, 6, 8; 5–34 parameters) with two starts each —
126 problems, 252 fits per solver. References are best-found losses. This
is not a calibrated gate or release chart suite.

## Measured impedance (physics pilot)

See [impedance source credits and CC BY 4.0 terms](impedance/README.md) and
[model and validation notes](../IMPEDANCE.md). The three small raw files are
bundled with their separate data licence, so smoke and local runs need no
network. Run `uv run python -m bench run impedance --fitter --no-plot`.
