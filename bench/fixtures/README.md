# Fixed runner inputs

From a checkout, run `uv run -m bench.prepare` with the
benchmark dependencies installed. This verifies all three archives and extracts them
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
Catalogue licence: CC BY 4.0; confirm on the exact download before redistribution.
No data are redistributed by this PR.

Download and extract the original `RetMeas.csv` from the dataset landing page
into `data/external/soil_retention/RetMeas.csv`. Do not substitute `HydCurves.csv`
(which contains model predictions). Record its SHA-256 (e.g.
`shasum -a 256 data/external/soil_retention/RetMeas.csv`) and set the optional
`sha256` in a local copy of the config to verify subsequent runs.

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
parameters. All solvers use unweighted retention-only MSE, not the original
paper's joint weighted objective. Shape parameters are log-transformed;
offset and amplitude remain unconstrained. This is not a calibrated gate or
release chart suite. The source CSV, its hash, actual eligible sample count and
end-to-end numerical performance have not yet been validated in this PR's
authoring environment. Do that before promotion or bundling fixtures.
