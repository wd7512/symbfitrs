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
