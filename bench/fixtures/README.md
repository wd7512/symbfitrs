# Fixed runner inputs

From a checkout, run `python -m bench.fetch nist-pinned fitbenchmarking` with the
benchmark dependencies installed. This verifies both archives and extracts them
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
`bench/fetch.py`. ZIP metadata and compression may vary by Git version.

Stringer (CC BY-NC 4.0) stays on Figshare. The smoke workflow warms the default
branch cache after a fetcher change or manual dispatch on dev. Gate, charts,
release evidence and smoke share the raw recording and verify its SHA-256 before
deserializing it. A cold cache still needs Figshare. SAGE-Fit is opt-in for CI.
