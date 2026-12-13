"""Prepare external benchmark data into data/external/ (git-ignored).

  nist             27 NIST StRD .dat files from the bundled Ceres snapshot (public domain)
  fitbenchmarking  FitBenchmarking problem files (BSD-3), pinned commit
  stringer2019     Stringer et al. (2019) V1 drifting-gratings recording (figshare, CC BY-NC 4.0,
                   processed arrays, SHA-256 pinned) -> data/external/stringer2019/gratings.npz
  soil_retention   Hohenbrink et al. (2023) measured retention CSV (CC BY 4.0, SHA-256 pinned)
                   -> data/external/soil_retention/RetMeas.csv
  ecoli_growth     E. coli growth prepared arrays (CC BY 4.0 dataset, bundled bytes pinned)
                   -> data/external/ecoli_growth/growth.npz
  xps_spectra      Shinotsuka et al. XPS prepared spectra + manifest (CC BY 4.0, zip pinned)
                   -> data/external/xps_spectra/

PSTR (Hansen 1999) is deliberately absent: no licence is stated for its archive, so it
stays fetched-only via bench.fetch_pstr and is never bundled here.

With no arguments, prepare all bundled inputs offline.
Usage: uv run -m bench.prepare [nist] [fitbenchmarking] [stringer2019] [soil_retention]
       [ecoli_growth] [xps_spectra]
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external"

# See fixtures/README.md for upstream revisions and reproduction commands.
FIXTURES = Path(__file__).with_name("fixtures")
DIGESTS = {
    "stringer2019": "d8233cf79ab2b927bbd8a74b89814f99e6cd1ed59b2537f3adcdc3504d9a69e1",
    "nist": "4f58d6d58bd6a28c93ec22eed196a495faba951681a981da536e6c58132ef4ef",
    "fitbenchmarking": "cc76de83d0cbbc730f3625161c0893662262ee1da39b045c8d8eac64620515ff",
    "soil_retention": "f1a9e6a577c6f9705ae25353ce002b3026ab4b10a3eaf038ef2fce0ffc2efa06",
    "ecoli_growth": "a3cb101373c58c62e4bb16a67b4dd45fccaf465ae3d3e83572ae9002b09edb8a",
    "xps_spectra": "cbce00eca633774f32711037f2f52ef9c8144fd6e9553ee6782d8d5b9942bba8",
}
# key -> (fixture file under bench/fixtures/, path under data/external/ to restore).
# A .zip fixture extracts into the destination directory; anything else is copied onto it.
FILES = {
    "stringer2019": ("stringer2019.npz", "stringer2019/gratings.npz"),
    "nist": ("nist.zip", "nist"),
    "fitbenchmarking": ("fitbenchmarking.zip", "fitbenchmarking"),
    "soil_retention": ("soil_retention.csv", "soil_retention/RetMeas.csv"),
    "ecoli_growth": ("ecoli_growth.npz", "ecoli_growth/growth.npz"),
    "xps_spectra": ("xps_spectra.zip", "xps_spectra"),
}


def unpack(key: str) -> None:
    """Restore the exact configured problems, without a repository clone."""
    filename, relative = FILES[key]
    archive = FIXTURES / filename
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != DIGESTS[key]:
        raise SystemExit(f"{archive}: fixture checksum mismatch")
    destination = OUT / relative
    if filename.endswith(".zip"):
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(archive, destination)


def main(argv: list[str]) -> None:
    which = argv or list(DIGESTS)
    for key in which:
        print(f"preparing {key}")
        if key not in DIGESTS:
            raise SystemExit(f"unknown dataset: {key}")
        unpack(key)


if __name__ == "__main__":
    main(sys.argv[1:])
