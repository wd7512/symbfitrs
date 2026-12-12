"""Prepare external benchmark data into data/external/ (git-ignored).

  nist             27 NIST StRD .dat files from the bundled Ceres snapshot (public domain)
  fitbenchmarking  FitBenchmarking problem files (BSD-3), pinned commit
  sagefit          SAGE-Fit code & Structure-Progress Bank data, pinned commit
  stringer2019     Stringer et al. (2019) V1 drifting-gratings recording (figshare, CC BY-NC 4.0,
                   processed arrays, SHA-256 pinned) -> data/external/stringer2019/gratings.npz

With no arguments, prepare all bundled inputs offline. Only explicit sagefit uses Git.
Usage: uv run python -m bench.fetch [nist] [fitbenchmarking] [sagefit] [stringer2019]
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external"
REPOS = {
    "sagefit": (
        "https://github.com/CAS-CLab/SAGE-Fit.git",
        "870237c423e9310a5e90b37677f49e464423cbf4",
    ),
}


# See fixtures/README.md for upstream revisions and reproduction commands.
FIXTURES = Path(__file__).with_name("fixtures")
DIGESTS = {
    "stringer2019": "d8233cf79ab2b927bbd8a74b89814f99e6cd1ed59b2537f3adcdc3504d9a69e1",
    "nist": "4f58d6d58bd6a28c93ec22eed196a495faba951681a981da536e6c58132ef4ef",
    "fitbenchmarking": "cc76de83d0cbbc730f3625161c0893662262ee1da39b045c8d8eac64620515ff",
}


def unpack(key: str) -> None:
    """Restore the exact configured problems, without a repository clone."""
    suffix = "npz" if key == "stringer2019" else "zip"
    archive = FIXTURES / f"{key}.{suffix}"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGESTS[key]:
        raise SystemExit(f"{archive}: fixture checksum mismatch")
    if key == "stringer2019":
        (OUT / key).mkdir(parents=True, exist_ok=True)
        copyfile(archive, OUT / key / "gratings.npz")
        return
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(OUT / key)


def fetch_repo(key: str) -> None:
    url, commit = REPOS[key]
    dest = OUT / key
    if not dest.exists():
        subprocess.run(
            ["git", "clone", "--quiet", "--filter=blob:none", url, str(dest)], check=True
        )
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", commit], check=True)
    print(f"  {dest.relative_to(ROOT)} @ {commit[:10]}")


def main(argv: list[str]) -> None:
    which = argv or list(DIGESTS)
    for key in which:
        print(f"preparing {key}")
        if key == "nist-pinned":
            unpack("nist")
        elif key in DIGESTS:
            unpack(key)
        elif key == "sagefit":
            fetch_repo(key)
        else:
            raise SystemExit(f"unknown dataset: {key}")


if __name__ == "__main__":
    main(sys.argv[1:])
