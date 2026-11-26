"""Download external benchmark data into data/external/ (git-ignored).

  nist             27 NIST StRD .dat files from itl.nist.gov (public domain)
  fitbenchmarking  FitBenchmarking problem files (BSD-3), pinned commit
  sagefit          SAGE-Fit code & Structure-Progress Bank data, pinned commit

Usage: uv run python scripts/fetch_benchmarks.py [nist] [fitbenchmarking] [sagefit]
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external"
REPOS = {
    "fitbenchmarking": (
        "https://github.com/fitbenchmarking/fitbenchmarking.git",
        "c894cdafc67581c11877f45ebb62182dd833889e",
    ),
    "sagefit": (
        "https://github.com/CAS-CLab/SAGE-Fit.git",
        "870237c423e9310a5e90b37677f49e464423cbf4",
    ),
}


def fetch_nist() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from nlfit_mde.benchmarks.nist import NAMES, URL

    dest = OUT / "nist"
    dest.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        target = dest / f"{name}.dat"
        if target.exists():
            continue
        req = urllib.request.Request(URL.format(name=name), headers={"User-Agent": "nlfit-mde"})
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - fixed https URL
            target.write_bytes(r.read())
        print(f"  {target.relative_to(ROOT)}")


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
    which = argv or ["nist", "fitbenchmarking", "sagefit"]
    for key in which:
        print(f"fetching {key}")
        fetch_nist() if key == "nist" else fetch_repo(key)


if __name__ == "__main__":
    main(sys.argv[1:])
