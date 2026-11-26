"""Download external benchmark data into data/external/ (git-ignored).

  nist             27 NIST StRD .dat files from itl.nist.gov (public domain)
  fitbenchmarking  FitBenchmarking problem files (BSD-3), pinned commit
  sagefit          SAGE-Fit code & Structure-Progress Bank data, pinned commit
  edgar            Stringer et al. (2019) drifting-gratings recording (figshare, 860 MB,
                   SHA-256 pinned) -> data/external/edgar/tuning.npz via edgar-deepseek's
                   own cell selection and fit trials (needs an edgar-deepseek checkout:
                   --edgar-repo PATH, default ~/Repos/edgar-deepseek)

Usage: uv run python scripts/fetch_benchmarks.py [nist] [fitbenchmarking] [sagefit] [edgar]
                                                 [--edgar-repo PATH]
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


EDGAR_URL = "https://ndownloader.figshare.com/files/15479246"
EDGAR_FILE = "gratings_drifting_GT1_2019_04_12_1.npy"


def fetch_edgar(edgar_repo: Path) -> None:
    """Reuse edgar-deepseek's copy of the recording if present, else download it; then export
    the cells with edgar's own preparation (checksum verified there before unpickling)."""
    if not (edgar_repo / "src" / "edgar_study").is_dir():
        sys.exit(f"edgar-deepseek checkout not found at {edgar_repo} (use --edgar-repo)")
    dest = OUT / "edgar"
    dest.mkdir(parents=True, exist_ok=True)
    rec = edgar_repo / "data" / EDGAR_FILE
    if not rec.exists():
        rec = dest / EDGAR_FILE
        if not rec.exists():
            print(f"  downloading {EDGAR_URL} (860 MB)")
            urllib.request.urlretrieve(EDGAR_URL, rec)
    cmd = [
        "uv", "run", "--project", str(edgar_repo), "python", "-I",
        str(ROOT / "scripts" / "export_edgar.py"),
        "--dataset", str(rec), "--out", str(dest / "tuning.npz"),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, env={**__import__("os").environ, "JAX_PLATFORMS": "cpu"})


def main(argv: list[str]) -> None:
    edgar_repo = Path.home() / "Repos" / "edgar-deepseek"
    if "--edgar-repo" in argv:
        i = argv.index("--edgar-repo")
        edgar_repo = Path(argv[i + 1]).expanduser()
        argv = argv[:i] + argv[i + 2 :]
    which = argv or ["nist", "fitbenchmarking", "sagefit"]
    for key in which:
        print(f"fetching {key}")
        if key == "nist":
            fetch_nist()
        elif key == "edgar":
            fetch_edgar(edgar_repo)
        else:
            fetch_repo(key)


if __name__ == "__main__":
    main(sys.argv[1:])
