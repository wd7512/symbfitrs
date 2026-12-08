"""The package version, from Cargo.toml (pyproject.toml reads it from there).

python .github/version.py            print it; exit 1 if Cargo.lock disagrees
python .github/version.py --notes    print its CHANGELOG.md section; exit 1 if there is none
python .github/version.py --previous print the newest released (v* tag) version below it
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: str) -> dict:
    return tomllib.loads((ROOT / path).read_text())


version = load("Cargo.toml")["package"]["version"]
lock = next(p["version"] for p in load("Cargo.lock")["package"] if p["name"] == "symbfitrs")
if lock != version:
    sys.exit(f"Cargo.lock has {lock}, Cargo.toml {version}: run cargo update --workspace")
if "--previous" in sys.argv:
    tags = subprocess.run(["git", "tag", "-l", "v*"], capture_output=True, text=True, check=True)
    released = [
        tuple(map(int, t[1:].split(".")))
        for t in tags.stdout.split()
        if re.fullmatch(r"v\d+\.\d+\.\d+", t)
    ]
    older = [v for v in released if v < tuple(map(int, version.split(".")))]
    if not older:
        sys.exit(f"no release tag older than {version}")
    print(".".join(map(str, max(older))))
elif "--notes" in sys.argv:
    changelog = (ROOT / "CHANGELOG.md").read_text()
    m = re.search(rf"^## {re.escape(version)} \(.*?\)\n(.*?)(?=^## |\Z)", changelog, re.M | re.S)
    if not m:
        sys.exit(f"CHANGELOG.md has no '## {version} (YYYY-MM-DD)' section")
    print(m.group(1).strip())
else:
    print(version)
