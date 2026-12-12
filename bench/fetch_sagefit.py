"""Clone the optional SAGE-Fit research code with uv run -m bench.fetch_sagefit."""

import subprocess
from pathlib import Path

from .prepare import OUT

URL = "https://github.com/CAS-CLab/SAGE-Fit.git"
COMMIT = "870237c423e9310a5e90b37677f49e464423cbf4"


def checkout(dest: Path) -> None:
    if dest.exists() or dest.is_symlink():
        # Never let git -C walk up to the enclosing symbfitrs checkout.
        if dest.is_symlink() or not (dest / ".git").exists():
            raise SystemExit(f"{dest} is not a SAGE-Fit clone. Move it aside and retry.")
        origin = subprocess.run(
            ["git", "-C", str(dest), "config", "--local", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
        )
        if origin.returncode or origin.stdout.strip().removesuffix(".git") != URL.removesuffix(
            ".git"
        ):
            raise SystemExit(f"{dest} must have origin {URL}. Check the remote or move it aside.")
    else:
        subprocess.run(
            ["git", "clone", "--quiet", "--filter=blob:none", URL, str(dest)], check=True
        )
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", COMMIT], check=True)


if __name__ == "__main__":
    checkout(OUT / "sagefit")
    print(f"  data/external/sagefit @ {COMMIT[:10]}")
