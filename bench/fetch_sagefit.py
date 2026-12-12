"""Clone the optional SAGE-Fit research code with uv run -m bench.fetch_sagefit."""

import subprocess

from .prepare import OUT, ROOT

URL = "https://github.com/CAS-CLab/SAGE-Fit.git"
COMMIT = "870237c423e9310a5e90b37677f49e464423cbf4"


if __name__ == "__main__":
    dest = OUT / "sagefit"
    if not dest.exists():
        subprocess.run(
            ["git", "clone", "--quiet", "--filter=blob:none", URL, str(dest)], check=True
        )
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", COMMIT], check=True)
    print(f"  {dest.relative_to(ROOT)} @ {COMMIT[:10]}")
