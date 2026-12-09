"""Install the actual baseline and candidate wheels in separate environments."""

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from packaging.utils import parse_wheel_filename


def download_published(directory: Path) -> Path:
    with urllib.request.urlopen(
        f"https://pypi.org/pypi/symbfitrs/{os.environ['BASE_VERSION']}/json", timeout=30
    ) as response:
        files = json.load(response)["urls"]

    def compatible(item):
        if item["packagetype"] != "bdist_wheel":
            return False
        tags = parse_wheel_filename(item["filename"])[-1]
        return any(
            tag.abi == "abi3"
            and tag.platform.startswith("manylinux")
            and tag.platform.endswith("_x86_64")
            for tag in tags
        )

    (file,) = [entry for entry in files if compatible(entry)]
    with urllib.request.urlopen(file["url"], timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != file["digests"]["sha256"]:
        raise ValueError("published wheel checksum mismatch")
    path = directory / file["filename"]
    path.write_bytes(content)
    return path


def install(wheel, environment):
    import numpy
    import tqdm

    subprocess.run(["uv", "venv", "--python", sys.executable, str(environment)], check=True)
    python = environment / "bin/python"
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            str(wheel),
            f"numpy=={numpy.__version__}",
            f"tqdm=={tqdm.__version__}",
        ],
        check=True,
    )


def main():
    directory, artifacts = map(Path, sys.argv[1:])
    directory.mkdir(parents=True, exist_ok=True)
    (candidate,) = artifacts.glob("*.whl")
    baseline = download_published(directory)
    install(baseline, directory / "base-env")
    install(candidate, directory / "candidate-env")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"base_bytes={baseline.stat().st_size}", file=output)
        print(f"cand_bytes={candidate.stat().st_size}", file=output)
        print(f"base_digest={hashlib.sha256(baseline.read_bytes()).hexdigest()}", file=output)
        print(f"cand_digest={hashlib.sha256(candidate.read_bytes()).hexdigest()}", file=output)


if __name__ == "__main__":
    main()
