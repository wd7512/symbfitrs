"""Start gate v2 workers in a build's venv and talk to them."""

import json
import os
import random
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

WORKER = Path(__file__).with_name("worker.py")
THREAD_ENV = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1")


def write_cases(rows, path: Path) -> Path:
    path.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")))
    return path


# Stack alignment follows the size of argv and the environment, so two venv paths of
# different lengths (base-env, candidate-env) gave identical builds a fixed 0.1-0.3% offset.
# A random-length padding variable draws the alignment afresh for every worker, turning that
# offset into pass-to-pass variance (docs/calibration/gate-v2.md).
PAD_LIMIT = 4096
_PAD = random.SystemRandom()


# Where a build's file lands in memory is fixed for as long as the file exists: two builds of
# identical code timed from the same two files read 0.05-0.1% apart for a whole job, and no
# ordering removes it (GATE_V2_VALIDATION.md, "Bias"). A timing pass therefore imports each
# build from a fresh copy of its package, so the placement is drawn again for every pass.
_PACKAGES: dict[str, Path] = {}


def package_dir(python) -> Path:
    """The installed ``symbfitrs`` package directory of a build's venv (not imported)."""
    key = str(python)
    if key not in _PACKAGES:
        out = subprocess.check_output(
            [
                key,
                "-I",
                "-c",
                "import importlib.util, os; "
                "print(os.path.dirname(importlib.util.find_spec('symbfitrs').origin))",
            ],
            text=True,
        )
        _PACKAGES[key] = Path(out.strip())
    return _PACKAGES[key]


def fresh_copy(python, into: Path) -> Path:
    """Copy the build's package into ``into``; a worker given ``into`` imports it from there."""
    into.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(package_dir(python), into / "symbfitrs", ignore=ignore)
    return into


@contextmanager
def worker(python, casefile: Path, env: dict | None = None, package_from: Path | None = None):
    pad = {"SYMBFITRS_GATE_PAD": "x" * _PAD.randrange(PAD_LIMIT)}
    argv = [str(python), "-I", str(WORKER), str(casefile)]
    if package_from is not None:
        argv.append(str(package_from))
    with subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ | THREAD_ENV | pad | (env or {}),
    ) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()


def ask(proc, command: str) -> dict:
    proc.stdin.write(command + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"gate worker exited during {command!r}")
    answer = json.loads(line)
    if "error" in answer:
        raise RuntimeError(answer["error"])
    return answer
