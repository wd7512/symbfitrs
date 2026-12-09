"""Start gate v2 workers in a build's venv and talk to them."""

import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

WORKER = Path(__file__).with_name("worker.py")
THREAD_ENV = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1")


def write_cases(rows, path: Path) -> Path:
    path.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")))
    return path


@contextmanager
def worker(python, casefile: Path):
    with subprocess.Popen(
        [str(python), "-I", str(WORKER), str(casefile)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ | THREAD_ENV,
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
