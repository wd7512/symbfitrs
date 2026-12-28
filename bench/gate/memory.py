"""Peak memory of the two builds, per scenario, each in a fresh worker. It only reports,
except under ``Gate: memory``, whose claim ``claim`` judges (DECISIONS_0_3_0.md §6.12).

The number is the worker's peak resident size (``VmHWM``), read from outside once its fits
are done, so it holds Python and numpy (about 33 MB) under what the fits add.
"""

import statistics
import tempfile
from pathlib import Path

from .policy import POLICY
from .workers import ask, worker, write_cases

REPEATS = 5


def _size(case) -> int:
    return int(case["id"].split("/")[2].split("-")[0][1:])


def _area(name, cases):
    return [case for case in cases if case["id"].startswith(f"area/{name}/")]


def scenarios(cases: list[dict]) -> dict[str, tuple[list[dict], int, int]]:
    """From a stage's timed cases: (cases, threads, copies of each) by name."""
    dense = _area("large_dense", cases)
    return {
        "import": ([], 1, 0),
        "small_serial": (_area("bounds", cases) + _area("default_start", cases), 1, 200),
        "small_queue8": (_area("bounds", cases), 8, 100),
        "medium_queue8": ([c for c in dense if _size(c) <= 320], 8, 4),
        "sparse_queue8": (_area("sparse", cases), 8, 3),
        "large_dense": ([c for c in dense if _size(c) == 1000], 1, 1),
        "large_n": ([c for c in _area("large_n", cases) if len(c["y"]) >= 50_000], 1, 1),
        "large_n_queue8": (_area("large_n", cases), 8, 3),
    }


def peak_mb(python, casefile: Path, threads: int, copies: int) -> float:
    with worker(python, casefile) as proc:
        ask(proc, f"peak {threads} {copies}")
        status = Path(f"/proc/{proc.pid}/status").read_text()
    return int(status.split("VmHWM:")[1].split()[0]) / 1024


def measure(base_python, cand_python, cases: list[dict]) -> dict[str, dict[str, float]]:
    """``{scenario: {"base": MB, "cand": MB}}``, the median of ``REPEATS`` fresh workers."""
    out = {}
    with tempfile.TemporaryDirectory(prefix="symbfitrs-gate-") as tmp:
        for name, (rows, threads, copies) in scenarios(cases).items():
            casefile = write_cases(rows, Path(tmp) / f"{name}.json")
            seen = {"base": [], "cand": []}
            for _ in range(REPEATS):
                for side, python in (("base", base_python), ("cand", cand_python)):
                    seen[side].append(peak_mb(python, casefile, threads, copies))
            out[name] = {side: statistics.median(v) for side, v in seen.items()}
    return out


def claim(memory: dict) -> list[str]:
    """Why a ``Gate: memory`` PR's claim fails: a scenario must fall beyond the runners'
    noise, and none may rise beyond it ([memory] in policy.toml)."""
    limit = POLICY["memory"]
    fell, rose = [], []
    for name, m in memory.items():
        saved = m["base"] - m["cand"]
        if saved >= limit["floor_mb"] and saved >= limit["fall"] * m["base"]:
            fell.append(name)
        if -saved > limit["floor_mb"] and -saved > limit["rise"] * m["base"]:
            rose.append(f"memory rose in {name}: {m['base']:.1f} -> {m['cand']:.1f} MB")
    if not fell:
        rose.append(
            f"memory mode needs a scenario to use {limit['fall']:.0%} and "
            f"{limit['floor_mb']} MB less"
        )
    return rose


def table(memory: dict) -> list[str]:
    """Markdown lines."""
    return [
        "",
        "Peak memory, MB:",
        "",
        "| Scenario | Base | Candidate | Ratio |",
        "| --- | ---: | ---: | ---: |",
        *(
            f"| {name} | {m['base']:.1f} | {m['cand']:.1f} | {m['cand'] / m['base']:.2f} |"
            for name, m in memory.items()
        ),
    ]
