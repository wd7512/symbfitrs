"""Peak memory of the two builds, per scenario, each in a fresh worker. It only reports,
except under ``Gate: memory``, whose claim ``claim`` judges (DECISIONS_0_3_0.md §6.12).

The number is the worker's peak resident size (``VmHWM``), read from outside once its fits
are done, so it holds Python and numpy (about 33 MB) under what the fits add. The queues
on several threads and the million-point fits are timed too, from outside: the speed gate
times neither, and both could trade time for memory.
"""

import statistics
import tempfile
import time
from pathlib import Path

from .policy import POLICY
from .workers import ask, worker, write_cases

REPEATS = 5


def _size(case) -> int:
    return int(case["id"].split("/")[2].split("-")[0][1:])


def _area(name, cases):
    return [case for case in cases if case["id"].startswith(f"area/{name}/")]


# Single fits of a million points, on models people fit to instrument and image data:
# name, expression, variables, parameters, start.
LARGE = (
    ("decay", "a*exp(-b*t) + c*exp(-d*t) + e", ("t",), "abcde", [1.6, 0.7, 1.3, 3.0, 0.1]),
    (
        "image",
        "a*exp(-((u - m)^2 + (v - n)^2)/(2*s^2)) + c",
        ("u", "v"),
        "amnsc",
        [1.5, 0.0, 0.0, 1.0, 0.0],
    ),
    ("sine", "a*sin(w*t + p) + c", ("t",), "awpc", [1.2, 6.05, 0.4, 0.0]),
    ("dose", "1/(1 + exp(-k*(x - m)))", ("x",), "km", [1.0, 1.5]),
)
POINTS = 1_000_000


def _peaks(make="peaks", count=400, points=500_000):
    """A sum of ``count`` narrow peaks at known centres, two parameters each, which the sparse
    solve fits in little memory if nothing reserves a dense Jacobian."""
    expr = " + ".join(f"h{i}*exp(-((x - {i}.5)/w{i})^2)" for i in range(count))
    names = [f"{kind}{i}" for i in range(count) for kind in "hw"]
    return _large(make, expr, ("x",), names, [1.0, 0.055] * count, points)


def _bounded_peaks():
    """The same kind of sum with bounds on every parameter, which takes the dense solve
    (issue 427)."""
    row = _peaks("few_peaks", 200, 20_000)
    bounds = {name: [0.0, 3.0] if name[0] == "h" else [0.01, 0.5] for name in row["names"]}
    return row | {"id": "memory/bounded_peaks", "options": {"bounds": bounds}}


def _large(name, expr, variables, names, p0, points=None):
    row = {"id": f"memory/{name}", "make": name, "n": points or POINTS, "expr": expr, "p0": p0}
    return row | {
        "variables": list(variables),
        "names": list(names),
        "weights": None,
        "budget_ms": 60_000,
    }


def scenarios(cases: list[dict]) -> dict[str, tuple[list[dict], int, int]]:
    """From a stage's timed cases: (cases, threads, copies of each) by name."""
    dense = _area("large_dense", cases)
    return {
        "import": ([], 1, 0),
        "small_serial": (_area("bounds", cases) + _area("default_start", cases), 1, 200),
        "small_queue8": (_area("bounds", cases), 8, 100),
        "medium_queue8": ([c for c in dense if _size(c) <= 320], 8, 4),
        "sparse_queue8": ([c for c in _area("sparse", cases) if not c.get("later")], 8, 3),
        "large_dense": ([c for c in dense if _size(c) == 1000], 1, 1),
        "large_n": ([c for c in _area("large_n", cases) if len(c["y"]) >= 50_000], 1, 1),
        "large_n_queue8": (_area("large_n", cases), 8, 3),
        "large_sparse": ([_peaks()], 1, 1),
        "bounded_sparse": ([_bounded_peaks()], 1, 1),
    } | {f"million_{row[0]}": ([_large(*row)], 1, 1) for row in LARGE}


def peak(python, casefile: Path, threads: int, copies: int) -> tuple[float, float, list]:
    """One fresh worker's peak MB, the seconds its fits took and their status and loss."""
    with worker(python, casefile) as proc:
        ask(proc, "ready")  # start-up and reading the cases are not part of the time
        start = time.perf_counter()
        fits = ask(proc, f"peak {threads} {copies}")["fits"]
        seconds = time.perf_counter() - start
        status = Path(f"/proc/{proc.pid}/status").read_text()
    return int(status.split("VmHWM:")[1].split()[0]) / 1024, seconds, fits


def worse(base: list, cand: list) -> int:
    """How many of the fits ended worse: a saving must not come from fitting less. The data is
    noisy, and a fit of a tenth of a million points raises the loss on all of them by only a few
    hundred-thousandths, so the tolerance is a millionth."""
    return sum(
        (b == "converged" and c != "converged")
        or (bl is not None and (cl is None or cl > bl * (1 + 1e-6)))
        for (b, bl), (c, cl) in zip(base, cand, strict=True)
    )


def measure(base_python, cand_python, cases: list[dict]) -> dict[str, dict[str, float]]:
    """``{scenario: {"base": MB, "cand": MB}}``, the median of ``REPEATS`` fresh workers.
    Queues on several threads and million-point fits also get ``base_s`` and ``cand_s``;
    ``worse`` counts fits that ended worse than the base's."""
    out = {}
    with tempfile.TemporaryDirectory(prefix="symbfitrs-gate-") as tmp:
        for name, (rows, threads, copies) in scenarios(cases).items():
            casefile = write_cases(rows, Path(tmp) / f"{name}.json")
            seen = {"base": [], "cand": []}
            for _ in range(REPEATS):
                for side, python in (("base", base_python), ("cand", cand_python)):
                    seen[side].append(peak(python, casefile, threads, copies))
            out[name] = {}
            pairs = zip(seen["base"], seen["cand"], strict=True)
            out[name]["worse"] = max(worse(b[2], c[2]) for b, c in pairs)
            for side, runs in seen.items():
                mbs, times, _ = zip(*runs, strict=True)
                mb = statistics.median(mbs)
                out[name][side] = mb
                if threads > 1 or name.startswith("million_"):
                    out[name][f"{side}_s"] = min(times)  # the least disturbed run
    return out


def claim(memory: dict) -> list[str]:
    """Why a ``Gate: memory`` PR's claim fails ([memory] in policy.toml). It needs less
    memory over all the scenarios, or much less in one with no rise over all of them; no
    scenario clearly up; and no queue clearly slower."""
    limit = POLICY["memory"]
    failures, ratios = [], []
    for name, m in memory.items():
        if m.get("worse"):
            failures.append(f"{m['worse']} fits in {name} ended worse than the base's")
        ratios.append(m["cand"] / m["base"])
        if ratios[-1] > 1 + limit["rise"]:
            failures.append(f"memory rose in {name}: {m['base']:.1f} -> {m['cand']:.1f} MB")
        if "base_s" in m and m["cand_s"] > m["base_s"] * (1 + limit["slower"]):
            failures.append(f"{name} got slower: {m['base_s']:.2f} -> {m['cand_s']:.2f} s")
    overall = statistics.geometric_mean(ratios)
    in_one = min(ratios) <= 1 - limit["fall"] and overall <= 1 + limit["mean_rise"]
    if not (overall <= 1 - limit["mean_fall"] or in_one):
        failures.append(
            f"memory mode needs {limit['mean_fall']:.0%} less memory over all scenarios, or "
            f"{limit['fall']:.0%} less in one with no rise over all: the mean is "
            f"{overall - 1:+.1%}, the best scenario {min(ratios) - 1:+.1%}"
        )
    return failures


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
