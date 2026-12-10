"""Print the bench signature of the installed symbfitrs (PLAN_0_3_0.md §6.3).

``uv run python -m bench.signature`` fits the gate's STC panel and STC frontier once each,
deterministically (deadline far above what any case needs), and prints a hash of every
case's status, nfev, steps and loss (10 significant digits). Commit messages carry its
first 12 hex digits as ``Bench: <hash>``. An unchanged hash means unchanged behaviour (not
necessarily unchanged speed). The hash depends on the CPU and glibc, so the CI value is the
reference (docs/plans/GATE_V2_VALIDATION.md).
Needs the benchmark data: ``uv run python -m bench.fetch nist-pinned fitbenchmarking
stringer2019``.
"""

import argparse
import sys
import tempfile
from pathlib import Path

from bench.gate.panel import stage_cases
from bench.gate.quality import DEADLINE_MULT, signature
from bench.gate.workers import ask, worker, write_cases


def compute(python=sys.executable) -> str:
    cases = stage_cases("stc")
    rows = cases["timed"] + cases["frontier"]
    with tempfile.TemporaryDirectory(prefix="symbfitrs-bench-") as tmp:
        casefile = write_cases(rows, Path(tmp) / "stc.json")
        with worker(python, casefile) as proc:
            records = ask(proc, f"fit {DEADLINE_MULT}")["records"]
    return signature(records)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.signature", description=__doc__)
    parser.add_argument("--python", default=sys.executable, help="interpreter of the build")
    parser.add_argument("--full", action="store_true", help="print all 64 hex digits")
    args = parser.parse_args(argv)
    digest = compute(args.python)
    print(digest if args.full else digest[:12])


if __name__ == "__main__":
    main()
