"""The competitive advantage map (#291): an evidence register and its views.

uv run python -m bench.competitive extract RESULTS_DIR OUT.csv.gz   # from a sweep artifact
uv run python -m bench.competitive build            # register, runtime map SVG, doc blocks
uv run python -m bench.competitive build --check    # exit 1 if anything is stale
uv run python -m bench.competitive list             # measured boxes and competitor IDs
uv run python -m bench.competitive run ROW BIN      # rerun one box against this checkout
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .build import build
from .register import extract, taxonomy


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m bench.competitive", description=__doc__.split("\n")[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("results", type=Path)
    ex.add_argument("out", type=Path)
    sub.add_parser("build").add_argument("--check", action="store_true")
    sub.add_parser("list", help="list measured boxes and competitor IDs")
    run = sub.add_parser("run", help="rerun one box against this checkout")
    run.add_argument("row")
    run.add_argument("bin")
    run.add_argument("--target", choices=["strict", "loose"], default="strict")
    run.add_argument("--view", choices=["runtime", "memory"], default="runtime")
    run.add_argument("--against", metavar="SOLVER")
    run.add_argument("--estimate", action="store_true")
    run.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in ("list", "run"):
        from .replay import replay

        return replay(a, taxonomy())
    if a.cmd == "extract":
        extract(a.results, a.out, taxonomy()["unsupported"]["patterns"])
        return 0
    return build(a.check)


if __name__ == "__main__":
    sys.exit(main())
