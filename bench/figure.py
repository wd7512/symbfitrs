"""Rebuild release charts using each experiment's own grid and manifest."""

import argparse
from pathlib import Path

from .config import SUITES
from .report import build_report

THEMES = {
    "light": dict(series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2",
                          "#8c6d3f", "#5a6b7d"],
                  surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6"),
    "dark": dict(series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#9887ef",
                         "#b08d5a", "#8a9bb0"],
                 surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#30363d"),
}  # fmt: skip


THREAD_RAMPS = {  # lightest (most in parallel) first; the darkest k serve k lines
    "light": ["#82b4ee", "#639fe8", "#4586dc", "#2466c4", "#0b3f86"],
    "dark": ["#c9e0fb", "#a0c8f6", "#6aa8f2", "#338ced", "#1d6fd0"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", action="store_true")
    args = parser.parse_args()
    kind = "threads" if args.threads else "rust"
    for suite in SUITES:
        out = Path("results") / f"{suite}_{kind}"
        if (out / "records.jsonl").exists():
            build_report(out / "records.jsonl", out)


if __name__ == "__main__":
    main()
