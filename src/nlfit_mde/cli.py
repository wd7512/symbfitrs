"""Command line: ``nlfit-mde run`` (benchmark + report) or ``nlfit-mde report``."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

T_INVOCATION = time.perf_counter()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="nlfit-mde", description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    for name in ("run", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("--out-dir", type=Path, default=Path("results"))
        sp.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)
    cmd = args.cmd or "run"
    out_dir: Path = getattr(args, "out_dir", Path("results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    records = out_dir / "records.jsonl"

    run_info = None
    if cmd == "run":
        from .watchdog import run_worker  # light import: numpy is loaded only in the worker

        outcome = run_worker(records)
        run_info = {
            "worker_wall_s": outcome.wall_s,
            "killed_by_watchdog": outcome.killed,
            "returncode": outcome.returncode,
        }

    from .report import build_report  # heavy imports (pandas) after the timed run

    build_report(
        records,
        out_dir,
        run_info=run_info,
        t_invocation=T_INVOCATION,
        plot=not getattr(args, "no_plot", False),
    )


if __name__ == "__main__":
    main()
