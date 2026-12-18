"""Benchmark nonlinear fitters on millisecond CPU budgets.

  python -m bench run CONFIG [--fitter]     fit every problem, then report
  python -m bench report CONFIG [--fitter]  rebuild the report from saved records

CONFIG is a TOML path or a name from bench/configs/. Without --fitter the registered SciPy
baselines run (results/<name>/); with it a fresh comparison runs all Python and native solvers (results/<name>_rust/).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import CONFIG_DIR, benchmark_config


def resolve_config(name: str) -> Path:
    for path in (Path(name), benchmark_config(name)):
        if path.is_file():
            return path
    sys.exit(f"no config {name!r} (a path, or a name in {CONFIG_DIR})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m bench",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report", "equations"):
        sp = sub.add_parser(name)
        sp.add_argument("config", help="TOML path or config name")
        sp.add_argument("--fitter", action="store_true", help="the Rust fitter (src/)")
        sp.add_argument("--out", type=Path, default=None, help="default: results/<name>")
        sp.add_argument("--no-plot", action="store_true")
        if name == "run":
            sp.add_argument(
                "--jobs", type=int, nargs="?", const=4, default=1,
                help="parallel workers (bare flag: 4; with --fitter, Pool threads); timings get noisier",
            )  # fmt: skip
    args = ap.parse_args(argv)

    from .experiment import load_config  # validates the TOML before spawning anything

    path = resolve_config(args.config)
    try:
        cfg = load_config(path)
    except Exception as exc:  # show config errors without a traceback
        sys.exit(f"config error in {path}:\n{exc}")

    plot = not args.no_plot
    out = args.out or Path("results") / (cfg.name + ("_rust" if args.fitter else ""))
    records = out / "records.jsonl"
    if args.cmd == "equations":
        from .report import equation_report

        equation_report(records, out)
        return
    if args.cmd == "run" and args.fitter:
        from .fitter.run import run

        run(cfg, out, path, plot, args.jobs)
        if cfg.scale_probe:
            from . import scale

            scale.run(out / "scale.jsonl", cfg.seed)
        return

    run_info = None
    if args.cmd == "run":
        from .watchdog import run_worker  # numpy is loaded only in the worker

        out.mkdir(parents=True, exist_ok=True)
        outcome = run_worker(path, records, cfg.watchdog_s, args.jobs)
        run_info = {
            "worker_wall_s": outcome.wall_s,
            "killed_by_watchdog": outcome.killed,
            "returncode": outcome.returncode,
        }
        if outcome.returncode not in (0, None) and not outcome.killed:
            print(f"worker exited with code {outcome.returncode}", file=sys.stderr)

    from .report import build_report  # heavy imports (pandas) after the timed run

    build_report(records, out, run_info=run_info, plot=plot)
