"""nlfit-mde: run, report and inspect fitting benchmarks.

nlfit-mde run     [--config configs/mde_synthetic.toml]   benchmark + report
nlfit-mde report  [--config ...]                          re-summarise saved records
nlfit-mde inspect --config ...                            validate a config, list problems
nlfit-mde rust    --config ... [--policies auto,lm,...]  run the Rust optimiser (rust/)
nlfit-mde gate    build | run [--tier quick] [--policies ...]  fixed dev/test gate for Rust changes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

T_INVOCATION = time.perf_counter()
DEFAULT_CONFIG = Path("configs/mde_synthetic.toml")


def _out_dir(args, name: str) -> Path:
    out = args.out_dir or Path("results") / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="nlfit-mde", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report", "inspect", "rust"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        if name != "inspect":
            sp.add_argument(
                "--out-dir", type=Path, default=None, help="default: results/<experiment name>"
            )
            sp.add_argument("--no-plot", action="store_true")
        if name == "rust":
            sp.add_argument(
                "--policies",
                default="auto,lm,gn,gn_lm,varpro_lm,varpro_gn,varpro_gn_lm",
                help="comma-separated Rust policies (auto = V0 VarPro+LM)",
            )
            sp.add_argument(
                "--merge", type=Path, default=None, help="Python records.jsonl of the same config"
            )
            sp.add_argument("--rebuild", action="store_true", help="cargo build before running")
    gp = sub.add_parser("gate", help="fixed dev/test case sets for Rust optimiser changes")
    gp.add_argument("action", choices=["build", "run"])
    gp.add_argument("--tier", choices=["quick", "dev", "test"], default="quick")
    gp.add_argument("--policies", default="auto", help="comma-separated Rust policies")
    gp.add_argument("--baseline", default="auto", help="policy the others are compared with")
    gp.add_argument("--rebuild", action="store_true", help="cargo build before running")
    gp.add_argument("--out", type=Path, default=None, help="default: results/gate/<tier>_<time>")
    args = ap.parse_args(argv)

    if args.cmd == "gate":
        from .rust_bridge import gate

        if args.action == "build":
            gate.build()
        else:
            gate.run(args.tier, args.policies, args.baseline, args.rebuild, args.out)
        return

    from .experiment import load_config  # validates the TOML before spawning anything

    try:
        cfg = load_config(args.config)
    except Exception as exc:  # show config errors without a traceback
        sys.exit(f"config error in {args.config}:\n{exc}")

    if args.cmd == "inspect":
        from .inspect_cmd import inspect

        inspect(cfg)
        return

    if args.cmd == "rust":
        from .rust_bridge.run import run

        run(args, cfg, T_INVOCATION)
        return

    out_dir = _out_dir(args, cfg.name)
    records = out_dir / "records.jsonl"
    run_info = None
    if args.cmd == "run":
        from .watchdog import run_worker  # numpy is loaded only in the worker

        outcome = run_worker(args.config, records, cfg.watchdog_s)
        run_info = {
            "worker_wall_s": outcome.wall_s,
            "killed_by_watchdog": outcome.killed,
            "returncode": outcome.returncode,
        }
        if outcome.returncode not in (0, None) and not outcome.killed:
            print(f"worker exited with code {outcome.returncode}", file=sys.stderr)

    from .report import build_report  # heavy imports (pandas) after the timed run

    build_report(
        records, out_dir, run_info=run_info, t_invocation=T_INVOCATION, plot=not args.no_plot
    )


if __name__ == "__main__":
    main()
