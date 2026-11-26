"""``nlfit-mde rust``: export a config's problems, run the Rust optimiser, report.

Problems are built exactly as the Python worker builds them (same config, same seed), so
Rust records can be merged with a Python run of the same config (``--merge``) and scored
against shared best-found references.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

RUST_DIR = Path(__file__).resolve().parents[3] / "rust"
BINARY = RUST_DIR / "target" / "release" / "nlfit-rs"


def ensure_binary(rebuild: bool = False) -> Path:
    if rebuild or not BINARY.exists():
        print("building nlfit-rs (cargo build --release) ...", flush=True)
        subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=RUST_DIR, check=True)
    return BINARY


def export_config(cfg, path: Path) -> dict:
    import numpy as np

    from ..datasets import build_problems
    from .export import export_problems

    t0 = time.perf_counter()
    problems = build_problems(cfg, np.random.default_rng(cfg.seed))
    t_build = time.perf_counter() - t0
    meta = {"experiment": cfg.name, "config": cfg.model_dump(mode="json"), "build_s": t_build}
    info = export_problems(problems, meta, path)
    info["build_s"] = t_build
    info["n_problems"] = len(problems)
    return info


def merge_records(rust: Path, python: Path, out: Path) -> None:
    """Python fits for the exported problems + all Rust fits, under one meta record."""

    def read(p):
        with open(p) as fh:
            return [json.loads(line) for line in fh if line.strip()]

    rs, py = read(rust), read(python)
    rmeta = next(r for r in rs if r["type"] == "meta")
    pmeta = next((r for r in py if r["type"] == "meta"), {})
    rfits = [r for r in rs if r["type"] == "fit"]
    pids = {r["problem"] for r in rfits}
    pfits = [r for r in py if r["type"] == "fit" and r["problem"] in pids]
    meta = dict(rmeta)
    py_solvers = pmeta.get("config", {}).get("solvers", sorted({r["solver"] for r in pfits}))
    meta["config"] = {**rmeta["config"], "solvers": py_solvers + rmeta["config"]["solvers"]}
    meta["n_jobs"] = len(rfits) + len(pfits)
    meta["merged_python"] = str(python)
    with open(out, "w") as fh:
        for r in [meta, *pfits, *rfits]:
            fh.write(json.dumps(r) + "\n")


def run(args, cfg, t_invocation: float) -> None:
    from ..report import build_report

    out_dir = args.out_dir or Path("results") / f"{cfg.name}_rust"
    out_dir.mkdir(parents=True, exist_ok=True)
    problems_json = out_dir / "problems.json"
    info = export_config(cfg, problems_json)
    print(
        f"exported {info['n_exported']}/{info['n_problems']} problems "
        f"({info['n_programs']} tapes) in {info['build_s'] + info['export_s']:.1f} s"
        + (f"; skipped {len(info['skipped'])} (no symbolic form)" if info["skipped"] else "")
    )
    binary = ensure_binary(args.rebuild)
    records = out_dir / "records_rust.jsonl"
    cmd = [
        str(binary),
        "bench",
        "--problems",
        str(problems_json),
        "--out",
        str(records),
        "--policies",
        args.policies,
        "--budgets",
        ",".join(f"{b:g}" for b in cfg.budgets_ms),
        "--seed",
        str(cfg.seed),
        "--max-wall-s",
        str(cfg.worker_deadline_s),
    ]
    rc = subprocess.run(cmd, timeout=cfg.watchdog_s + 60).returncode
    if rc != 0:
        sys.exit(f"nlfit-rs exited with code {rc}")
    final = records
    if args.merge:
        final = out_dir / "records.jsonl"
        merge_records(records, args.merge, final)
    build_report(final, out_dir, run_info=None, t_invocation=t_invocation, plot=not args.no_plot)
