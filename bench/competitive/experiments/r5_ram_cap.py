"""R5: the real RAM ceiling, measured under a hard memory cap.

Two parts, both using R1's fresh-process fit (``bench.competitive.experiments.r1_dense --child``):

* caps: R1's dense families at n = 4p, each solver under each budget in
  ``taxonomy.toml``'s ``ram_budgets_mib``. Budgets are walked upward per
  (family, p, solver) and the walk stops at the first budget where the fit is
  not killed, so the recorded ceiling is the smallest budget that ran.
* small: one uncapped fresh-process peak-RSS run per small p bin. At these
  sizes RSS is interpreter plus imports, so one probe per bin covers every
  small row of the memory map.

Cap mechanisms, first that works: ``sudo -n systemd-run --scope`` (GitHub
runners), a cgroup v1 child of this process's memory cgroup, then
``prlimit --as`` (address space, not RSS: recorded so it is never mistaken
for a real cap).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from bench.competitive.experiments import r1_dense

ROOT = r1_dense.ROOT
BUDGETS = [128, 256, 512, 1024, 2048, 4096, 8192]
CAP_COLS = [
    "family",
    "p",
    "n",
    "solver",
    "cap_mib",
    "outcome",
    "ttt_strict",
    "rss_mib",
    "mechanism",
]


def _cgroup_v1_base():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, ctrl, path = line.split(":", 2)
        if "memory" in ctrl.split(","):
            base = Path("/sys/fs/cgroup/memory" + path)
            return base if (base / "memory.limit_in_bytes").exists() else None
    return None


def detect():
    """Return (name, prefix(cap_mib) -> list[str])."""
    probe = ["sudo", "-n", "systemd-run", "--scope", "--quiet", "-p", "MemoryMax=64M", "true"]
    if shutil.which("systemd-run") and subprocess.run(probe, capture_output=True).returncode == 0:
        return "systemd-run", lambda mib: [
            "sudo", "-n", "--preserve-env", "systemd-run", "--scope", "--quiet",
            "-p", f"MemoryMax={mib}M", "-p", "MemorySwapMax=0", "--",
        ]  # fmt: skip
    base = _cgroup_v1_base()
    if base is not None:
        try:
            (base / "r5_probe").mkdir(exist_ok=True)
            (base / "r5_probe").rmdir()
        except OSError:
            base = None
    if base is not None:

        def cg(mib):
            d = base / f"r5_{mib}"
            d.mkdir(exist_ok=True)
            (d / "memory.limit_in_bytes").write_text(str(mib << 20))
            swap = d / "memory.memsw.limit_in_bytes"
            if swap.exists():
                swap.write_text(str(mib << 20))
            return ["sh", "-c", f'echo $$ > {d}/cgroup.procs && exec "$@"', "sh"]

        return "cgroup-v1", cg
    if shutil.which("prlimit"):
        return "prlimit-as", lambda mib: ["prlimit", f"--as={mib << 20}", "--"]
    return "none", None


def walk(case, solver, name, prefix, budgets):
    """Run upward through budgets; stop at the first fit that is not killed."""
    out = []
    for mib in budgets:
        row, err = r1_dense.run_one(case, solver, prefix(mib))
        # A capped child that leaves no result was killed for memory (OOM / MemoryError abort).
        outcome = "oom" if err == "no child result" else row["outcome"]
        out.append(
            dict(case, solver=solver, cap_mib=mib, outcome=outcome, ttt_strict=row["ttt_strict"],
                 rss_mib=row["rss_mib"], mechanism=name)
        )  # fmt: skip
        if outcome != "oom":
            break
    return out


def grid(quick):
    if quick:
        return (
            [dict(family="tanh_sin", p=50, n=200, seed=0)],
            ["symbfitrs", "scipy_lm"],
            BUDGETS[:3],
        )
    cases = [
        dict(family=f, p=p, n=4 * p, seed=0)
        for f in ("tanh_sin", "rational")
        for p in (100, 250, 500, 1000, 2000)
    ]
    return cases, r1_dense.SOLVERS, BUDGETS


def small_cases(quick):
    ps = (4,) if quick else (4, 16, 64)
    return [dict(family="tanh_sin", p=p, n=4 * p, seed=0) for p in ps]


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m bench.competitive.experiments.r5_ram_cap", description=__doc__
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    name, prefix = detect()
    print(f"cap mechanism: {name}", flush=True)
    caps = []
    if prefix is not None:
        cases, solvers, budgets = grid(a.quick)
        for case in cases:
            for solver in solvers:
                caps += walk(case, solver, name, prefix, budgets)
    with (a.out / "caps.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAP_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(caps)
    rows = []
    for case in small_cases(a.quick):
        for solver in r1_dense.SOLVERS:
            row, _ = r1_dense.run_one(case, solver)
            rows.append(dict(row, suite="r5_small", dataset="r5_small"))
    with (a.out / "cases.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=r1_dense.COLS)
        w.writeheader()
        w.writerows(rows)
    ceiling = {}
    for r in caps:
        if r["outcome"] != "oom":
            ceiling[f"{r['family']}/p{r['p']}/{r['solver']}"] = r["cap_mib"]
    meta = dict(
        experiment="r5_ram_cap", quick=a.quick, mechanism=name, budgets_mib=BUDGETS,
        wall_s=round(time.perf_counter() - t0, 1), smallest_budget_not_killed=ceiling,
    )  # fmt: skip
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
