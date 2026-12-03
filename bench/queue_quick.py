"""The two very quick suites used by the job queue.

    python -m bench.queue_quick --suite quick-micro --out summary.json --reps 21
    python -m bench.queue_quick --suite quick-package --problems quick.json --out summary.json
    python -m bench.queue_quick --make-fixture quick.json --config bench/configs/quick.toml

``quick-micro`` builds ``rust/examples/quickbench`` and times the solver directly (no Python
package, no report). ``quick-package`` runs the real public ``symbfitrs`` API on a fixed problems
file and scores success at each budget with the same rules as the rest of the benchmark.

Both write a small JSON summary; the queue stores it and ``python -m bench.jobqueue compare``
turns two summaries into a paired table.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = "quick"
DEFAULT_BUDGETS = (1.0, 5.0, 10.0, 25.0)
DEFAULT_TARGETS = (1e-6, 1e-10)


def _git(code: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(code), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _json_write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")


def _existing_binary(code: Path, profile: str) -> Path:
    return code / "rust" / "target" / profile / "examples" / "quickbench"


def run_micro(args, code: Path, out: Path) -> dict:
    profile = args.profile
    binary = _existing_binary(code, profile)
    t0 = time.perf_counter()
    cmd = ["cargo", "build", "--profile", profile, "--example", "quickbench"]
    proc = subprocess.run(cmd, cwd=code / "rust", capture_output=True, text=True)
    build_s = time.perf_counter() - t0
    if proc.returncode:
        raise SystemExit(f"cargo build failed:\n{proc.stderr[-4000:]}")
    run_cmd = [
        str(binary),
        "--reps",
        str(args.reps),
        "--budget-ms",
        f"{args.budget_ms:g}",
        "--json",
    ]
    if args.case:
        run_cmd += ["--case", args.case]
    if args.binding:
        run_cmd.append("--binding")
    t0 = time.perf_counter()
    run = subprocess.run(run_cmd, cwd=code, capture_output=True, text=True)
    run_s = time.perf_counter() - t0
    if run.returncode:
        raise SystemExit(f"quickbench failed:\n{run.stderr[-4000:]}")
    doc = json.loads(run.stdout)
    doc.update(
        suite="quick-micro",
        code=str(code),
        profile=profile,
        reps=args.reps,
        budget_ms=args.budget_ms,
        binding=args.binding,
        build_s=build_s,
        run_s=run_s,
        git={
            "head": _git(code, "rev-parse", "HEAD"),
            "dirty": bool(_git(code, "status", "--porcelain")),
        },
    )
    _json_write(out, doc)
    return doc


def _package_metrics(records: Path, budgets: list[float], targets: list[float]) -> dict:
    from bench.report import load_records
    from bench.scoring import ok_col, score

    meta, fits, tail = load_records(records)
    if fits.empty:
        return {"error": "no fits in records", "meta": meta, "tail": tail}
    scored = score(fits, budgets, targets, "absolute")
    per_budget = {}
    for b in budgets:
        row = {
            "n": int(len(scored)),
            "median_ms": float(fits.elapsed_ms.median()),
            "total_ms": float(fits.elapsed_ms.sum()),
        }
        for tg in targets:
            row[f"success_{tg:.0e}"] = float(scored[f"ok_{tg:.0e}_{b:g}ms"].mean())
        row["failures"] = int(fits.status.astype(str).str.startswith("fail").sum())
        per_budget[f"{b:g}"] = row
    ok_cols = [ok_col(tg, b) for b in budgets for tg in targets]
    cols = ["problem", "start", "best_loss", "elapsed_ms", "status", "n_nonfinite", *ok_cols]
    cases = [
        {
            "key": f"{row['problem']}::{row['start']}",
            "best_loss": float(row["best_loss"]),
            "elapsed_ms": float(row["elapsed_ms"]),
            "status": str(row["status"]),
            "n_nonfinite": int(row["n_nonfinite"]),
            "ok": [bool(row[col]) for col in ok_cols],
        }
        for row in scored[cols].sort_values(["problem", "start"]).to_dict("records")
    ]
    return {
        "n_fits": int(len(fits)),
        "budgets": [float(b) for b in budgets],
        "targets": [float(t) for t in targets],
        "per_budget": per_budget,
        "cases": cases,
        "median_elapsed_ms": float(fits.elapsed_ms.median()),
        "status": {str(k): int(v) for k, v in fits.status.value_counts().items()},
        "meta": meta,
        "tail": tail,
    }


def run_package(args, code: Path, out: Path) -> dict:
    if not args.problems:
        raise SystemExit("--problems is required for quick-package")
    problems = Path(args.problems).resolve()
    if not problems.exists():
        raise SystemExit(f"problems file not found: {problems}")
    from bench.fitter.run import bench_package
    from bench.sprt import indexed_cases, paired_keys

    expected = {
        f"{p['pid']}::{start}"
        for p in json.loads(problems.read_text())["problems"]
        for start, _ in p["starts"]
    }
    installed = args.installed_code is not None
    budgets = list(args.budgets)
    targets = list(args.targets)
    records = Path(args.records) if args.records else out.with_suffix(".records.jsonl")
    reps = max(1, args.reps)
    # A fresh worktree's first package run pays for imports, page faults and CPU ramp-up.
    # Run the whole suite once untimed so the A/B timing only sees steady-state fits.
    warmup_s = 0.0
    if args.warmup:
        warm = records.with_name(records.stem + ".warmup.jsonl")
        t_warm = time.perf_counter()
        bench_package(
            problems,
            warm,
            budgets,
            threads=1,
            seed=max(0, args.seed - 1),
            installed_package=installed,
        )
        warmup_s = time.perf_counter() - t_warm
    t0 = time.perf_counter()
    runs = []
    for r in range(reps):
        part = records if reps == 1 else records.with_name(f"{records.stem}.{r}.jsonl")
        bench_package(
            problems, part, budgets, threads=1, seed=args.seed + r, installed_package=installed
        )
        metrics = _package_metrics(part, budgets, targets)
        if installed:
            cases = indexed_cases(metrics.get("cases", []), lambda c: c["key"], "quick fixture")
            paired_keys(expected, cases, "quick fixture vs records")
        runs.append(metrics)
    total_s = time.perf_counter() - t0
    # Aggregate the repetitions per budget: median success and median fit time.
    summary = {
        "suite": "quick-package",
        "code": str(code),
        "reps": reps,
        "records": str(records),
        "budgets": budgets,
        "targets": targets,
    }
    if reps == 1:
        summary.update(runs[0])
    else:
        per_budget = {}
        for b in budgets:
            key = f"{b:g}"
            succ = [r["per_budget"][key]["success_" + f"{targets[0]:.0e}"] for r in runs]
            med = [r["per_budget"][key]["median_ms"] for r in runs]
            tot = [r["per_budget"][key]["total_ms"] for r in runs]
            per_budget[key] = {
                "success_loose_median": sorted(succ)[len(succ) // 2],
                "median_ms_median": sorted(med)[len(med) // 2],
                "total_ms_median": sorted(tot)[len(tot) // 2],
                "runs": len(runs),
            }
        summary["per_budget"] = per_budget
        if runs and "cases" in runs[0]:
            by_key: dict[str, list[dict]] = {}
            for r in runs:
                for c in r.get("cases", []):
                    by_key.setdefault(c["key"], []).append(c)
            summary["cases"] = [
                {
                    "key": k,
                    "best_loss": sorted(x["best_loss"] for x in xs)[len(xs) // 2],
                    "elapsed_ms": sorted(x["elapsed_ms"] for x in xs)[len(xs) // 2],
                    "status": xs[len(xs) // 2]["status"],
                    "n_nonfinite": max(x["n_nonfinite"] for x in xs),
                    "ok": [
                        sum(x["ok"][j] for x in xs) > len(xs) // 2 for j in range(len(xs[0]["ok"]))
                    ],
                }
                for k, xs in sorted(by_key.items())
            ]
        summary["runs"] = runs
    summary.update(
        total_s=total_s,
        warmup_s=warmup_s,
        git={
            "head": _git(code, "rev-parse", "HEAD"),
            "dirty": bool(_git(code, "status", "--porcelain")),
        },
    )
    _json_write(out, summary)
    return summary


def make_fixture(config: str, out: Path) -> dict:
    from bench.experiment import load_config
    from bench.fitter.run import export_config

    cfg = load_config(config)
    out.parent.mkdir(parents=True, exist_ok=True)
    info = export_config(cfg, out)
    return {"config": str(config), "out": str(out), "info": info}


def parse_list(text: str, cast=float) -> list:
    return [cast(x) for x in text.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m bench.queue_quick", description=__doc__)
    ap.add_argument("--suite", choices=["quick-micro", "quick-package"])
    ap.add_argument("--out", type=Path, help="summary JSON path")
    ap.add_argument("--reps", type=int, default=21)
    ap.add_argument("--warmup", type=int, default=1, help="untimed package-suite warmup runs")
    ap.add_argument("--profile", default=DEFAULT_PROFILE, help="cargo profile for quick-micro")
    ap.add_argument("--budget-ms", type=float, default=10_000.0)
    ap.add_argument("--case", default=None)
    ap.add_argument("--binding", action="store_true")
    ap.add_argument("--problems", type=Path, default=None)
    ap.add_argument("--records", type=Path, default=None)
    ap.add_argument("--installed-code", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--budgets", type=parse_list, default=list(DEFAULT_BUDGETS))
    ap.add_argument("--targets", type=parse_list, default=list(DEFAULT_TARGETS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--make-fixture", type=Path, default=None)
    ap.add_argument("--config", default=str(ROOT / "bench" / "configs" / "quick.toml"))
    args = ap.parse_args(argv)
    code = args.installed_code or Path.cwd()

    if args.make_fixture:
        print(json.dumps(make_fixture(args.config, args.make_fixture), indent=2))
        return
    if not args.suite or not args.out:
        ap.error("--suite and --out are required (or use --make-fixture)")
    runner = run_micro if args.suite == "quick-micro" else run_package
    doc = runner(args, code, args.out)
    print(json.dumps(doc, indent=2)[:4000])


if __name__ == "__main__":
    main()
