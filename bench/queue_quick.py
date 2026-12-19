"""The two very quick suites used by the job queue.

    python -m bench.queue_quick --suite quick-micro --out summary.json --reps 21
    python -m bench.queue_quick --suite quick-package --problems quick.json --out summary.json
    python -m bench.queue_quick --make-fixture quick.json --config bench/configs/quick.toml

``quick-micro`` builds ``bench/native/examples/quickbench`` and times the solver directly (no Python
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


def _git(code: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(code), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _json_write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")


def _native_dir(code: Path) -> Path:
    native = code / "bench" / "native"
    return native if (native / "Cargo.toml").is_file() else code / "rust"


def _existing_binary(code: Path, profile: str) -> Path:
    return _native_dir(code) / "target" / profile / "examples" / "quickbench"


def run_micro(args, code: Path, out: Path) -> dict:
    profile = args.profile
    binary = _existing_binary(code, profile)
    t0 = time.perf_counter()
    cmd = ["cargo", "build", "--profile", profile, "--example", "quickbench"]
    proc = subprocess.run(cmd, cwd=_native_dir(code), capture_output=True, text=True)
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


def _package_metrics(records: Path, budgets: list[float]) -> dict:
    from bench.report import load_records
    from bench.scoring import rates, score

    meta, fits, tail = load_records(records)
    scored = score(meta, fits)
    table = rates(scored)
    if "competitive" in scored.objective.values:
        raise ValueError("quick-package compares independent runs and needs fixed targets")
    per_budget = {}
    for b in budgets:
        for (objective, _), row in table.xs(b, level="budget_ms").iterrows():
            group = scored[(scored.objective == objective) & (scored.budget_ms == b)]
            per_budget[f"{objective}/{b:g}"] = {
                "median_ms": float(group.elapsed_ms.median()),
                "total_ms": float(group.elapsed_ms.sum()),
                "success_loose": row[f"loose_{b:g}ms"],
                "success_strict": row[f"strict_{b:g}ms"],
            }
    return {
        "n_fits": len(fits),
        "scheduled": len(scored),
        "per_budget": per_budget,
        "outcomes": scored.outcome.value_counts().to_dict(),
        "tail": tail,
    }


def run_package(args, code: Path, out: Path) -> dict:
    if not args.problems:
        raise SystemExit("--problems is required for quick-package")
    problems = Path(args.problems).resolve()
    if not problems.exists():
        raise SystemExit(f"problems file not found: {problems}")
    from bench.fitter.run import bench_package

    budgets = list(args.budgets)
    records = Path(args.records) if args.records else out.with_suffix(".records.jsonl")
    reps = max(1, args.reps)
    # A fresh worktree's first package run pays for imports, page faults and CPU ramp-up.
    # Run the whole suite once untimed so the A/B timing only sees steady-state fits.
    warmup_s = 0.0
    if args.warmup:
        warm = records.with_name(records.stem + ".warmup.jsonl")
        t_warm = time.perf_counter()
        bench_package(problems, warm, budgets, threads=1, seed=max(0, args.seed - 1))
        warmup_s = time.perf_counter() - t_warm
    t0 = time.perf_counter()
    runs = []
    for r in range(reps):
        part = records if reps == 1 else records.with_name(f"{records.stem}.{r}.jsonl")
        bench_package(problems, part, budgets, threads=1, seed=args.seed + r)
        runs.append(_package_metrics(part, budgets))
    total_s = time.perf_counter() - t0
    # Aggregate the repetitions per budget: median success and median fit time.
    summary = {"suite": "quick-package", "code": str(code), "reps": reps, "records": str(records)}
    if reps == 1:
        summary.update(runs[0])
    else:
        per_budget = {}
        for key in runs[0]["per_budget"]:
            succ = [r["per_budget"][key]["success_loose"] for r in runs]
            med = [r["per_budget"][key]["median_ms"] for r in runs]
            tot = [r["per_budget"][key]["total_ms"] for r in runs]
            per_budget[key] = {
                "success_strict_median": sorted(
                    r["per_budget"][key]["success_strict"] for r in runs
                )[len(runs) // 2],
                "success_loose_median": sorted(succ)[len(succ) // 2],
                "median_ms_median": sorted(med)[len(med) // 2],
                "total_ms_median": sorted(tot)[len(tot) // 2],
                "runs": len(runs),
            }
        summary["per_budget"] = per_budget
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
    ap.add_argument("--budgets", type=parse_list, default=list(DEFAULT_BUDGETS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--make-fixture", type=Path, default=None)
    ap.add_argument("--config", default=str(ROOT / "bench" / "configs" / "quick.toml"))
    args = ap.parse_args(argv)
    code = Path.cwd()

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
