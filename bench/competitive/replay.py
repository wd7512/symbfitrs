"""Re-run a map cell from its archived problem IDs, with no writes to the evidence tree."""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import pandas as pd

from bench.config import SINGLE_THREAD_ENV, benchmark_config

from . import checkpoints
from . import register as cm
from .render import box_id

OURS = "symbfitrs"


def select(reg, args):
    kind = "np" if args.bin.startswith("np-") else "p"
    rows = reg[
        (reg["view"] == args.view)
        & (reg.bin_kind == kind)
        & (reg.row == args.row)
        & (reg.bin.map(box_id) == args.bin)
    ]
    if args.view == "runtime":
        rows = rows[rows.target == args.target]
    elif args.target != "strict":
        raise SystemExit("Memory has no target. Omit --target.")
    if args.against:
        rows = rows[rows.competitor == args.against]
    if rows.empty:
        raise SystemExit(
            "No such comparison. See 'uv run python -m bench.competitive list' for IDs."
        )
    return rows


def plans(tax, rows, quick):
    for src in tax["source"]:
        part = rows[rows.source == src["id"]]
        if part.empty:
            continue
        solvers = [OURS, *part.competitor.unique()]
        if src["kind"] == "pilot":
            yield src, solvers, part[["p"]].drop_duplicates()
            continue
        cases = pd.read_csv(cm.BASE / src["cases"])
        mine = cases[cases.solver == OURS]
        kind = part.bin_kind.iloc[0]
        bins = cm.bin_of(
            mine.p if kind == "p" else mine.m / mine.p, tax["policy"][f"{kind}_bins"], kind
        )
        mine = mine[(cm.row_of(mine, tax["row"]) == part.row.iloc[0]) & (bins == part.bin.iloc[0])]
        if mine.empty or mine.duplicated(cm.CASE_KEY).any():
            raise SystemExit(f"Missing or duplicate case IDs for {src['id']}")
        if quick:
            # Spread the preview across the archived cases, keeping the actual caps and seeds.
            mine = mine.iloc[np.linspace(0, len(mine) - 1, min(len(mine), 3), dtype=int)]
        yield src, solvers, mine


def experiment(cases, solvers, cap, deriv=None):
    from bench.competitive.experiments import (
        r1_dense,
        r3_large_n,
        r4_sparse,
        r6_batched,
        r10_mixtures,
    )

    if cases.suite.iloc[0] == "r6_batched":
        jobs = {
            (j["pid"], j["start"]): j
            for grid in ("full", "gaps")
            for j in r6_batched._build_queue(False, grid)
        }
        if deriv == "native":
            from bench.competitive.experiments import r10_native_batched

            run = r10_native_batched.run_cases
        else:
            run = r6_batched._run_cases
        return run([jobs[r.problem, r.start] for r in cases.itertuples()], solvers)
    binary = r10_mixtures.build_binary() if cases.suite.iloc[0] == "r10_mixtures" else None
    results = []
    for r in cases.itertuples():
        seed = int(r.problem.rsplit("/s", 1)[1])
        for solver in solvers:
            if r.suite in ("r1_dense", "r1_small"):
                spec = dict(family=r.model, p=r.p, n=r.m, seed=seed, suite=r.suite, deriv="numpy")
                row, err = r1_dense.run_one(spec, solver)
            elif r.suite == "r10_mixtures":
                case = dict(family=r.model, p=r.p, n=r.m, seed=seed)
                row = r10_mixtures.run_one(case, solver, binary)
                err = row["outcome"]
            elif r.suite == "r3_large_n":
                row, info = r3_large_n.run_one(
                    r.model, r.p, r.m, seed, solver, cap, deriv or "model"
                )
                err = info["message"]
            elif r.suite == "r4_sparse":
                # Recover the original seed input, before rounding peak counts.
                ratio = r.m // r.p
                (pt,) = [
                    p
                    for p in [*r4_sparse.P_GRID, 10000]
                    if r4_sparse.shape(r.model, p, ratio)[:2] == (r.p, r.m)
                ]
                errors = {}
                row = r4_sparse.run_one(r.model, pt, ratio, seed, solver, errors, [])
                err = errors.get(f"{r.problem}|{solver}")
            else:
                raise SystemExit(f"No replay adapter for {r.suite}")
            if row["outcome"] == "error":
                print(f"{r.problem} {solver}: {err}", file=sys.stderr)
            results.append(row)
    return results


def suite_fits(suite, cases, solvers, cap, tmp):
    """Build the complete seeded sequence before filtering, so random starts don't move.

    Returns one row per scored call, as a release sweep records them.
    """
    from bench import prepare
    from bench.baselines import BASELINES
    from bench.experiment import load_config
    from bench.fitter.export import export_problems
    from bench.fitter.run import bench_package, bench_varpro_rs, merge_records
    from bench.report import load_records
    from bench.runner import run_job
    from bench.scoring import score
    from bench.suites import build_problems
    from bench.suites.synthetic import make_warmup_fixture
    from bench.worker import _prepare

    fixture = {"nist_strd": "nist", "stringer2019_gratings": "stringer2019"}.get(suite, suite)
    if fixture in prepare.FILES and not (prepare.OUT / prepare.FILES[fixture][1]).exists():
        prepare.unpack(fixture)
    cfg = load_config(benchmark_config(suite))
    ids = set(cases.problem)
    problems = [p for p in build_problems(cfg, np.random.default_rng(cfg.seed)) if p.pid in ids]
    if {p.pid for p in problems} != ids:
        raise SystemExit(
            f"{suite} fixtures differ from the archived IDs. Run python -m bench.prepare."
        )
    _prepare(problems)
    # Each cap is a fresh call and the map scores only the sweep's last one, so run just that.
    path = tmp / f"{suite}.json"
    config = cfg.model_dump(mode="json") | {"budgets_ms": [cap]}
    export_problems(problems, dict(config=config, experiment=suite), path)
    doc = json.loads(path.read_text())
    plan = doc["meta"]
    plan["roster"] = plan["config"]["solvers"] = solvers
    path.write_text(json.dumps(doc))
    warm = make_warmup_fixture()
    parts = []
    for solver in solvers:
        dest = tmp / f"{suite}-{solver}.jsonl"
        parts.append((dest, [solver]))
        if solver == OURS:
            bench_package(path, dest, [cap], seed=cfg.seed)
        elif solver in BASELINES:
            for start in warm.starts:
                run_job(warm, start, solver, cap)
            fits = [
                run_job(p, start, solver, cap, cfg.full_history)
                for p in problems
                for start in p.starts
            ]
            meta = plan | {"type": "meta", "config": plan["config"] | {"solvers": [solver]}}
            dest.write_text("".join(json.dumps(r) + "\n" for r in [meta, *fits, {"type": "end"}]))
        else:
            bench_varpro_rs(
                path,
                dest,
                [cap],
                ("--seed", str(cfg.seed)),
                timeout=cfg.watchdog_s + 60,
                solver=solver,
            )
    records = tmp / f"{suite}.jsonl"
    merge_records(plan, parts, records)
    meta, fits, _ = load_records(records)
    if meta["issues"]:
        raise SystemExit(f"Incomplete {suite} run: {'; '.join(meta['issues'])}. No verdict.")
    return score(meta, fits)


def measure(tax, src, solvers, cases):
    if src.get("release"):
        with TemporaryDirectory() as tmp:
            scored = Path(tmp) / "checkpoints.csv"
            pd.concat(
                [
                    suite_fits(s, g, solvers, src["cap_ms"], Path(tmp))
                    for s, g in cases.groupby("suite")
                ]
            ).to_csv(scored, index=False)
            df = checkpoints.cases(scored, tax["datasets"])
        return df.merge(cases[cm.CASE_KEY], on=cm.CASE_KEY)
    return pd.DataFrame(experiment(cases, solvers, src["cap_ms"], src.get("deriv")))


def pilot(tax, src, solvers, cases, out):
    script = (cm.BASE / src["log"]).with_name("scale_pilot.py")
    wrapper = """import runpy,sys
from bench.competitive.experiments import peak_rss_kib
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name="__main__")
print("peak_rss_kib="+str(peak_rss_kib()))
"""
    log = out / "pilot.txt"
    with log.open("w") as f:
        for p in cases.p:
            for solver in solvers:
                subprocess.run(
                    [sys.executable, "-c", wrapper, str(script), str(int(p)), solver],
                    stdout=f,
                    timeout=120,
                    check=True,
                )
    return cm.pilot_rows(tax, src, cm.read_pilot(log))


def check_dependencies(solvers):
    from bench.baselines import BASELINES, missing
    from bench.fitter.run import ensure_binary, native_solvers

    required = {req for s in solvers for req in missing("ceres_lm" if s == "ceres_sparse" else s)}
    if required:
        raise SystemExit(
            "Missing dependencies: "
            + ", ".join(sorted(required))
            + ". See docs/competitive/methodology.md#rerun-a-box or select --against."
        )
    native = (
        solvers
        - BASELINES.keys()
        - {OURS, "sarah", "scipy_l_bfgs", "scipy_trf_sparse", "ceres_sparse", "vp_lapack"}
    )
    if native:
        absent = native - set(native_solvers(ensure_binary()))
        if absent:
            raise SystemExit(f"Missing native solvers: {sorted(absent)}")


def describe(rows):
    # Memory includes the pilot, so compare across targets before choosing a winner.
    ranked = cm.least_favourable(rows.fillna({"target": ""}), True)
    return ranked.sort_values(["rank", "d", "t", "m", "competitor"]).drop_duplicates("competitor")


def report(old, new, args):
    def summary(r, sample=False):
        ratio = "rss_ratio" if args.view == "memory" else "time_ratio"
        interval = "rss_ratio" if args.view == "memory" else "ratio"
        metrics = ""
        if args.view == "runtime":
            metrics = f" success {r.success_symbfitrs:.1%}/{r.success_competitor:.1%}"
        if pd.notna(r.get(ratio)):
            metrics += f" {r[ratio]:.2f}x"
            if not sample and pd.notna(r.get(interval + "_lo")):
                metrics += f" [{r[interval + '_lo']:.2f}, {r[interval + '_hi']:.2f}]"
        return ("sample" if sample else r.status) + metrics

    print(
        "Ratios: competitor / symbfitrs (higher favours symbfitrs). Success: symbfitrs / competitor."
    )
    for _, r in new.iterrows():
        key = ["source", "competitor", "objective"]
        base = old[(old[key] == r[key]).all(axis=1)].iloc[0]
        print(f"{r.source} / {r.competitor} / {r.objective} / {r.cases} cases")
        print("  Published", summary(base))
        print("  Local    ", summary(r, args.quick))
    if "competitive" in set(new.objective):
        print("Best found is taken over the fitters run here, not the whole sweep.")
    if args.quick:
        print("Quick sample only. No box verdict.")
        return
    if args.against:
        print("Single competitor only. No box verdict.")
        return
    scored = [*cm.ORDER, "unsolved"]
    if set(old[old.status.isin(scored)].competitor) - set(new[new.status.isin(scored)].competitor):
        print("Insufficient comparable results. No box verdict.")
        return
    for label, rows in (("Published", old), ("Local", new)):
        first = describe(rows).iloc[0]
        print(f"{label} box: {first.status} (worst: {first.competitor})")


def replay(args, tax):
    reg = pd.read_csv(cm.BASE / "register.csv")
    if args.cmd == "list":
        for (row, b, view), group in reg.groupby(["row", "bin", "view"], sort=False):
            print(f"{row} {box_id(b)}  {view}  {', '.join(sorted(set(group.competitor)))}")
        return 0
    rows = select(reg, args)
    jobs = list(plans(tax, rows, args.quick))
    print(f"{args.row} {args.bin} · {args.view} " + (args.target if args.view == "runtime" else ""))
    for src, solvers, cases in jobs:
        fits = len(cases) * len(solvers)
        cap = src.get("cap_ms", 120000 if src["kind"] == "pilot" else tax["policy"]["cap_ms"])
        print(
            f"{src['id']}: {len(cases)} cases × {len(solvers)} fitters = {fits} fits, "
            f"{fits * cap / 1000:g} s total if every fit uses {cap:g} ms (excludes setup)."
        )
        if "rss_mib" in cases:
            print(
                f"  Published peak for symbfitrs: {cases.rss_mib.max():,.0f} MiB. Local needs may differ."
            )
    if args.estimate:
        return 0
    for src, _, _ in jobs:
        if src.get("replay") is False:
            raise SystemExit(f"No replay adapter for {src['id']}. Select --against without it.")
    from bench.fitter.run import local_package

    if os.getenv("SYMBFITRS_BENCH_RELEASE"):
        raise SystemExit("Unset SYMBFITRS_BENCH_RELEASE to test this checkout.")
    _, info = local_package()
    os.environ.update(SINGLE_THREAD_ENV)
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    # Native-derivative sources build their own rivals on first use.
    check_dependencies({s for src, solvers, _ in jobs if not src.get("deriv") for s in solvers})
    root = cm.ROOT / "results" / "competitive"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix=args.row + "-", dir=root))
    print(f"Local build {info} · {out}", flush=True)
    (out / "run.json").write_text(
        json.dumps(dict(build=info, platform=platform.platform(), args=vars(args)), indent=2)
    )
    scores = []
    for src, solvers, cases in jobs:
        if src["kind"] == "pilot":
            scores.extend(pilot(tax, src, solvers, cases, out))
            continue
        df = measure(tax, src, solvers, cases)
        path = out / (src["id"] + ".csv")
        df.to_csv(path, index=False)
        expected = cases[cm.CASE_KEY + ["p", "m"]].merge(
            pd.DataFrame({"solver": solvers}), how="cross"
        )
        keys = list(expected)
        if (
            len(df) != len(expected)
            or df.duplicated(keys).any()
            or len(df.merge(expected, on=keys)) != len(expected)
        ):
            raise SystemExit(f"Incomplete or mismatched {src['id']} fits. No verdict. See {path}")
        if df.outcome.eq("error").any() or (
            args.view == "memory" and pd.to_numeric(df.rss_mib, errors="coerce").isna().any()
        ):
            raise SystemExit(f"Failed fit or missing memory measurement. No verdict. See {path}")
        # A preview shows the observed ratio even below the publication minimum.
        policy = tax["policy"] | {"min_paired_cases": 1} if args.quick else tax["policy"]
        scores.extend(cm.sweep_rows(tax | {"policy": policy}, src | {"cases": path}))
    new = select(pd.DataFrame(scores), args)
    if set(zip(rows.source, rows.competitor, strict=True)) != set(
        zip(new.source, new.competitor, strict=True)
    ):
        raise SystemExit("Missing comparison. No verdict.")
    # Source IDs identify the original case sets. Do not copy hosted run metadata to local fits.
    new.drop(
        columns=["url", "date", "symbfitrs", "hardware", "caveat", "status", "grade"]
        if args.quick
        else ["url", "date", "symbfitrs", "hardware", "caveat"]
    ).to_csv(out / "comparisons.csv", index=False)
    report(rows, new, args)
    return 0
