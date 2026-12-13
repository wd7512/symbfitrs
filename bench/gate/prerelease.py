"""Pre-release evidence: ``dev`` against the last release (PLAN_0_3_0.md §6.9).

Blocking (``passed`` false):

* any lost panel case in the deterministic quality run;
* M clearly slower: the upper end of its 95% interval below ``1 - delta`` (once the timing
  thresholds are calibrated);
* on the full workload (``workload.py``), a one-sided sign test at ``sign_alpha`` finding
  significantly more lost than gained cases (DECISIONS_0_3_0.md §5.3); a raw net loss alone never blocks.

The panel quality run uses PORTABLE_ENV like the PR gate, so S does not depend on the
runner's CPU. The full workload runs natively: it fits at each case's normal budget, where
the deadline is part of the result.

Reported only: M with its interval, batch throughput, and the sign test per stratum. The
owner reads the report before dispatching promote; a measured slowdown is a blocker unless
the owner records an exception (§3.13).
"""

import math
import tempfile
import time
from pathlib import Path

from .panel import stage_cases, stratum
from .policy import POLICY
from .run import PORTABLE_ENV, portable_stage_cases, quality_run, timing_run
from .workers import ask, worker, write_cases
from .workload import build_compact_v4_workload
from .workload import solved as case_solved

PRE = POLICY["prerelease"]


def sign_test(lost: int, gained: int) -> float:
    """One-sided p-value of at least ``lost`` losses among ``lost + gained`` changed cases."""
    n = lost + gained
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(lost, n + 1)) / 2**n


def full_workload(base_python, cand_python, log=print) -> dict:
    """Each case once per build at its normal budget, builds alternating case by case."""
    cases = build_compact_v4_workload()
    solved = {"base": [], "cand": []}
    with tempfile.TemporaryDirectory(prefix="symbfitrs-pre-") as tmp:
        casefile = write_cases(cases, Path(tmp) / "workload.json")
        with worker(base_python, casefile) as base, worker(cand_python, casefile) as cand:
            sides = (("base", base), ("cand", cand))
            for i, case in enumerate(cases):
                for side, proc in sides if i % 2 == 0 else sides[::-1]:
                    record = ask(proc, f"fitone {i} 1")
                    solved[side].append(case_solved(case, record))
                if i % 1000 == 999:
                    log(f"full workload: {i + 1} of {len(cases)} cases")
    per_stratum = {}
    for case, b, c in zip(cases, solved["base"], solved["cand"], strict=True):
        counts = per_stratum.setdefault(stratum(case["id"]), {"lost": [], "gained": []})
        if b and not c:
            counts["lost"].append(case["id"])
        elif c and not b:
            counts["gained"].append(case["id"])
    lost = [cid for counts in per_stratum.values() for cid in counts["lost"]]
    gained = [cid for counts in per_stratum.values() for cid in counts["gained"]]
    return {
        "cases": len(cases),
        "solved_base": sum(solved["base"]),
        "solved_cand": sum(solved["cand"]),
        "lost": lost,
        "gained": gained,
        "p_value": sign_test(len(lost), len(gained)),
        "strata": {
            key: {
                "lost": len(v["lost"]),
                "gained": len(v["gained"]),
                "p_value": sign_test(len(v["lost"]), len(v["gained"])),
            }
            for key, v in sorted(per_stratum.items())
            if v["lost"] or v["gained"]
        },
    }


def batch(base_python, cand_python) -> dict:
    """Report-only paired fit_many throughput on the workload's batch jobs (ratio > 1: faster)."""
    jobs = [case for case in build_compact_v4_workload() if case["batch"]]
    ratios = []
    with tempfile.TemporaryDirectory(prefix="symbfitrs-pre-") as tmp:
        casefile = write_cases(jobs, Path(tmp) / "batch.json")
        with worker(base_python, casefile) as base, worker(cand_python, casefile) as cand:
            repeats = PRE["batch_repeats"]
            for r in range(PRE["batch_rounds"]):
                order = (base, cand) if r % 2 == 0 else (cand, base)
                times = {id(proc): ask(proc, f"batch {repeats}")["ms"] for proc in order}
                ratios.append(times[id(base)] / times[id(cand)])
    logs = [math.log(r) for r in ratios]
    return {"jobs": len(jobs), "ratio": math.exp(sum(logs) / len(logs)), "rounds": ratios}


def evidence(args, log=print) -> dict:
    cases = portable_stage_cases("ltc")
    stc = portable_stage_cases("stc")
    stc_ids = {c["id"] for c in stc["timed"] + stc["frontier"]}
    summary = {"kind": "prerelease", "base_sha": args.base_sha, "cand_sha": args.cand_sha}
    start = time.perf_counter()
    q, _ = quality_run(
        args.base_python,
        args.cand_python,
        cases["timed"],
        cases["frontier"],
        stc_ids,
        PORTABLE_ENV,
    )
    summary["quality"] = q
    timing = timing_run(
        args.base_python,
        args.cand_python,
        stage_cases("ltc")["timed"],  # timing on native case data, as in the PR gate
        "non_regression",
        "ltc",
        PRE["passes"],
        log,
    )
    summary["timing"] = timing
    summary["batch"] = batch(args.base_python, args.cand_python)
    summary["full_workload"] = full_workload(args.base_python, args.cand_python, log)
    summary["seconds"] = time.perf_counter() - start
    failures = [f"panel case lost: {case}" for case in q["lost"]]
    high = timing["m"]["high"]
    if POLICY["timing"]["calibrated"] and high < 1.0 - POLICY["timing"]["delta"]:
        failures.append(f"clearly slower: M upper bound {high:.4f} < 1 - delta")
    full = summary["full_workload"]
    if full["p_value"] < PRE["sign_alpha"]:
        failures.append(
            f"full workload: {len(full['lost'])} lost vs {len(full['gained'])} gained, "
            f"sign test p = {full['p_value']:.4f} < {PRE['sign_alpha']}"
        )
    summary["failures"] = failures
    summary["passed"] = not failures
    return summary


def markdown(summary: dict) -> str:
    q, m = summary["quality"], summary["timing"]["m"]
    full, batch_ = summary["full_workload"], summary["batch"]
    lines = [
        f"# Gate v2 pre-release · {'PASS' if summary['passed'] else 'FAIL'}",
        "",
        f"Base `{summary['base_sha']}` (last release) · candidate `{summary['cand_sha']}`.",
        "",
        "| Evidence | Result |",
        "| --- | --- |",
        f"| Panel quality | lost {len(q['lost'])}, gained {len(q['gained'])}, "
        f"S {q['s_base']} → {q['s_cand']} |",
        f"| Speed M ({m['passes']} passes) | {m['m']:.4f} [{m['low']:.4f}, {m['high']:.4f}] |",
        f"| Batch throughput (report only) | {batch_['ratio']:.4f} over {batch_['jobs']} jobs |",
        f"| Full workload ({full['cases']} cases) | solved {full['solved_base']} → "
        f"{full['solved_cand']}; lost {len(full['lost'])}, gained {len(full['gained'])}; "
        f"sign test p = {full['p_value']:.4f} |",
    ]
    if full["strata"]:
        lines += [
            "",
            "| Stratum | Lost | Gained | p (report only) |",
            "| --- | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {key} | {v['lost']} | {v['gained']} | {v['p_value']:.4f} |"
            for key, v in full["strata"].items()
        ]
    if summary["failures"]:
        lines += ["", "## Findings", "", *(f"- {f}" for f in summary["failures"])]
    return "\n".join(lines) + "\n"
