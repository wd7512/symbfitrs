"""The timing decision, pooled over several hosted runners (DECISIONS_0_3_0.md, 2026-12-22).

One runner's M is off by its own amount (placement, CPU: the SD between runners is 0.15-0.3%,
and no number of passes on that runner removes it). So ``[timing] machines`` runners each time
base and candidate on themselves, and this module combines their mean log-ratios:

* non-regression: pooled M >= ``early_pass_m`` passes and <= ``early_fail_m`` fails at once;
  in between the answer is ``more``, and with twice the runners M >= ``pass_m`` passes;

* gain (speed mode's LTC): pass when the pooled mean exceeds ``z(1 - alpha)`` standard errors,
  the larger of the model's and the one the runner means show;
* areas (``area``), LTC only (STC has as few as one case in an area): each also needs
  M >= ``area_m`` (below it, ``more`` runners first), as does each panel family of
  ``FAMILY_FLOOR`` cases. A speed-up may instead show in one area,
  as M >= ``area_gain_m`` at level alpha / areas, with overall M >= ``pass_m``.

One more runner does the quality check alone. A decision needs its summary, and any runner
that failed (a lost case, a known-failed build) fails it.

``python -m bench.gate.pool SUMMARY_JSON... --summary-json OUT --summary-md OUT`` writes the
pooled summary in the shape ``ledger.entry`` reads.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from .memory import table as memory_table
from .policy import POLICY

EXIT = {"pass": 0, "fail": 1, "more": 0}
KEYS = ("stage", "mode", "perf", "quality", "base_sha", "cand_sha", "delta_loc", "panel")


# Suites of the map's structured row (docs/competitive/taxonomy.toml).
# Groups of at least this many timed cases get a line of their own.
FAMILY_FLOOR = 13
STRUCTURED = frozenset(
    {"shapes", "stringer2019", "xps_spectra", "soil_retention", "impedance", "ecoli_growth"}
)


def area(case_id: str) -> str | None:
    """The kind of problem a timed case counts towards, as on the competitive map.
    Separable and structured models above 99 parameters are areas of their own, so that
    the many small ones cannot hide them."""
    head, _, rest = case_id.partition("/")
    if head == "area":
        kind, size = rest.split("/")
        large = int(size[1:].split("-")[0]) > 99
        return f"{kind}_large" if large and kind in ("separable", "structured") else kind
    if head == "compact_scale":
        return "structured" if rest.startswith("coupled_tanh") else "separable"
    if head in STRUCTURED:
        return "structured"
    return None if head == "pstr_investment" else "dense_small"


def by_area(summaries: list[dict]) -> dict[str, list[dict]]:
    """``summaries`` cut down to each area's cases: per pass, the mean of their log ratios."""
    out = {}
    for summary in summaries:
        passes = summary["timing"]["passes"]
        groups = {}
        for case in passes[0].get("cases", {}):
            groups.setdefault(area(case), []).append(case)
        groups.pop(None, None)
        for name, ids in groups.items():
            logs = [{"log_m": statistics.fmean(p["cases"][i] for i in ids)} for p in passes]
            out.setdefault(name, []).append(summary | {"timing": {"passes": logs}})
    return dict(sorted(out.items()))


def by_family(summaries: list[dict]) -> dict[str, list[dict]]:
    """Like ``by_area``, for each panel family with at least ``FAMILY_FLOOR`` timed cases."""
    ids = summaries[0]["timing"]["passes"][0].get("cases", {})
    families = {}
    for case in ids:
        families.setdefault(case.split("/")[0], []).append(case)
    families.pop("area", None)
    return {
        f"family/{name}": [
            summary
            | {
                "timing": {
                    "passes": [
                        {"log_m": statistics.fmean(p["cases"][i] for i in cases)}
                        for p in summary["timing"]["passes"]
                    ]
                }
            }
            for summary in summaries
        ]
        for name, cases in sorted(families.items())
        if len(cases) >= FAMILY_FLOOR
    }


def runner_stats(summary: dict, floor: float) -> dict:
    logs = [p["log_m"] for p in summary["timing"]["passes"]]
    n = len(logs)
    mean = sum(logs) / n
    return {
        "cpu": (summary.get("runner") or {}).get("model"),
        "passes": n,
        "mean_log": mean,
        "m": math.exp(mean),
        "sd": max(statistics.stdev(logs) if n > 1 else floor, floor),
    }


def timing_test(mode: str, q: dict, stage: str) -> str:
    """Which test applies: ``gainer`` (speed mode's LTC) or ``non_regression``."""
    if q["s_cand"] > q["s_base"] or mode != "speed" or stage != "ltc":
        return "non_regression"
    return "gainer"


def pooled(summaries: list[dict]) -> tuple[list[dict], float, float]:
    """Each runner's statistics, their mean log M and its standard error."""
    timing = POLICY["timing"]
    stats = [runner_stats(s, timing["sigma_floor"]) for s in summaries]
    n = len(stats)
    mean = sum(r["mean_log"] for r in stats) / n
    model_var = sum(timing["sigma_runner"] ** 2 + r["sd"] ** 2 / r["passes"] for r in stats) / n**2
    se = math.sqrt(max(model_var, statistics.variance([r["mean_log"] for r in stats]) / n))
    return stats, mean, se


def gained(mean: float, se: float, tests: int = 1) -> bool:
    return mean > statistics.NormalDist().inv_cdf(1 - POLICY["timing"]["alpha"] / tests) * se


def lines(runtime: str | None) -> dict[str, float]:
    """The families with a line of their own, for the one build the exception names."""
    one_off = POLICY["exception"]
    return {one_off["family"]: one_off["area_m"]} if runtime == one_off["runtime"] else {}


def judge_areas(
    test: str,
    result: str,
    mean: float,
    runners: int,
    areas: dict,
    families: dict | None = None,
    own: dict | None = None,
) -> str:
    """``result`` with each area's (mean, se) taken into account. A family has the same line,
    but a speed-up cannot show in a family alone."""
    timing = POLICY["timing"]
    in_one = any(
        math.exp(m) >= timing["area_gain_m"] and gained(m, se, len(areas))
        for m, se in areas.values()
    )
    if test == "gainer" and in_one and math.exp(mean) >= timing["pass_m"]:
        result = "pass"
    if result != "fail" and any(
        math.exp(m) < (own or {}).get(name, timing["area_m"])
        for name, (m, _) in (areas | (families or {})).items()
    ):
        return "more" if test != "gainer" and runners == timing["machines"] else "fail"
    return result


def decide(test: str, mean: float, se: float, runners: int) -> str:
    timing = POLICY["timing"]
    if test == "gainer":
        passed = gained(mean, se)
    else:
        m = math.exp(mean)
        if runners == timing["machines"] and timing["early_fail_m"] < m < timing["early_pass_m"]:
            return "more"
        passed = m >= timing["early_pass_m" if runners == timing["machines"] else "pass_m"]
    return "pass" if passed else "fail"


def combine(summaries: list[dict]) -> dict:
    timing, k = POLICY["timing"], POLICY["timing"]["machines"]
    checks = [s for s in summaries if s.get("part") == "quality"]
    timed = [s for s in summaries if s.get("part") != "quality"]
    first = (checks or summaries)[0]
    out = {key: first.get(key) for key in KEYS}
    out["runner"] = {"model": "pooled", "features": []}
    failures = list(dict.fromkeys(f for s in summaries for f in s.get("failures", [])))
    if first.get("memory"):
        out["memory"] = first["memory"]  # the quality runner's, report only
    results = {s.get("result") for s in timed}
    bases = {s["quality"]["runtime_base"] for s in summaries}
    candidates = {s["quality"]["runtime_cand"] for s in summaries}
    if len(checks) != 1:
        failures.append(f"{len(checks)} quality summaries, expected 1")
    elif len(timed) not in (k, 2 * k):
        failures.append(f"{len(timed)} runner summaries, expected {k} or {2 * k}")
    elif len(bases) != 1 or len(candidates) != 1:
        failures.append("the runners did not all build the same builds")
    elif not failures and results == {"pass"}:  # identical builds: nothing was timed
        return out | {"timing": timed[0].get("timing"), "failures": [], "result": "pass"}
    elif not failures and results != {"timed"}:
        failures.append(f"runner results {sorted(map(str, results))}: not all timed")
    if failures:
        return out | {"failures": failures, "result": "fail"}
    stats, mean, se = pooled(timed)
    n = len(stats)
    areas = {name: pooled(cut)[1:] for name, cut in by_area(timed).items()}
    families = {name: pooled(cut)[1:] for name, cut in by_family(timed).items()}
    test = timing_test(first["mode"], first["quality"], first["stage"])
    result = decide(test, mean, se, n)
    own = lines(first["quality"].get("runtime_cand"))
    if first["stage"] == "ltc":
        result = judge_areas(test, result, mean, n, areas, families, own)
    out["timing"] = {
        "test": test,
        "outcome": result,
        "passes": [p for s in timed for p in s["timing"]["passes"]],
        "m": {
            "m": math.exp(mean),
            "low": math.exp(mean - 1.96 * se),
            "high": math.exp(mean + 1.96 * se),
            "passes": sum(r["passes"] for r in stats),
        },
        "runners": stats,
        "areas": {name: math.exp(m) for name, (m, _) in (areas | families).items()},
    }
    judged = out["timing"]["areas"] if first["stage"] == "ltc" else {}
    low = [f"{k} {v:.4f}" for k, v in judged.items() if v < own.get(k, timing["area_m"])]
    # A failed speed claim may be tried again under another mode; a measured slowdown may not
    # (ledger.failed), so it is recorded as the test it broke.
    if result == "fail" and (low or math.exp(mean) < timing["pass_m"]):
        out["timing"]["test"] = "non_regression"
    out["failures"] = (
        [f"{test} test failed: pooled M {math.exp(mean):.4f} over {n} runners"]
        + [f"area below {timing['area_m']}: {', '.join(low)}"] * bool(low)
        if result == "fail"
        else []
    )
    out["result"] = result
    return out


def markdown(summary: dict) -> str:
    lines = [f"# Gate v2 {summary['stage'].upper()} pooled · {summary['result'].upper()}", ""]
    timing = summary.get("timing") or {}
    if "runners" in timing:
        m = timing["m"]
        lines += [
            f"{timing['test']} over {len(timing['runners'])} runners: M {m['m']:.4f} "
            f"[{m['low']:.4f}, {m['high']:.4f}].",
            "",
            "| Runner CPU | Passes | M | Pass SD |",
            "| --- | ---: | ---: | ---: |",
            *(
                f"| {r['cpu']} | {r['passes']} | {r['m']:.4f} | {r['sd']:.4f} |"
                for r in timing["runners"]
            ),
            "",
            "| Area | M |",
            "| --- | ---: |",
            *(f"| {k} | {v:.4f} |" for k, v in timing.get("areas", {}).items()),
        ]
    if summary.get("memory"):
        lines += memory_table(summary["memory"])
    if summary.get("failures"):
        lines += ["", "## Findings", "", *(f"- {f}" for f in summary["failures"])]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.gate.pool")
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--summary-md", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = combine([json.loads(p.read_text()) for p in args.summaries])
    for path in (args.summary_json, args.summary_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=1, allow_nan=False))
    args.summary_md.write_text(markdown(summary))
    print(f"gate v2 pooled {summary['stage']} {summary['result'].upper()}")
    return EXIT[summary["result"]]


if __name__ == "__main__":
    sys.exit(main())
