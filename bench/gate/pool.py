"""The timing decision, pooled over several hosted runners (DECISIONS_0_3_0.md, 2026-12-22).

One runner's M is off by its own amount (placement, CPU: the SD between runners is 0.15-0.3%,
and no number of passes on that runner removes it). So ``[timing] machines`` runners each time
base and candidate on themselves, and this module combines their mean log-ratios:

* non-regression: pooled M >= ``early_pass_m`` passes and <= ``early_fail_m`` fails at once;
  in between the answer is ``more``, and with twice the runners M >= ``pass_m`` passes;
* ``Gate: fix`` (allowance.py): the same test with its lower line;
* gain (speed mode's LTC): pass when the pooled mean exceeds ``z(1 - alpha)`` standard errors,
  the larger of the model's and the one the runner means show.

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

from .policy import POLICY

EXIT = {"pass": 0, "fail": 1, "more": 0}
KEYS = ("stage", "mode", "perf", "quality", "base_sha", "cand_sha", "delta_loc", "panel")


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


def decide(test: str, mean: float, se: float, runners: int, mode: str = "feature") -> str:
    timing = POLICY["timing"]
    # Under the fix allowance all three limits drop by the same amount.
    slack = timing["pass_m"] - POLICY["allowance"]["pass_m"] if mode == "fix" else 0.0
    if test == "gainer":
        passed = mean > statistics.NormalDist().inv_cdf(1 - timing["alpha"]) * se
    else:
        m = math.exp(mean) + slack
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
    results = {s.get("result") for s in timed}
    # The bases may differ: under `Gate: fix` runners time the anchor and quality judges dev.
    bases = {s["quality"]["runtime_base"] for s in (timed if first["mode"] == "fix" else summaries)}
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
    stats = [runner_stats(s, timing["sigma_floor"]) for s in timed]
    n = len(stats)
    mean = sum(r["mean_log"] for r in stats) / n
    model_var = sum(timing["sigma_runner"] ** 2 + r["sd"] ** 2 / r["passes"] for r in stats) / n**2
    se = math.sqrt(max(model_var, statistics.variance([r["mean_log"] for r in stats]) / n))
    test = timing_test(first["mode"], first["quality"], first["stage"])
    result = decide(test, mean, se, n, first["mode"])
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
    }
    out["failures"] = (
        [f"{test} test failed: pooled M {math.exp(mean):.4f} over {n} runners"]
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
        ]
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
