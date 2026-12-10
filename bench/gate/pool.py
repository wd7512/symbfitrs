"""Speed mode's LTC decision, pooled over several hosted runners (owner, 2026-12-09).

A speed-up's size depends on the runner's CPU: #154 measured +0.85% on one AMD model and
+1.4% on another (GATE_V2_VALIDATION.md). One runner's gainer verdict therefore depends on
which machine GitHub hands out. Instead, ``[timing.speed] runners`` jobs each time base and
candidate on themselves for ``passes`` fixed passes (``run.decide`` returns ``pooled``), and
this module combines them:

* each runner's mean log-ratio ``m_r`` has variance ``sigma_runner**2 + s_r**2 / n_r``, with
  the pass SD ``s_r`` floored at the LTC ``sigma_floor``;
* the pooled mean is the plain mean of the ``m_r``; its standard error is the larger of the
  model's and the one the runner means themselves show;
* gainer: pass when the pooled mean exceeds ``z(1 - alpha)`` standard errors, a one-sided
  fixed-sample test of H0 ``mu = 0`` at level ``alpha``. At the policy's values its power at
  a ``gain`` speed-up is above ``1 - beta``.

Any runner that failed (a lost case, a known-failed build) fails the decision. A rising S
needs only non-regression: then every runner must pass it on its own.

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

EXIT = {"pass": 0, "fail": 1}


def z_quantile(p: float) -> float:
    return statistics.NormalDist().inv_cdf(p)


def runner_stats(summary: dict, floor: float) -> dict:
    logs = [p["log_m"] for p in summary["timing"]["passes"]]
    n = len(logs)
    sd = max(statistics.stdev(logs) if n > 1 else floor, floor)
    return {
        "cpu": (summary.get("runner") or {}).get("model"),
        "features": (summary.get("runner") or {}).get("features", []),
        "passes": n,
        "mean_log": sum(logs) / n,
        "sd": sd,
    }


def combine(summaries: list[dict]) -> dict:
    timing = POLICY["timing"]
    speed, floor = timing["speed"], timing["ltc"]["sigma_floor"]
    first = summaries[0]
    out = {
        key: first.get(key)
        for key in (
            "stage",
            "mode",
            "perf",
            "quality",
            "base_sha",
            "cand_sha",
            "delta_loc",
            "panel",
        )
    }
    out["runner"] = {"model": "pooled", "features": []}
    failures = [f for s in summaries for f in s.get("failures", [])]
    results = {s.get("result") for s in summaries}
    if len(summaries) != speed["runners"]:
        failures.append(f"{len(summaries)} runner summaries, expected {speed['runners']}")
    elif not failures and results == {"pass"}:
        # S rose: non-regression only, and it passed on every runner.
        out["timing"] = {"test": "non_regression", "outcome": "pass", "pooled": False}
        out["runners"] = [s.get("runner") for s in summaries]
        out["failures"] = []
        out["result"] = "pass"
        return out
    elif not failures and results != {"pooled"}:
        failures.append(f"runner results {sorted(map(str, results))}: not all pooled")
    if failures:
        out["failures"] = failures
        out["result"] = "fail"
        out["runners"] = [s.get("runner") for s in summaries]
        return out
    stats = [runner_stats(s, floor) for s in summaries]
    k = len(stats)
    pooled_mean = sum(r["mean_log"] for r in stats) / k
    model_var = sum(speed["sigma_runner"] ** 2 + r["sd"] ** 2 / r["passes"] for r in stats) / k**2
    observed_var = statistics.variance([r["mean_log"] for r in stats]) / k if k > 1 else 0.0
    se = math.sqrt(max(model_var, observed_var))
    threshold = z_quantile(1 - timing["alpha"]) * se
    power = 1 - statistics.NormalDist().cdf((threshold - math.log1p(timing["gain"])) / se)
    passed = pooled_mean > threshold
    half = 1.96 * se
    out["timing"] = {
        "test": "gainer",
        "outcome": "pass" if passed else "fail",
        "pooled": True,
        "threshold_log": threshold,
        "se_log": se,
        "power_at_gain": power,
        "llr": None,
        "passes": [p for s in summaries for p in s["timing"]["passes"]],
        "m": {
            "m": math.exp(pooled_mean),
            "low": math.exp(pooled_mean - half),
            "high": math.exp(pooled_mean + half),
            "passes": sum(r["passes"] for r in stats),
        },
        "runners": [r | {"m": math.exp(r["mean_log"])} for r in stats],
    }
    out["failures"] = (
        []
        if passed
        else [
            f"pooled gainer test failed: M {math.exp(pooled_mean):.4f} over {k} runners, "
            f"needs above {math.exp(threshold):.4f}"
        ]
    )
    out["result"] = "pass" if passed else "fail"
    return out


def markdown(summary: dict) -> str:
    lines = [f"# Gate v2 LTC (pooled speed test) · {summary['result'].upper()}", ""]
    timing = summary.get("timing")
    if timing and timing.get("pooled"):
        m = timing["m"]
        lines += [
            f"Gainer test over {len(timing['runners'])} runners: pooled M {m['m']:.4f} "
            f"[{m['low']:.4f}, {m['high']:.4f}], pass above "
            f"{math.exp(timing['threshold_log']):.4f} "
            f"(power at the {POLICY['timing']['gain']:.0%} speed-up: "
            f"{timing['power_at_gain']:.2f}).",
            "",
            "| Runner CPU | Features | Passes | M | Pass SD |",
            "| --- | --- | ---: | ---: | ---: |",
            *(
                f"| {r['cpu']} | {' '.join(r['features'])} | {r['passes']} | {r['m']:.4f} | "
                f"{r['sd']:.4f} |"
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
    print(f"gate v2 pooled ltc {summary['result'].upper()}")
    return EXIT[summary["result"]]


if __name__ == "__main__":
    sys.exit(main())
