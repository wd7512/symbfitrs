"""Replay panel-v4 calibration. Run from the checkout with python -m docs.calibration.replay_panel_v4."""

import json
import math
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path

from bench.gate import pool, sprt
from bench.gate.policy import POLICY
from bench.gate.run import design

DATA = Path(__file__).with_name("panel-v4-paired.json")
SHIFTS = (-0.02, -0.01, -0.005, 0, 0.005, 0.01, 0.02)


def replay(row, shift):
    plan = design(row["stage"])
    hypothesis = sprt.Hypotheses.non_regression(POLICY["timing"]["delta"])
    xs = []
    for value in row["xs"]:
        xs.append(value + math.log1p(shift))
        outcome, _ = sprt.state(xs, hypothesis, plan)
        if outcome != "continue":
            return outcome
    raise ValueError("short calibration series")


def pooled_replay(rows, shift):
    speed = POLICY["timing"]["speed"]
    summaries = []
    for row in rows:
        passes = [{"log_m": x + math.log1p(shift)} for x in row["xs"][: speed["passes"]]]
        summaries.append({"result": "pooled", "timing": {"passes": passes}})
    groups = combinations(summaries, speed["runners"])
    return Counter(pool.combine(list(group))["result"] for group in groups)


def report(rows):
    for stage in ("stc", "ltc", "prerelease"):
        series = [r for r in rows if r["stage"] == stage]
        if not series:
            continue
        for version in ("v3", "v4"):
            sample = [r for r in series if r["version"] == version]
            if not sample:
                continue
            spread = math.sqrt(statistics.mean(statistics.variance(r["xs"]) for r in sample))
            bias = statistics.mean(statistics.mean(r["xs"]) for r in sample)
            print(version, stage, len(sample), f"SD {spread:.6f} mean {bias:+.6f}")
            if stage != "prerelease" and len(sample[0]["xs"]) == design(stage).max_passes:
                for shift in SHIFTS:
                    print(f"  {shift:+.1%}", dict(Counter(replay(r, shift) for r in sample)))
                    if stage == "ltc" and shift >= 0:
                        print("    pooled", dict(pooled_replay(sample, shift)))
        if "job" not in series[0]:
            continue
        pairs = {}
        for r in series:
            pair = pairs.setdefault(r["job"], {})
            assert r["identical"] and not r["lost"] and r["version"] not in pair
            pair[r["version"]] = r
        for key in ("times", "elapsed", "seconds" if stage == "prerelease" else "quality"):
            measure = statistics.median if key == "times" else float
            ratios = []
            for pair in pairs.values():
                a, b = pair["v3"], pair["v4"]
                assert a["cpu"] == b["cpu"] and a["sha"] == b["sha"]
                ratios.append(measure(b[key]) / measure(a[key]))
            print(key, f"paired median {statistics.median(ratios):.4f}")


if __name__ == "__main__":
    for name, rows in json.loads(DATA.read_text()).items():
        print(name)
        report(rows)
