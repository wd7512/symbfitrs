"""Run a release benchmark with the same harness and fixtures for both installed wheels."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG_DIR, SINGLE_THREAD_ENV
from .gate import BASELINE, FITTER, RULE_COLS, build, score_gate
from .report import load_records
from .scoring import best_at, fill_reference, ranking_scores
from .sprt import (
    DualGateConfig,
    combine_dual_gate,
    eb_quality_loss,
    indexed_cases,
    paired_keys,
    score_quality_pair,
)

MANIFEST = CONFIG_DIR / "release.toml"
EB_METHODS = {"independent", "pooled", "empirical_bayes", "empirical_bayes_pooled"}

# Hard release-policy bounds. A candidate may tighten these in its manifest, but it
# cannot weaken the gate past these limits or drop a benchmark that must ship.
MIN_SLOWDOWN_FLOOR = 0.90
MAX_LOSS_RTOL = 0.01
MAX_DEADLINE_LOSS_RTOL = 0.10
MAX_TAU_DROP = 0.05
MIN_REPEATS = 3
MAX_REPEATS = 21
MAX_LOSS_ATOL = 1e-6
MAX_DEADLINE_CLOCK_RTOL = 0.10
REQUIRED_BENCHMARKS = {
    "test": {
        "kind": "gate",
        "budgets": (1.0, 5.0, 10.0, 25.0),
        "all_starts": True,
        "shards": 4,
    },
    "rank": {
        "kind": "gate",
        "budgets": (10.0, 100.0),
        "all_starts": True,
        "shards": 4,
    },
    "empirical-bayes": {"kind": "eb", "suites": ("synthetic", "stringer")},
    "nist_strd": {
        "kind": "throughput",
        "budgets": (100.0,),
        "threads": (1, 2, 4),
        "repeats": 9,
    },
    "mgh": {
        "kind": "throughput",
        "budgets": (100.0,),
        "threads": (1, 2, 4),
        "repeats": 9,
    },
    "synthetic_scale": {
        "kind": "throughput",
        "budgets": (100.0,),
        "threads": (1, 2, 4),
        "repeats": 9,
    },
}


def _bounded(settings, name, low, high, *, upper_open=False):
    value = settings.get(name)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < low
        or (float(value) >= high if upper_open else float(value) > high)
    ):
        upper = "<" if upper_open else "<="
        raise ValueError(f"{name} must be in [{low}, {upper} {high}] (got {value!r})")
    return value


def validate_settings(settings, label="release settings"):
    """Reject thresholds that would weaken the release gate beyond its policy bounds."""
    repeats = settings.get("repeats")
    if isinstance(repeats, bool) or not isinstance(repeats, int):
        raise ValueError(f"{label}: repeats must be an integer")
    if not MIN_REPEATS <= repeats <= MAX_REPEATS:
        raise ValueError(
            f"{label}: repeats must be in [{MIN_REPEATS}, {MAX_REPEATS}] (got {repeats})"
        )
    _bounded(settings, "slowdown_floor", MIN_SLOWDOWN_FLOOR, 1.0, upper_open=True)
    _bounded(settings, "loss_rtol", 0.0, MAX_LOSS_RTOL)
    _bounded(settings, "loss_atol", 0.0, MAX_LOSS_ATOL)
    _bounded(settings, "deadline_loss_rtol", 0.0, MAX_DEADLINE_LOSS_RTOL)
    _bounded(settings, "deadline_clock_rtol", 0.0, MAX_DEADLINE_CLOCK_RTOL)
    _bounded(settings, "max_tau_drop", 0.0, MAX_TAU_DROP)
    return settings


def _missing_numbers(required, supplied, label):
    supplied = {float(value) for value in supplied}
    missing = [
        value
        for value in required
        if not any(
            math.isclose(float(value), other, rel_tol=0.0, abs_tol=1e-12) for other in supplied
        )
    ]
    if missing:
        raise ValueError(f"{label} is missing required values: {missing!r}")


def _missing_ints(required, supplied, label):
    supplied = {int(value) for value in supplied}
    missing = [value for value in required if int(value) not in supplied]
    if missing:
        raise ValueError(f"{label} is missing required values: {missing!r}")


def _validate_required_entry(name, entry, policy, manifest):
    kind = entry.get("kind")
    if kind != policy["kind"]:
        raise ValueError(f"release benchmark {name!r} must have kind {policy['kind']!r}")
    if policy["kind"] == "gate":
        if policy.get("all_starts") and entry.get("all_starts") is not True:
            raise ValueError(f"release benchmark {name!r} must run all starts")
        _missing_numbers(policy["budgets"], entry.get("budgets", []), f"{name} budgets")
        if int(entry.get("shards", 1)) < policy["shards"]:
            raise ValueError(f"release benchmark {name!r} needs at least {policy['shards']} shards")
    elif policy["kind"] == "eb":
        missing = set(policy["suites"]) - set(entry.get("suites", []))
        if missing:
            raise ValueError(f"release benchmark {name!r} is missing suites: {sorted(missing)!r}")
    else:
        _missing_numbers(policy["budgets"], entry.get("budgets", []), f"{name} budgets")
        _missing_ints(policy["threads"], entry.get("threads", []), f"{name} threads")
        repeats = entry.get("repeats", manifest.get("repeats"))
        if not isinstance(repeats, int) or isinstance(repeats, bool):
            raise ValueError(f"release benchmark {name!r} needs an integer repeat count")
        if repeats < policy["repeats"]:
            raise ValueError(
                f"release benchmark {name!r} needs at least {policy['repeats']} repeats"
            )


def validate_manifest(manifest):
    entries = indexed_cases(
        manifest["benchmark"], lambda entry: entry["name"], "release benchmarks"
    )
    if not entries or any(e.get("shards", 1) < 1 for e in entries.values()):
        raise ValueError("the release manifest must contain benchmarks with positive shard counts")
    missing = set(REQUIRED_BENCHMARKS) - set(entries)
    if missing:
        raise ValueError(f"release manifest is missing required benchmarks: {sorted(missing)!r}")
    validate_settings(manifest, "release manifest")
    for name, entry in entries.items():
        validate_settings({**manifest, **entry}, f"release benchmark {name!r}")
    for name, policy in REQUIRED_BENCHMARKS.items():
        _validate_required_entry(name, entries[name], policy, manifest)
    return entries


def matrix(manifest):
    entries = validate_manifest(manifest)
    return [
        {"name": name, "shard": shard}
        for name, entry in entries.items()
        for shard in range(entry.get("shards", 1))
    ]


def fixture(entry, shard, out):
    from .experiment import load_config
    from .fitter.run import export_config

    name = entry["name"]
    if entry["kind"] == "gate":
        build(out=out, allow_live_ref=True, all_starts=entry.get("all_starts", False))
        path = out / f"{name}.json"
    else:
        path = out / f"{name}.json"
        export_config(load_config(CONFIG_DIR / f"{name}.toml"), path)

    doc = json.loads(path.read_text())
    shards = entry.get("shards", 1)
    if shards > 1:
        # Keep every equation for a curve together for ranking.
        groups = {}
        for problem in doc["problems"]:
            rec = problem["record"]
            key = (rec["dataset"], rec["curve"]) if name == "rank" else problem["pid"]
            groups.setdefault(key, []).append(problem)
        doc["problems"] = [p for group in list(groups.values())[shard::shards] for p in group]
        path.write_text(json.dumps(doc))
    return path, {(p["pid"], start) for p in doc["problems"] for start, _ in p["starts"]}


def run_worker(spec, output, python):
    env = {**os.environ, **SINGLE_THREAD_ENV}
    if spec["kind"] == "eb":
        cmd = [
            python,
            "-m",
            "bench.eb",
            "run",
            "--out",
            str(output.parent),
            "--suites",
            *spec["suites"],
        ]
    else:
        cmd = [python, "-m", "bench.release_gate", "worker", json.dumps(spec), str(output)]
    subprocess.run(cmd, check=True, env=env)


def score_round(
    entry, paths, expected, cfg, hard_failures, deadline_loss_rtol, deadline_clock_rtol
):
    kind = entry["kind"]
    budgets = entry.get("budgets", [])
    timing = {}
    key = lambda r: (r["solver"], r["problem"], r["start"])  # noqa: E731
    if kind == "eb":
        key = lambda r: (r["suite"], r["setting"], r["n"], r["seed"], r["method"])  # noqa: E731
        records = [
            [r for r in map(json.loads, p.read_text().splitlines()) if r["method"] in EB_METHODS]
            for p in paths
        ]
        for rows in records:
            paired_keys(set(entry["suites"]), {r["suite"] for r in rows}, "EB suites")
            settings = {key(r)[:-1] for r in rows}
            paired_keys(
                {(*k, m) for k in settings for m in EB_METHODS},
                {key(r) for r in rows},
                "EB methods",
            )
            for r in rows:
                r["best_loss"] = eb_quality_loss(r)
        timing["EB"] = [sum(float(r["time_s"]) for r in rows) for rows in records]
    else:
        loaded = [load_records(p) for p in paths]
        threads = entry.get("threads", [1])
        solvers = [f"{FITTER}_t{n}" for n in threads] if kind == "throughput" else [FITTER]
        expected_keys = {(solver, *k) for solver in solvers for k in expected}
        for _, rows, tail in loaded:
            paired_keys(
                expected_keys, {key(r) for r in rows.to_dict("records")}, "fixture vs records"
            )
            if "truncated" in tail or tail.get("end", {}).get("completed") != len(expected_keys):
                raise ValueError("benchmark did not complete the fixture")
        for n in threads:
            timing[n] = [float(meta["wall_s"][str(n)]) for meta, _, _ in loaded]
        if kind == "gate":
            shared = fill_reference(pd.concat([rows for _, rows, _ in loaded], ignore_index=True))
            rules = shared.groupby("problem")[RULE_COLS].first()
            rules["ref_loss"] = shared.groupby("problem")["ref"].first()
            rules["ref_mode"] = "given"
            frames = [score_gate(p, budgets, rules) for p in paths]
            if entry["name"] == "rank":
                ranks = [
                    ranking_scores(frame.assign(solver=solver), budgets)
                    for frame, solver in zip(frames, (BASELINE, FITTER), strict=True)
                ]
                if any(r is None for r in ranks):
                    raise ValueError("rank fixture has no comparable curves")
            records = [frame.to_dict("records") for frame in frames]
        else:
            records = [rows.to_dict("records") for _, rows, _ in loaded]

    base, cand = [indexed_cases(rows, key, "release records") for rows in records]
    regressions = set()
    for k in paired_keys(base, cand, "release case identities"):
        b, c = base[k], cand[k]
        deadline = kind != "eb" and "deadline" in (b["status"], c["status"])
        losses = (float(b["best_loss"]), float(c["best_loss"]))
        q, failure = score_quality_pair(
            *losses,
            base_status=b.get("status", ""),
            cand_status=c.get("status", ""),
            base_nonfinite=b.get("n_nonfinite", 0),
            cand_nonfinite=c.get("n_nonfinite", 0),
            rtol=cfg.loss_rtol,
            atol=cfg.loss_atol,
            label=str(k),
        )
        if failure:
            hard_failures.append(failure)
        elif deadline:
            budget = max(budgets)
            b_hist_t = np.asarray(b.get("hist_t_ms", []), dtype=float)
            b_hist_loss = np.asarray(b.get("hist_loss", []), dtype=float)
            c_hist_t = np.asarray(c.get("hist_t_ms", []), dtype=float)
            c_hist_loss = np.asarray(c.get("hist_loss", []), dtype=float)
            if (
                not b_hist_t.size
                or not c_hist_t.size
                or not b_hist_loss.size
                or not c_hist_loss.size
            ):
                hard_failures.append(f"{k}: missing history for deadline comparison")
                continue

            def achieved(record, cutoff, times, losses):
                return best_at(times, losses, cutoff)

            # Both sides are judged at the same wall-clock budget. In particular a
            # converged/stalled baseline is never evaluated before its final sample.
            first = (
                achieved(b, budget, b_hist_t, b_hist_loss),
                achieved(c, budget, c_hist_t, c_hist_loss),
            )
            if not (math.isfinite(first[0]) and math.isfinite(first[1])):
                hard_failures.append(f"{k}: no loss at the {budget:g}ms deadline")
                continue
            checks = [first]
            # Also compare the achieved final losses. The clock tolerance only lets
            # an endpoint that landed just past the budget count as the deadline
            # result; it never moves the baseline's cutoff earlier.
            end_tolerance = budget * (1 + deadline_clock_rtol)
            final = (
                achieved(b, end_tolerance, b_hist_t, b_hist_loss),
                achieved(c, end_tolerance, c_hist_t, c_hist_loss),
            )
            if math.isfinite(final[0]) and math.isfinite(final[1]):
                checks.append(final)
            for base_loss, cand_loss in checks:
                timed_score, _ = score_quality_pair(
                    base_loss, cand_loss, rtol=deadline_loss_rtol, atol=cfg.loss_atol
                )
                if timed_score < 0:
                    regressions.add((f"loss@{budget:g}ms", k))
                    break
        elif q < 0:
            if kind == "eb":
                regressions.add(("loss", k))
            else:
                hard_failures.append(f"{k}: settled final loss {losses[0]} -> {losses[1]}")
        if kind == "gate":
            for budget in budgets:
                if b[f"ok_{budget:g}"] and not c[f"ok_{budget:g}"]:
                    regressions.add((f"target@{budget:g}ms", k))
    if kind == "gate" and entry["name"] == "rank":
        b_rank, c_rank = ranks
        for budget in budgets:
            bt = b_rank.loc[BASELINE, ("tau", budget)]
            ct = c_rank.loc[FITTER, ("tau", budget)]
            if math.isfinite(bt) and (not math.isfinite(ct) or ct < bt - cfg.max_tau_drop):
                regressions.add((f"ranking tau@{budget:g}ms", entry["name"]))
    for times in timing.values():
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError("missing or invalid release timing")
    return set(base), regressions, {k: math.log(b / c) for k, (b, c) in timing.items()}


def run(entry, manifest, args):
    if "benchmark" in manifest:
        validate_manifest(manifest)
    settings = {**manifest, **entry}
    validate_settings(settings, f"release benchmark {entry['name']!r}")
    repeats = settings["repeats"]
    if args.min_speedup is not None and not (
        math.isfinite(args.min_speedup) and args.min_speedup > 0
    ):
        raise ValueError("min_speedup must be finite and positive")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = dict(entry)
    expected = set()
    if entry["kind"] != "eb":
        path, expected = fixture(entry, args.shard, args.out)
        spec["fixture"] = str(path)
    deadline_clock_rtol = settings["deadline_clock_rtol"]
    # An explicit value <= 1.0 means "no slowdown"; values above 1.0 are a real
    # improvement target. The hard policy floor is still enforced by the manifest.
    speed_floor = (
        args.min_speedup
        if args.min_speedup is not None and args.min_speedup > 1
        else settings["slowdown_floor"]
    )
    cfg = DualGateConfig(
        loss_rtol=settings["loss_rtol"],
        loss_atol=settings["loss_atol"],
        max_tau_drop=settings["max_tau_drop"],
        target_speedup=speed_floor,
        speed_min_samples=repeats,
        require_speedup=True,
    )
    timing = {}
    regressions = Counter()
    hard_failures = []
    pythons = (args.base_python, args.cand_python)
    expected_cases = None
    measured_rounds = 0

    def round_paths(index):
        paths = []
        for side in ("base", "cand"):
            path = args.out / f"{index}-{side}" / "records.jsonl"
            path.parent.mkdir(exist_ok=True)
            paths.append(path)
        return paths

    def run_round(index):
        paths = round_paths(index)
        # Alternate which side goes first. Odd indexes start with the candidate,
        # even indexes with the baseline, so the measured sample is order-balanced.
        order = [0, 1] if index % 2 == 0 else [1, 0]
        for i in order:
            run_worker(spec, paths[i], pythons[i])
        return paths

    # Warm up both interpreters/harnesses before measuring. The first round pays
    # cold-start costs and is discarded for both timing and quality.
    run_round(0)

    for repeat in range(repeats):
        for half in range(2):
            index = 1 + 2 * repeat + half
            paths = run_round(index)
            cases, misses, samples = score_round(
                entry,
                paths,
                expected,
                cfg,
                hard_failures,
                settings["deadline_loss_rtol"],
                deadline_clock_rtol,
            )
            measured_rounds += 1
            if expected_cases is None:
                expected_cases = cases
            else:
                paired_keys(expected_cases, cases, "release cases across repeats")
            regressions.update(misses)
            for key, value in samples.items():
                timing.setdefault(key, []).append(value)
            if hard_failures:
                break
        if hard_failures:
            break

    # A regression seen in any measured round blocks the release. Per-case
    # majorities let a candidate rotate which case regresses in each repeat.
    confirmed = [
        f"{metric} regressed on {case} in {n}/{measured_rounds} measured rounds"
        for (metric, case), n in regressions.items()
        if n
    ]
    report_quality = [0] * len(expected_cases)
    reports = [
        combine_dual_gate(report_quality, samples, cfg, hard_failures + confirmed)
        for samples in timing.values()
    ]
    passed = bool(reports) and all(r.decision == "pass" for r in reports)
    summary = "\n\n".join(
        result.to_markdown(f"{entry['name']} shard {args.shard}, timing group {key}")
        for key, result in zip(timing, reports, strict=True)
    )
    text = summary + f"\n\nTiming-sensitive case regressions observed: {len(regressions)}\n"
    (args.out / "summary.md").write_text(text)
    document = {
        "benchmark": entry["name"],
        "shard": args.shard,
        "passed": passed,
        "decision": "pass" if passed else "fail",
        "measured_rounds": measured_rounds,
        "repeats": repeats,
        "n_cases": len(expected_cases or ()),
        "regressions": [
            f"{metric} regressed on {case} in {n}/{measured_rounds} measured rounds"
            for (metric, case), n in sorted(regressions.items())
            if n
        ],
        "hard_failures": hard_failures,
        "timing_groups": {
            str(key): result.to_dict() for key, result in zip(timing, reports, strict=True)
        },
    }
    (args.out / "summary.json").write_text(json.dumps(document, indent=2) + "\n")
    print(text)
    return passed


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        from .fitter.run import bench_package

        spec = json.loads(sys.argv[2])
        threads = (
            {f"{FITTER}_t{n}": n for n in spec["threads"]} if spec["kind"] == "throughput" else 1
        )
        bench_package(
            Path(spec["fixture"]),
            Path(sys.argv[3]),
            spec["budgets"],
            threads=threads,
            installed_package=True,
        )
        return

    manifest = tomllib.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("matrix", "datasets", "run"))
    parser.add_argument("--name")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--base-python")
    parser.add_argument("--cand-python")
    parser.add_argument("--min-speedup", type=float)
    parser.add_argument("--report-only", action="store_true", help="report but exit zero")
    parser.add_argument("--out", type=Path, default=Path("release-results"))
    args = parser.parse_args()
    validate_manifest(manifest)
    if args.action == "matrix":
        print(json.dumps({"include": matrix(manifest)}))
    elif args.action == "datasets":
        print(" ".join(manifest["datasets"]))
    else:
        entry = next(b for b in manifest["benchmark"] if b["name"] == args.name)
        passed = run(entry, manifest, args)
        raise SystemExit(0 if passed or args.report_only else 1)


if __name__ == "__main__":
    main()
