"""Score paired blocks and render per-case evidence."""

import json
import math
import re
import statistics
import subprocess

from scipy.stats import t

STATUSES = {"converged", "stalled", "deadline", "failure"}

# Tier 2 batch non-regression floor. Five hosted A/A runs on 74621ca with the repeated
# measurement gave batch LCBs 0.9583, 0.9777, 0.9833, 0.9874 and 0.9734, so the old 0.979
# floor rejected three identical-build runs. Operator ruling: 0.95 keeps identical builds green;
# a 5% increase (0.9524) sits just above the floor and a larger increase fails.
TIER2_BATCH_FLOOR = 0.95


def floor_for(args, name):
    if name == "batch_ms" and args.tier == "tier2":
        return TIER2_BATCH_FLOOR
    return 1.0 - args.noise


def paired_ratio(baseline, candidate):
    ratios = [a / b for a, b in zip(baseline, candidate, strict=True)]
    logs = [math.log(value) for value in ratios]
    mean = statistics.mean(logs)
    margin = float(t.ppf(0.95, len(logs) - 1)) * statistics.stdev(logs) / math.sqrt(len(logs))
    return {
        "ratio": math.exp(mean),
        "median": statistics.median(ratios),
        "lcb95": math.exp(mean - margin),
        "ucb95": math.exp(mean + margin),
        "pairs": ratios,
    }


def solved(case, record):
    if not valid(record) or record["status"] == "failure" or record["loss"] > case["target_loss"]:
        return False
    if case["truth"] is None:
        return True
    error = record.get("parameter_error")
    return error is not None and error <= case["param_tol"]


def valid(record):
    return (
        record.get("status") in STATUSES
        and record.get("finite_params") is True
        and record.get("loss") is not None
        and math.isfinite(record["loss"])
    )


def _median_metric(results, name):
    values = [r[name] for r in results if r.get(name) is not None]
    return statistics.median(values) if values else None


def _target_evidence(case, record):
    if "target_ms" not in record:
        return False
    target_ms = record["target_ms"]
    if target_ms is None:
        return record.get("loss") is not None and record["loss"] > case["target_loss"]
    return math.isfinite(target_ms) and target_ms >= 0


def _snapshot(case, results):
    return {
        "solved": all(solved(case, r) for r in results),
        "deadline_loss": _median_metric(
            [r for r in results if r.get("status") == "deadline"], "loss"
        ),
        "target_ms": _median_metric(results, "target_ms"),
        "target_evidence_complete": all(_target_evidence(case, r) for r in results),
        "rank_error": _median_metric(results, "rank_error"),
        "loss": _median_metric(results, "loss"),
        "parameter_error": _median_metric(results, "parameter_error"),
        "statuses": sorted({r.get("status") for r in results} & STATUSES),
        "invalid_rounds": [i + 1 for i, result in enumerate(results) if not valid(result)],
        "wall_ms": statistics.median(r["wall_ms"] for r in results),
        "rust_ms": _median_metric(results, "rust_ms"),
        "nonfinite_evaluations": max(
            (r["nonfinite"] for r in results if r.get("nonfinite") is not None), default=None
        ),
    }


def _metrics(pairs, batch_count):
    for pair in pairs:
        for block in pair:
            for record in block["cases"]:
                elapsed = record.get("rust_ms")
                if elapsed is None or not math.isfinite(elapsed):
                    raise ValueError(f"{record['id']}: non-finite or missing Rust timing")
    columns = {
        "wall_ms": [[block["wall_ms"] for block in side] for side in zip(*pairs, strict=True)],
        "rust_ms": [
            [sum(r["rust_ms"] for r in block["cases"][: -batch_count or None]) for block in side]
            for side in zip(*pairs, strict=True)
        ],
    }
    if batch_count:
        columns["batch_ms"] = [
            [block["batch_ms"] for block in side] for side in zip(*pairs, strict=True)
        ]
    if any(
        value is None or not math.isfinite(value) or value <= 0
        for values in columns.values()
        for side in values
        for value in side
    ):
        raise ValueError("non-finite or missing block timing")
    return {name: paired_ratio(*values) for name, values in columns.items()}


def _compile_ratio(pairs, batch_count):
    """Report-only paired ratio of total compile time, so fit-speed changes can be attributed."""
    sides = [
        [
            sum(r.get("compile_ms") or 0.0 for r in block["cases"][: -batch_count or None])
            for block in side
        ]
        for side in zip(*pairs, strict=True)
    ]
    if all(value > 0 for side in sides for value in side):
        return paired_ratio(*sides)
    return None


def _speed_failures(summary, args):
    metrics = summary["metrics"]
    if args.aa:
        summary["observed_noise"] = max(
            max(1.0 - stat["lcb95"], 1.0 - 1.0 / stat["ucb95"]) for stat in metrics.values()
        )
        if not getattr(args, "aa_gate", False):
            return []
    if args.tier == "tier3":
        return []  # _release_scores holds the release speed rule (DECISIONS_0_2_0.md §13)
    failures = []
    for name, stat in metrics.items():
        if args.mode == "speed" and name == args.metric:
            if stat["median"] <= 1.01 or stat["lcb95"] < 1.0:
                failures.append(f"{name} needs median speedup > 1.01 and LCB >= 1.00")
        elif stat["lcb95"] < floor_for(args, name):
            failures.append(
                f"{name} lower bound falls below the calibrated floor {floor_for(args, name):.4f}"
            )
    if args.mode == "speed" and args.metric not in metrics:
        failures.append(f"missing primary timing metric {args.metric}")
    return failures


def _case_table(cases, pairs, failures):
    expected = [case["id"] for case in cases]
    if len(expected) != len(set(expected)):
        raise ValueError("duplicate case identifiers in the frozen workload")
    for round_n, pair in enumerate(pairs, 1):
        for label, block in zip(("base", "candidate"), pair, strict=True):
            ids = [r["id"] for r in block["cases"]]
            if ids != expected:
                missing = sorted(set(expected) - set(ids))
                extra = sorted(set(ids) - set(expected))
                raise ValueError(
                    f"{label} round {round_n}: wrong case manifest; missing {missing}; extra {extra}"
                )
    table = {}
    for index, case in enumerate(cases):
        base, cand = [
            _snapshot(case, [block["cases"][index] for block in side])
            for side in zip(*pairs, strict=True)
        ]
        table[case["id"]] = {
            "base": base,
            "candidate": cand,
            "target_loss": case["target_loss"],
            "param_tol": case["param_tol"] if case["truth"] is not None else None,
            "rank_deficient": case["rank_deficient"],
            "budget_ms": case["budget_ms"],
            "regressed": base["solved"] and not cand["solved"],
        }
        row = table[case["id"]]
        row["quality_not_applicable"] = {}
        required = {"target_ms": lambda record, case=case: _target_evidence(case, record)}
        if case["truth"] is None:
            row["quality_not_applicable"]["parameter_error"] = "no reference parameters"
        else:
            required["parameter_error"] = lambda record: record.get("parameter_error") is not None
        if case.get("minimum_norm") is None:
            row["quality_not_applicable"]["rank_error"] = "no minimum-norm reference"
        else:
            required["rank_error"] = lambda record: record.get("rank_error") is not None
        if base["deadline_loss"] is None or cand["deadline_loss"] is None:
            row["quality_not_applicable"]["deadline_loss"] = "requires deadline fits on both sides"
        if base["nonfinite_evaluations"] is None:
            row["quality_not_applicable"]["nonfinite"] = "baseline does not expose evaluation count"
        else:
            required["nonfinite"] = lambda record: record.get("nonfinite") is not None
        for label, blocks in zip(("base", "candidate"), zip(*pairs, strict=True), strict=True):
            for name, present in required.items():
                missing = [
                    n for n, block in enumerate(blocks, 1) if not present(block["cases"][index])
                ]
                if missing:
                    failures.append(f"{case['id']}: missing {label} {name} in rounds {missing}")
        if base["invalid_rounds"] or cand["invalid_rounds"]:
            failures.append(
                f"{case['id']}: invalid status, parameters or loss "
                f"in base rounds {base['invalid_rounds']} and candidate rounds {cand['invalid_rounds']}"
            )
    return table


def _worse(base, cand, floor):
    """-1, 0 or 1: whether `cand` is better, within tolerance of, or worse than `base`."""
    slack = max(floor, 0.001 * abs(base))
    return (cand > base + slack) - (cand < base - slack)


DRIFT = (
    ("loss", 1e-14, "median loss"),
    ("deadline_loss", 1e-14, "loss at the deadline"),
    ("parameter_error", 1e-7, "parameter recovery"),
    ("nonfinite_evaluations", 0, "non-finite evaluation count"),
)


def _case_quality(table, failures, drift):
    """Block on regressions; report how the remaining case metrics moved.

    A case blocks only when the candidate loses something the baseline had: a solved case,
    the baseline's loss target, a minimum-norm reference, or a fit without solver failure.
    Loss, deadline loss, parameter error and non-finite counts move whenever a solver change
    alters a trajectory, including on cases neither build solves, so they are reported in
    both directions and never block (DECISIONS_0_2_0.md §12).
    """
    failures.extend(
        f"CASE_REGRESSION {case_id}" for case_id, row in table.items() if row["regressed"]
    )
    for case_id, row in table.items():
        base, cand = row["base"], row["candidate"]
        if base["loss"] is None or cand["loss"] is None:
            continue  # The invalid measurement is already a failure.
        for key, floor, label in DRIFT:
            if base[key] is not None and cand[key] is not None:
                direction = _worse(base[key], cand[key], floor)
                if direction:
                    drift["worse" if direction > 0 else "better"].append(f"{case_id}: {label}")
        if base["rank_error"] is not None and (
            cand["rank_error"] is None or cand["rank_error"] > base["rank_error"] + 1e-8
        ):
            failures.append(f"{case_id}: minimum-norm rank-deficient solution worsened")
        if "failure" in cand["statuses"] and "failure" not in base["statuses"]:
            failures.append(f"{case_id}: candidate introduced solver failure")
        if (
            base["target_ms"] is not None
            and cand["target_ms"] is None
            and cand["target_evidence_complete"]
        ):
            failures.append(f"{case_id}: candidate did not reach baseline loss target")


def _release_scores(summary, failures):
    if "batch_ms" not in summary["metrics"]:
        failures.append("Tier 3 requires a batch throughput result")
    for name, stats in summary["metrics"].items():
        if stats["lcb95"] < 1.0:
            failures.append(f"{name}: Tier 3 requires LCB >= 1.00 (no slower than the baseline)")
    if summary["cand_loc"] > 3000:
        failures.append("Tier 3 requires at most 3,000 production lines")
    base_bytes, cand_bytes = summary["base_bytes"], summary["cand_bytes"]
    if not base_bytes or not cand_bytes or cand_bytes > 0.90 * base_bytes:
        failures.append("Tier 3 requires a wheel at least 10% smaller than the published wheel")


def compare(summary, cases, pairs, args):
    batch = [
        {**case, "id": "batch/" + case["id"]}
        for case in cases
        if case["batch"] and args.tier != "tier1"
    ]
    failures = summary.setdefault("failures", [])
    evidence_failures = []
    table = _case_table(cases + batch, pairs, evidence_failures)
    regressions = []
    drift = {"worse": [], "better": []}
    _case_quality(table, regressions, drift)
    summary["quality_drift"] = drift
    base_solved = sum(row["base"]["solved"] for row in table.values())
    cand_solved = sum(row["candidate"]["solved"] for row in table.values())
    summary.update(
        cases=table,
        base_solved=base_solved,
        cand_solved=cand_solved,
        delta_solved=cand_solved - base_solved,
        batch_cases=len(batch),
        metrics=_metrics(pairs, len(batch)),
        compile_ms=_compile_ratio(pairs, len(batch)),
    )
    if "batch_ms" in summary["metrics"] and args.tier == "tier2":
        summary["batch_floor"] = TIER2_BATCH_FLOOR
    if cand_solved < base_solved:
        regressions.append("total solved cases decreased")
    summary["quality_failures"] = evidence_failures + regressions
    failures.extend(evidence_failures)
    if not args.aa:
        failures.extend(regressions)
    if not args.aa and args.mode == "simplify" and summary["delta_loc"] >= 0:
        failures.append("simplification must reduce production LoC")
    if not args.aa and args.mode == "accuracy":
        if not args.reproducer and cand_solved <= base_solved:
            failures.append("accuracy mode requires more solved cases or a named reproducer")
        for key in args.reproducer:
            if key not in table or not table[key]["candidate"]["solved"]:
                failures.append(f"candidate did not solve required reproducer {key}")
    if args.tier == "tier3":
        _release_scores(summary, failures)
    speed_failures = _speed_failures(summary, args)
    summary["speed_failures"] = speed_failures
    fingerprints = summary.get("runtime_sha256")
    summary["identical_runtime"] = bool(fingerprints and fingerprints[0] == fingerprints[1])
    identity_evidence = summary["identical_runtime"] and args.mode in ("feature", "simplify")
    if getattr(args, "aa_gate", False) or not (args.advisory_speed or identity_evidence):
        failures.extend(speed_failures)
    if args.tier == "tier1" and summary["measurement_s"] >= 10:
        failures.append("Tier 1 measurement exceeded the 10 s limit")
    summary["passed"] = not failures


def _git(*args):
    return subprocess.check_output(["git", *args], text=True)


def loc_at(sha):
    rust_roots = ("src/", "rust/src/")
    old_native = {
        "main.rs",
        "ceres_native.rs",
        "gsl_native.rs",
        "minpack_crate.rs",
        "varpro_crate.rs",
    }
    loc = 0
    for path in _git("ls-tree", "-r", "--name-only", sha).splitlines():
        rust = path.startswith(rust_roots) and path.endswith(".rs")
        python = path.startswith("python/symbfitrs/") and path.endswith(".py")
        if not (rust or python) or path.rsplit("/", 1)[-1] in old_native:
            continue
        code = _git("show", f"{sha}:{path}")
        if rust:
            code = re.split(r"(?m)^#\[cfg\(test\)\]\s*$", code, maxsplit=1)[0]
        comment = "//" if rust else "#"
        loc += sum(
            bool(line.strip()) and not line.lstrip().startswith(comment)
            for line in code.splitlines()
        )
    return loc


def write_report(summary, markdown, machine):
    for path in (markdown, machine):
        path.parent.mkdir(parents=True, exist_ok=True)
    machine.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    verdict = "PASS" if summary["passed"] else "FAIL"
    lines = [
        f"# {summary['tier'].title()} · {verdict}",
        "",
        f"Base `{summary['base_sha']}` · candidate `{summary['cand_sha']}`.",
        f"Mode **{summary['mode']}**. {summary['rounds']} paired blocks.",
    ]
    if summary.get("measurement_s") is not None:
        lines.append(
            f"Measured {summary['measurement_s']:.2f} s. "
            f"Workload SHA-256 `{summary['case_sha256']}`, "
            f"canonical `{summary.get('case_canonical_sha256', 'n/a')}`."
        )
    if "retry_measurement_s" in summary:
        lines.append(
            f"First measurement {summary['first_measurement_s']:.2f} s. "
            f"Retry {summary['retry_measurement_s']:.2f} s."
        )
    if "scoring_s" in summary:
        lines.append(
            f"Fixtures {summary['fixture_s']:.2f} s. Scoring {summary['scoring_s']:.2f} s."
        )
    if "cases" in summary:
        lines += [
            f"Solved {summary['base_solved']} → {summary['cand_solved']} across {len(summary['cases'])} cases. "
            f"Production LoC {summary['base_loc']} → {summary['cand_loc']} ({summary['delta_loc']:+}).",
            "",
            "| Metric | Median speedup | 95% lower bound |",
            "| --- | ---: | ---: |",
        ]
        lines.extend(
            f"| {name} | {stat['median']:.4f}× | {stat['lcb95']:.4f}× |"
            for name, stat in summary["metrics"].items()
        )
        if summary.get("compile_ms"):
            stat = summary["compile_ms"]
            lines.append(
                f"| compile_ms (report only) | {stat['median']:.4f}× | {stat['lcb95']:.4f}× |"
            )
    if "batch_floor" in summary:
        lines.append(f"Tier 2 batch floor {summary['batch_floor']:.3f}.")
    if summary.get("base_bytes") is not None and summary.get("cand_bytes") is not None:
        lines.append(f"Wheel bytes {summary['base_bytes']} → {summary['cand_bytes']}.")
    if summary.get("identical_runtime") and not summary.get("calibration"):
        lines += ["", "The separate builds installed byte-identical package code."]
    if "observed_noise" in summary:
        lines += ["", f"A/A observed noise floor {summary['observed_noise']:.2%}."]
        blocking = set(summary.get("failures", []))
        diagnostics = [note for note in summary.get("quality_failures", []) if note not in blocking]
        if diagnostics:
            lines += ["", "## A/A quality observations", ""]
            lines.extend(f"- {note}" for note in diagnostics)
    notes = summary.get("failures", []) or summary.get("speed_failures", [])
    if notes:
        lines += ["", "## Findings", ""]
        lines.extend(f"- {note}" for note in notes)
    if drift := summary.get("quality_drift"):
        worse, better = drift["worse"], drift["better"]
        if worse or better:
            lines += [
                "",
                "## Quality drift (report only)",
                "",
                f"{len(worse)} case metrics moved worse and {len(better)} moved better; "
                "drift does not block unless a case regresses.",
            ]
            if worse:
                lines += ["", "<details>", "<summary>Worse</summary>", ""]
                lines.extend(f"- {note}" for note in worse)
                lines += ["", "</details>"]
    if cases := summary.get("cases"):
        lines += [
            "",
            "<details>",
            "<summary>Per-case results</summary>",
            "",
            "| Case | Solved base → candidate | Median loss base → candidate | Status base → candidate |",
            "| --- | --- | --- | --- |",
        ]
        for key, row in cases.items():
            a, b = row["base"], row["candidate"]
            lines.append(
                f"| {key} | {a['solved']} → {b['solved']} | {a['loss']} → {b['loss']} | "
                f"{', '.join(a['statuses'])} → {', '.join(b['statuses'])} |"
            )
        lines += ["", "</details>"]
    markdown.write_text("\n".join(lines) + "\n")
    print(f"{summary['tier']} {verdict} ({summary['base_sha'][:8]} → {summary['cand_sha'][:8]})")
