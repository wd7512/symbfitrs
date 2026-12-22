"""The gate decision ledger (PLAN_0_3_0.md §6.3).

CI appends every gate v2 decision to ``ledger.jsonl`` on the orphan branch ``gate-ledger``.
A build (``runtime_sha256``) that already failed in the same mode and stage is rejected
without timing: a decided test is final (DECISIONS_0_3_0.md §3.4), so resubmitting the same
code changes nothing. The key is the build, not the bench hash: the hash depends on the
runner's CPU (docs/plans/GATE_V2_VALIDATION.md), the build does not.

A failure counts only against the panel it was measured on (``panel``, the pinned
``PANEL_SHA256``): a new panel version is a new test, so a build may be tried again on it.
Entries written before the field existed were all measured on panel-v1.
"""

import argparse
import json
import sys
import time
from pathlib import Path

PANEL_V1 = "4c08a04fa9dc550d8a8d0108d43cffc00bada22c9cceb4698f2fe9c2b5c7a4de"


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def failed(entries: list[dict], runtime: str, mode: str, stage: str, panel: str) -> dict | None:
    """The earlier failed decision for this build, mode, stage and panel, if any."""
    return next(
        (
            e
            for e in entries
            if e.get("runtime") == runtime
            and e["mode"] == mode
            and e["stage"] == stage
            and e.get("panel", PANEL_V1) == panel
            and e["result"] == "fail"
        ),
        None,
    )


def entry(summary: dict, pr, head_sha: str) -> dict:
    timing = summary.get("timing") or {}
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pr": pr,
        "head_sha": head_sha,
        "base_sha": summary.get("base_sha"),
        "timed_base": summary.get("timed_base"),
        "bench": summary["quality"]["bench_cand"],
        "runtime": summary["quality"]["runtime_cand"],
        "cpu": (summary.get("runner") or {}).get("model"),
        "mode": summary["mode"],
        "stage": summary["stage"],
        "panel": summary.get("panel"),
        "test": timing.get("test"),
        "llr": timing.get("llr"),
        "passes": len(timing.get("passes", [])),
        "m": (timing.get("m") or {}).get("m"),
        "result": summary["result"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.gate.ledger")
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("check", help="exit 1 if this build already failed")
    check.add_argument("--ledger", type=Path, required=True)
    check.add_argument("--runtime", required=True, help="the build's runtime_sha256")
    check.add_argument("--mode", required=True)
    check.add_argument("--stage", required=True)
    check.add_argument("--panel", default=PANEL_V1, help="the panel's PANEL_SHA256")
    add = sub.add_parser("append", help="record a decision")
    add.add_argument("--ledger", type=Path, required=True)
    add.add_argument("--summary", type=Path, required=True)
    add.add_argument("--pr")
    add.add_argument("--head-sha", required=True)
    args = parser.parse_args(argv)
    if args.action == "check":
        earlier = failed(read(args.ledger), args.runtime, args.mode, args.stage, args.panel)
        if earlier:
            print(f"build {args.runtime[:12]} already failed {args.mode} {args.stage}: {earlier}")
            return 1
        return 0
    summary = json.loads(args.summary.read_text())
    with args.ledger.open("a") as handle:
        handle.write(json.dumps(entry(summary, args.pr, args.head_sha)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
