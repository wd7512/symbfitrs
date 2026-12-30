"""The gate decision ledger (PLAN_0_3_0.md §6.3).

CI appends every gate v2 decision to ``ledger.jsonl`` on the orphan branch ``gate-ledger``.
A build (``runtime_sha256``) that already failed in the same mode and stage is rejected
without timing: a decided test is final (DECISIONS_0_3_0.md §3.4), so resubmitting the same
code changes nothing. The key is the build, not the bench hash: the hash depends on the
runner's CPU (docs/plans/GATE_V2_VALIDATION.md), the build does not.

A failure stands when the panel changes (a new panel is no second try; ``panel`` records
which one was measured), and a failed non-regression test stands in every mode: changing the
``Gate:`` line is no second try either.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from .policy import POLICY


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def excused(entry: dict) -> bool:
    """The one recorded failure that policy.toml's exception sets aside."""
    one_off = POLICY["exception"]
    return (entry.get("runtime"), entry.get("head_sha")) == (
        one_off["runtime"],
        one_off["failed_head"],
    )


def failed(entries: list[dict], runtime: str, mode: str, stage: str) -> dict | None:
    """The earlier failure that decides this build's ``stage`` in ``mode``, if any."""
    return next(
        (
            e
            for e in entries
            if e.get("runtime") == runtime
            and (e["mode"] == mode or e.get("test") == "non_regression")
            and e["stage"] == stage
            and e["result"] == "fail"
            and not excused(e)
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
    add = sub.add_parser("append", help="record a decision")
    add.add_argument("--ledger", type=Path, required=True)
    add.add_argument("--summary", type=Path, required=True)
    add.add_argument("--pr")
    add.add_argument("--head-sha", required=True)
    args = parser.parse_args(argv)
    if args.action == "check":
        earlier = failed(read(args.ledger), args.runtime, args.mode, args.stage)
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
