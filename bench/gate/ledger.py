"""The gate decision ledger (PLAN_0_3_0.md §6.3).

CI appends every gate v2 decision to ``ledger.jsonl`` on the orphan branch ``gate-ledger``.
A bench hash that already failed in the same mode and stage is rejected without timing: a
decided test is final (DECISIONS_0_3_0.md §3.4), so resubmitting the same code changes
nothing.
"""

import argparse
import json
import sys
import time
from pathlib import Path


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def failed(entries: list[dict], bench: str, mode: str, stage: str) -> dict | None:
    """The earlier failed decision for this hash, mode and stage, if any."""
    return next(
        (
            e
            for e in entries
            if e["bench"] == bench
            and e["mode"] == mode
            and e["stage"] == stage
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
        "bench": summary["quality"]["bench_cand"],
        "mode": summary["mode"],
        "stage": summary["stage"],
        "test": timing.get("test"),
        "llr": timing.get("llr"),
        "passes": len(timing.get("passes", [])),
        "m": (timing.get("m") or {}).get("m"),
        "result": summary["result"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.gate.ledger")
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("check", help="exit 1 if this hash already failed")
    check.add_argument("--ledger", type=Path, required=True)
    check.add_argument("--bench", required=True)
    check.add_argument("--mode", required=True)
    check.add_argument("--stage", required=True)
    add = sub.add_parser("append", help="record a decision")
    add.add_argument("--ledger", type=Path, required=True)
    add.add_argument("--summary", type=Path, required=True)
    add.add_argument("--pr")
    add.add_argument("--head-sha", required=True)
    args = parser.parse_args(argv)
    if args.action == "check":
        earlier = failed(read(args.ledger), args.bench, args.mode, args.stage)
        if earlier:
            print(f"bench {args.bench[:12]} already failed {args.mode} {args.stage}: {earlier}")
            return 1
        return 0
    summary = json.loads(args.summary.read_text())
    with args.ledger.open("a") as handle:
        handle.write(json.dumps(entry(summary, args.pr, args.head_sha)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
