"""The ratchet (DECISIONS_0_3_0.md §6.7): dev may not be slower than the fastest build so far.

The record is a commit, not a stored timing: each comparison builds and times it again beside
dev, so a lucky measurement cannot set a bar that dev never reached. It moves to dev only on a
clear win (``[ratchet] move_m``). While dev is behind it, pull requests are timed against the
record instead of dev, so only a change that wins the speed back passes.

``python -m bench.gate.record show|behind --ledger L`` prints the record (``behind``: only if
dev is behind it, which also covers a case lost against it); ``append --ledger L --head SHA [--summary JSON]`` records a comparison of
the record with ``SHA``, or without a summary makes ``SHA`` the record.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from .ledger import read
from .policy import POLICY


def latest(entries: list[dict]) -> dict | None:
    return next((e for e in reversed(entries) if e["stage"] == "record"), None)


def update(entries: list[dict], head: str, summary: dict | None) -> dict:
    """The entry for comparing the record with ``head``; without a summary, a new record."""
    previous = latest(entries)
    record, behind, m = head, False, None
    if previous and summary:
        # A second draw could clear a "behind" or move the record on luck.
        if any(e["stage"] == "record" and e["head"] == head for e in entries):
            raise ValueError(f"{head} was already compared: that decision stands")
        m = ((summary.get("timing") or {}).get("m") or {}).get("m")
        behind = summary["result"] != "pass"
        quality = summary.get("quality") or {}
        # A lost case is a decision too, though nothing was timed for it.
        lost = quality.get("lost") or quality.get("s_cand", 0) < quality.get("s_base", 0)
        if summary["result"] == "more" or behind and m is None and not lost:
            raise ValueError(f"no decision: {summary['result']} {summary.get('failures')}")
        if behind or m is None or m < POLICY["ratchet"]["move_m"]:
            record = previous["record"]
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": "record",
        "record": record,
        "head": head,
        "behind": behind,
        "m": m,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.gate.record")
    parser.add_argument("action", choices=("show", "behind", "append"))
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--head")
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    entries = read(args.ledger)
    previous = latest(entries)
    if args.action != "append":
        if previous and (args.action == "show" or previous["behind"]):
            print(previous["record"])
        return 0
    summary = json.loads(args.summary.read_text()) if args.summary else None
    entry = update(entries, args.head, summary)
    with args.ledger.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
