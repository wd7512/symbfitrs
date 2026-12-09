"""Gate v2 inputs from a pull request, and the ``Bench:`` line check (PLAN_0_3_0.md §6.3).

``python -m bench.gate.pr inputs`` writes base, candidate, mode and perf to GITHUB_OUTPUT from
the pull_request event. ``python -m bench.gate.pr bench-line SUMMARY`` checks that the head
commit's message carries ``Bench: <first 12 hex of the candidate's bench hash>``.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

MODE = re.compile(r"(?im)^Gate: (speed|accuracy|feature|simplify)\b")
PERF = re.compile(r"(?im)^Perf: yes\s*$")
BENCH = re.compile(r"(?m)^Bench: ([0-9a-f]{12})\s*$")


def options(body: str) -> tuple[str, bool]:
    match = MODE.search(body or "")
    return (match.group(1) if match else "feature"), bool(PERF.search(body or ""))


def bench_line(message: str) -> str | None:
    found = BENCH.findall(message)
    return found[-1] if found else None


def _inputs():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    pr = event["pull_request"]
    mode, perf = options(pr.get("body"))
    values = {
        "base": pr["base"]["sha"],
        "candidate": pr["head"]["sha"],
        "mode": mode,
        "perf": str(perf).lower(),
        "number": pr["number"],
    }
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        for key, value in values.items():
            print(f"{key}={value}", file=output)


def _check(summary_path: Path):
    summary = json.loads(summary_path.read_text())
    sha = summary["cand_sha"]
    message = subprocess.check_output(["git", "log", "-1", "--format=%B", sha], text=True)
    expected = summary["quality"]["bench_cand"][:12]
    found = bench_line(message)
    if found != expected:
        print(f"head commit {sha[:12]} must end its message with 'Bench: {expected}' (has {found})")
        return 1
    print(f"Bench: {expected} matches")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["inputs"]:
        _inputs()
        return 0
    if argv[:1] == ["bench-line"] and len(argv) == 2:
        return _check(Path(argv[1]))
    print("usage: python -m bench.gate.pr inputs | bench-line SUMMARY_JSON", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
