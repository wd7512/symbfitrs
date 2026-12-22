"""Gate v2 inputs from a pull request (PLAN_0_3_0.md §6.3).

``python -m bench.gate.pr inputs`` writes base, candidate, mode and perf to
GITHUB_OUTPUT from the pull_request event. (The ``Bench:`` commit line is gone:
the bench hash depends on the machine, so an author's value cannot match CI's; owner,
2026-12-09.)
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MODES = ("speed", "accuracy", "feature", "simplify")
MODE = re.compile(r"(?im)^Gate:[ \t]*([a-z_]*)")
PERF = re.compile(r"(?im)^Perf: yes\s*$")


def options(body: str) -> tuple[str, bool]:
    """The PR's gate mode and perf flag. No ``Gate:`` line means feature; a ``Gate:`` line
    whose mode isn't known is an error, so a typo can't fall back to feature unnoticed."""
    match = MODE.search(body or "")
    mode = match.group(1).lower() if match else "feature"
    if mode not in MODES:
        raise ValueError(
            f"unknown gate mode {match.group(0).strip()!r}: use one of {', '.join(MODES)}"
        )
    return mode, bool(PERF.search(body or ""))


# Nothing under these reaches the wheel, so both builds would be identical.
OUTSIDE_BUILD = ("docs/", "tests/", "examples/", "bench/", ".github/")


def cannot_affect_speed(files: list[str]) -> bool:
    """Every changed path is outside the build. Unknown paths count as inside."""
    return bool(files) and all(
        f.startswith(OUTSIDE_BUILD) or ("/" not in f and f.endswith((".md", ".cff"))) for f in files
    )


def build_key(tree: str) -> str:
    """A hash of the ``git ls-tree HEAD`` entries that reach the wheel."""
    inside = []
    for line in tree.splitlines():
        kind, name = line.split()[1], line.split("\t", 1)[1]
        if not cannot_affect_speed([name + "/" if kind == "tree" else name]):
            inside.append(line)
    return hashlib.sha256("\n".join(inside).encode()).hexdigest()[:16]


def _changed(base: str, head: str) -> list[str]:
    command = ["git", "diff", "--no-renames", "--name-only", base, head, "--"]
    try:
        return subprocess.check_output(command, text=True).splitlines()
    except subprocess.CalledProcessError:  # e.g. a fork's head is not fetched: time it
        return []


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
        "skip": str(
            mode == "feature"
            and not perf
            and cannot_affect_speed(_changed(pr["base"]["sha"], pr["head"]["sha"]))
        ).lower(),
    }
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        for key, value in values.items():
            print(f"{key}={value}", file=output)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["inputs"]:
        _inputs()
        return 0
    if argv[:1] == ["key"]:
        print(build_key(subprocess.check_output(["git", "ls-tree", "HEAD"], text=True)))
        return 0
    print("usage: python -m bench.gate.pr inputs|key", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
