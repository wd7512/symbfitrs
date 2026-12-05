"""Resolve the paired benchmark inputs from the GitHub event."""

import json
import os
import re
import subprocess
from pathlib import Path

INTEGRATION = ("dev-2-0", "dev", "main")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def merge_base(head):
    for target in ("origin/dev-2-0", "origin/dev"):
        try:
            return git("merge-base", head, target)
        except subprocess.CalledProcessError:
            continue
    raise ValueError("no merge-base with origin/dev-2-0 or origin/dev")


def select(event_name, event, branch, head):
    if event_name == "pull_request":
        return event["pull_request"]["base"]["sha"], event["pull_request"]["head"]["sha"]
    if event_name == "workflow_dispatch":
        return event.get("inputs", {}).get("comparison_base") or head, head
    if event_name != "push":
        raise ValueError(f"unsupported event {event_name}")
    if branch in INTEGRATION:
        return event["before"], head
    return merge_base(head), head


def options(pr):
    description = pr.get("body") or ""
    match = re.search(
        r"(?im)^Gate: (speed|accuracy|feature|simplify)(?: +(wall_ms|rust_ms|batch_ms))?\s*$",
        description,
    )
    mode, metric = match.groups() if match else ("feature", None)
    reproducers = re.findall(r"(?im)^Reproducer: (reproducer/[a-z0-9-]+)\s*$", description)
    return mode, metric or "wall_ms", ",".join(reproducers)


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    event_name = os.environ["GITHUB_EVENT_NAME"]
    head = git("rev-parse", "HEAD")
    base, candidate = select(event_name, event, os.environ["GITHUB_REF_NAME"], head)
    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) and int(sha, 16) for sha in (base, candidate)):
        raise ValueError("event did not supply a valid Git revision")
    if candidate != head:
        raise ValueError(f"checkout {head} differs from expected candidate {candidate}")
    if base == candidate and event_name != "workflow_dispatch":
        raise ValueError("comparing a commit with itself requires explicit A/A calibration")
    mode, metric, reproducers = options(event.get("pull_request", {}))
    values = dict(base=base, candidate=candidate, mode=mode, metric=metric, reproducers=reproducers)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        for key, value in values.items():
            print(f"{key}={value}", file=output)


if __name__ == "__main__":
    main()
