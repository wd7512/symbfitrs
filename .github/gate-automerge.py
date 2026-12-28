"""Merge a PR that passed gate v2 LTC, or label it for the owner (PLAN_0_3_0.md §6.8)."""

import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.gate.automerge import (  # noqa: E402
    check_reasons,
    content_reasons,
    history_reasons,
    inline_test_reasons,
    mode_reasons,
    path_reasons,
)

REPO = os.environ["GITHUB_REPOSITORY"]
OWN_CHECKS = tuple(os.environ.get("OWN_CHECKS", "").split(","))
# The mode the gate judged the PR in (its plan job's output), not the PR body now: a body
# edited after the gate ran must not change how the PR merges. Missing means the owner.
MODE = os.environ.get("GATE_MODE", "")
POLICY = tomllib.loads(Path("bench/gate/policy.toml").read_text())["automerge"]


def api(path, *args):
    out = subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}", *args], text=True)
    return json.loads(out) if out.strip() else None


def ledger():
    """The gate's recorded decisions."""
    out = subprocess.check_output(
        ["gh", "api", "-H", "Accept: application/vnd.github.raw"]
        + [f"repos/{REPO}/contents/ledger.jsonl?ref=gate-ledger"],
        text=True,
    )
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def pages(path):
    items, page = [], 1
    while True:
        batch = api(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        batch = batch.get("check_runs", batch) if isinstance(batch, dict) else batch
        items += batch
        if len(batch) < 100:
            return items
        page += 1


LABELS = ("needs-owner", "gate-v2-would-merge")


def label(number, name=None):
    """Leave only this run's verdict label: an earlier run's label is stale (#189 merged
    still carrying the needs-owner of a run whose checks had since gone green)."""
    current = {entry["name"] for entry in api(f"issues/{number}/labels")}
    for stale in sorted(current & set(LABELS) - {name}):
        api(f"issues/{number}/labels/{stale}", "-X", "DELETE")
    if name and name not in current:
        api(f"issues/{number}/labels", "-X", "POST", "-f", f"labels[]={name}")


def main():
    number, head = os.environ["PR_NUMBER"], os.environ["HEAD_SHA"]
    files = pages(f"pulls/{number}/files")
    reasons = mode_reasons(MODE) + path_reasons(files) + content_reasons(files)
    reasons += inline_test_reasons(files, lambda name: Path(name).read_text())
    reasons += history_reasons(ledger(), number)
    deadline = time.time() + 60 * POLICY["wait_minutes"]
    while True:
        checks = check_reasons(pages(f"commits/{head}/check-runs"), OWN_CHECKS)
        pending = [r for r in checks if r.endswith("has not completed")]
        if not pending or time.time() > deadline:
            break
        time.sleep(30)
    reasons += checks
    if reasons:
        print("needs the owner:\n" + "\n".join(f"- {r}" for r in reasons))
        label(number, "needs-owner")
        return 0
    if not POLICY["enabled"]:
        print("would merge (auto-merge is disabled in bench/gate/policy.toml)")
        label(number, "gate-v2-would-merge")
        return 0
    label(number)
    api(f"pulls/{number}/merge", "-X", "PUT", "-f", "merge_method=merge", "-f", f"sha={head}")
    print(f"merged PR {number} at {head}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
