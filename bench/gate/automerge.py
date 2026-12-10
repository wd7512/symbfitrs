"""Which passing PRs may merge without the owner (PLAN_0_3_0.md §6.8, DECISIONS §3.11).

A PR that passed LTC merges automatically only if every changed path is in ``ALLOWED``, no
existing test is edited or removed, and every other check on the head commit passed. The
owner's Q5 decision allows edits and routes only deleted or loosened assertions; a loosened
assertion can't be told apart from a tightened one by path alone, so any change to an
existing test routes to the owner.
Anything else gets the ``needs-owner`` label. While ``[automerge] enabled`` is false in
``policy.toml`` the workflow only labels: ``gate-v2-would-merge`` instead of merging.
"""

ALLOWED = ("src/", "python/symbfitrs/", "tests/", ".github/changes/")
ALLOWED_FILES = ("CHANGELOG.md",)


def path_reasons(files: list[dict]) -> list[str]:
    """Reasons a PR's changed files need the owner (``pulls/N/files`` entries)."""
    reasons = []
    for entry in files:
        name, status = entry["filename"], entry["status"]
        names = [name] + ([entry["previous_filename"]] if entry.get("previous_filename") else [])
        if not all(n.startswith(ALLOWED) or n in ALLOWED_FILES for n in names):
            reasons.append(f"{name}: outside the auto-merge paths")
        elif name.startswith("tests/") and status != "added":
            reasons.append(f"{name}: changes an existing test ({status})")
    return reasons


def check_reasons(check_runs: list[dict], own_names: tuple[str, ...]) -> list[str]:
    """Reasons from the head commit's other check runs (all must have succeeded or skipped)."""
    reasons = []
    for run in check_runs:
        if run["name"] in own_names:
            continue
        if run["status"] != "completed":
            reasons.append(f"check {run['name']} has not completed")
        elif run["conclusion"] not in ("success", "skipped", "neutral"):
            reasons.append(f"check {run['name']}: {run['conclusion']}")
    return reasons
