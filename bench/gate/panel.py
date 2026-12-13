"""The gate v2 panel (PLAN_0_3_0.md §6.1; membership decided in DECISIONS_0_3_0.md §5.1).

``bench/panel/panel-v3.json`` lists workload case ids, not the cases themselves: several
suites are third-party data the repository does not redistribute. The ids are resolved
against the workload builder (``workload.py``) and the resolved cases are pinned by ``PANEL_SHA256``, so any
change to a case, its data or the membership fails loudly.

Selection, from runs of the v0.3.2 PyPI wheel on the gate workload (``evidence``):

* **panel**: cases solved (finished, at target) in every run using at most
  ``COMFORT`` of the case's budget in every run. Groups of real benchmark problems
  (``WHOLE_GROUPS``) are kept whole; every other stratum keeps at most ``STRATUM_CAP``
  eligible cases, evenly spaced in workload order.
* **stc**: every ``STC_STEP``-th panel case of each stratum, at least one per stratum.
* **frontier**: cases unsolved in every run that still finished on their own within
  ``COMFORT`` of the budget, so their quality-run outcome is code-determined. Counted in S.
* **repeats**: per panel case, fits per timing measurement so one measurement lasts at
  least ``MEASURE_MS`` at v0.3.2's speed (capped at ``MAX_REPEATS``).

Panel v3 retains the v2 membership verbatim and adds one deterministic weighted
reproducer (`weighted/linear-cancellation`), admitted by the same eligibility rule on
evidence from the corrected build; see ``source.addition`` in the panel file. The v2
file is kept for history.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .quality import FINISHED, solved
from .workload import build_compact_v4_workload, build_compact_workload, canonical

PANEL_DIR = Path(__file__).resolve().parents[1] / "panel"
PANEL_FILE = PANEL_DIR / "panel-v3.json"
COMFORT = 0.25
WHOLE_GROUPS = ("mgh", "nist", "fitbenchmarking", "reproducer")
STRATUM_CAP = 64
STC_STEP = 10
MEASURE_MS = 4.0
MAX_REPEATS = 200

# Pinned digests of the resolved case lists (workload.canonical). A change to any of
# them means a new panel version, approved by the owner.
PANEL_SHA256 = "bff4a9d078b115b1eaf603bf96fb0bc98dc8879df23810ea3420cf9efd335356"
STC_SHA256 = "f27bffdc6d575539964d09d1f304654f5d56282ed4dba350887481c26beda8e2"
FRONTIER_SHA256 = "b7a0097e936756e8445d8a1d039b7fe4934bb7492f32d358e774ecbdcdfd5023"
# The file itself (membership, STC frontier and repeats).
PANEL_FILE_SHA256 = "5e1da8abded1d092a9d3b42be158032df8efc89a9a707730a0e2dd975a61aade"


def stratum(case_id: str) -> str:
    parts = case_id.split("/")
    return parts[0] if parts[0] in WHOLE_GROUPS else "/".join(parts[:2])


def _spaced(items, cap):
    if len(items) <= cap:
        return list(items)
    return [items[int(k * len(items) / cap)] for k in range(cap)]


def select(cases, runs, caps=None, stc_all=(), stc_suite_global=()):
    """Panel, STC subset, frontier and repeats from per-run quality records.

    ``caps`` optionally overrides the per-stratum cap by group prefix (first id
    component) for panel-v4 candidate designs; ``stc_all`` prefixes contribute every
    panel case to STC (reproducers); ``stc_suite_global`` prefixes take their STC
    subset as every STC_STEP-th case of the whole suite instead of per stratum
    (empirical suites with many small strata). Defaults reproduce panel v2/v3 exactly.
    """
    for run in runs:
        if [r["id"] for r in run] != [c["id"] for c in cases]:
            raise ValueError("evidence records do not match the workload case list")
    eligible, frontier, slowest = {}, [], {}
    for i, case in enumerate(cases):
        records = [run[i] for run in runs]
        quick = all(
            r["status"] in FINISHED and r["time_ms"] <= COMFORT * case["budget_ms"] for r in records
        )
        outcomes = [solved(case, r) for r in records]
        if quick and all(outcomes):
            eligible.setdefault(stratum(case["id"]), []).append(case["id"])
            slowest[case["id"]] = max(r["time_ms"] for r in records)
        elif quick and not any(outcomes):
            frontier.append(case["id"])
    caps = caps or {}
    panel, stc = [], []
    for key, ids in eligible.items():
        prefix = key.split("/")[0]
        cap = caps.get(prefix, STRATUM_CAP)
        kept = ids if prefix in WHOLE_GROUPS and prefix not in caps else _spaced(ids, cap)
        panel.extend(kept)
        stc.extend(kept if prefix in stc_all else kept[::STC_STEP])
    order = {case["id"]: i for i, case in enumerate(cases)}
    panel.sort(key=order.__getitem__)
    stc.sort(key=order.__getitem__)
    for suite in stc_suite_global:
        in_suite = [cid for cid in panel if cid.split("/")[0] == suite]
        stc = [cid for cid in stc if cid.split("/")[0] != suite] + in_suite[::STC_STEP]
    stc.sort(key=order.__getitem__)
    repeats = {
        cid: max(1, min(MAX_REPEATS, math.ceil(MEASURE_MS / max(slowest[cid], 1e-3))))
        for cid in panel
    }
    return {
        "panel": panel,
        "stc": stc,
        "frontier": frontier,
        "frontier_stc": frontier[::STC_STEP],
        "repeats": repeats,
    }


def load(path: Path = PANEL_FILE, pinned: bool = True) -> dict:
    content = path.read_bytes()
    if pinned and hashlib.sha256(content).hexdigest() != PANEL_FILE_SHA256:
        raise ValueError(f"{path.name} changed: a new panel version is required")
    return json.loads(content)


def resolve(ids: list[str], workload: list[dict] | None = None) -> list[dict]:
    by_id = {case["id"]: case for case in (workload or build_compact_workload())}
    missing = [cid for cid in ids if cid not in by_id]
    if missing:
        raise ValueError(f"panel ids missing from the workload: {missing[:5]}")
    return [by_id[cid] for cid in ids]


def stage_cases(stage: str, workload: list[dict] | None = None) -> dict:
    """Resolved, pin-checked cases for ``stage`` (``stc`` or ``ltc``).

    Returns ``timed`` (panel cases, with ``repeats``) and ``frontier``.
    """
    spec = load()
    workload = workload or build_compact_workload()
    pins = {"panel": PANEL_SHA256, "stc": STC_SHA256, "frontier": FRONTIER_SHA256}
    resolved = {name: resolve(spec[name], workload) for name in pins}
    for name, pin in pins.items():
        if canonical(resolved[name]) != pin:
            raise ValueError(f"panel-v3 {name} cases changed: a new panel version is required")
    timed = resolved["stc" if stage == "stc" else "panel"]
    frontier = resolve(spec["frontier_stc"], workload) if stage == "stc" else resolved["frontier"]
    repeats = spec["repeats"]
    return {
        "timed": [case | {"repeats": repeats[case["id"]]} for case in timed],
        "frontier": frontier,
    }


def _evidence(args):
    """Fit the workload with an installed build ``runs`` times (quality records)."""
    from .workers import ask, worker, write_cases

    cases = (
        build_compact_v4_workload()
        if getattr(args, "workload", "compact") == "v4"
        else build_compact_workload()
    )
    path = write_cases(cases, args.out.with_suffix(".cases.json"))
    runs = []
    with worker(args.python, path) as proc:
        for _ in range(args.runs):
            runs.append(ask(proc, f"fit {args.mult}")["records"])
    path.unlink()
    args.out.write_text(json.dumps({"mult": args.mult, "runs": runs}))


def _build(args):
    cases = build_compact_workload()
    runs = [run for path in args.evidence for run in json.loads(path.read_text())["runs"]]
    chosen = select(cases, runs)
    digest = hashlib.sha256()
    for path in sorted(args.evidence):
        digest.update(path.read_bytes())
    spec = {
        "version": 3,
        "source": {
            "build": args.source,
            "runs": len(runs),
            "evidence_sha256": digest.hexdigest(),
            "tier3_canonical_sha256": canonical(cases),  # the workload digest; key kept from Tier 3
            "rule": {
                "comfort": COMFORT,
                "stratum_cap": STRATUM_CAP,
                "whole_groups": list(WHOLE_GROUPS),
                "stc_step": STC_STEP,
                "measure_ms": MEASURE_MS,
                "max_repeats": MAX_REPEATS,
            },
        },
        **chosen,
    }
    PANEL_FILE.write_text(json.dumps(spec, indent=1) + "\n")
    by_id = {case["id"]: case for case in cases}
    for name in ("panel", "stc", "frontier"):
        print(name, len(chosen[name]), canonical([by_id[c] for c in chosen[name]]))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.gate.panel")
    sub = parser.add_subparsers(dest="action", required=True)
    ev = sub.add_parser("evidence", help="record quality runs of one installed build")
    ev.add_argument("--python", required=True, help="the build's venv interpreter")
    ev.add_argument("--runs", type=int, default=3)
    ev.add_argument("--workload", choices=("compact", "v4"), default="compact")
    ev.add_argument("--mult", type=float, default=1.0, help="deadline multiple of the budget")
    ev.add_argument("--out", type=Path, required=True)
    bd = sub.add_parser("build", help="write panel-v3.json from evidence files")
    bd.add_argument("evidence", type=Path, nargs="+")
    bd.add_argument("--source", required=True, help="the build the evidence came from")
    cs = sub.add_parser("cases", help="write one stage's resolved cases as JSON")
    cs.add_argument("--stage", choices=("stc", "ltc"), required=True)
    cs.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "cases":
        args.out.write_text(json.dumps(stage_cases(args.stage), allow_nan=False))
        return
    (_evidence if args.action == "evidence" else _build)(args)


if __name__ == "__main__":
    main()
