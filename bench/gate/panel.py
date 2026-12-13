"""The gate v2 panel (PLAN_0_3_0.md §6.1; membership decided in DECISIONS_0_3_0.md §5.1).

``bench/panel/panel-v4.json`` lists workload case ids, not the cases themselves: several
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
* **repeats**: per panel case, fits per timing measurement initially targeting
  ``MEASURE_MS`` at v0.3.2's speed (capped at ``MAX_REPEATS``). Panel v4 then
  applies ``v4_repeats`` to reduce runtime while preserving coverage.

Panel v3 retains the v2 membership verbatim and adds one deterministic weighted
reproducer (`weighted/linear-cancellation`), admitted by the same eligibility rule on
evidence from the corrected build; see ``source.addition`` in the panel file. The v2
file is kept for history.

Panel v4 (experiment branch candidate) is built fresh from hosted evidence on
the v4 workload (see ``docs/how-to/how-to-change-the-panel.md``): per-group
stratum caps in ``PANEL_CAPS``, all reproducers forced into STC, and empirical
suites taking their STC subset suite-globally. Not yet owner-approved for
activation on ``dev``.
"""

import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

from .quality import FINISHED, solved
from .workload import build_compact_v4_workload, build_compact_workload, canonical

PANEL_DIR = Path(__file__).resolve().parents[1] / "panel"
PANEL_FILE = PANEL_DIR / "panel-v4.json"
COMFORT = 0.25
WHOLE_GROUPS = ("mgh", "nist", "fitbenchmarking", "reproducer")
STRATUM_CAP = 64
STC_STEP = 10
MEASURE_MS = 4.0
MAX_REPEATS = 200
# Panel-v4 candidate selection (see source.rule in panel-v4.json).
PANEL_CAPS = {
    "synthetic": 40,
    "shapes": 12,
    "compact_scale": 16,
    "soil_retention": 20,
    "ecoli_growth": 20,
    "xps_spectra": 6,
}
PANEL_STC_ALL = ("reproducer", "weighted")
PANEL_STC_SUITE_GLOBAL = (
    "soil_retention",
    "ecoli_growth",
    "xps_spectra",
    "pstr_investment",
    "impedance",
)
PANEL_STC_GLOBAL_STEP = 15
# Save one fit per full group of six after calibration. Preserve the interval
# for the smallest measurements and all corrected-build reproducer evidence.
REPEAT_REDUCTION_DIVISOR = 6

# Pinned digests of the resolved case lists (workload.canonical). A change to any of
# them means a new panel version, approved by the owner.
PANEL_SHA256 = "82d28333a6bfa30782f0cf9e280fea1b38af3ce3f970a1af42a5750c3b1561a6"
STC_SHA256 = "317f7e77c8088ab78d467faf4c8821d2bbb183e325730d1a693f166b7dac721a"
FRONTIER_SHA256 = "ed3d00fbd7a32348053c483b176c4f48f29e55a233de6ad0d7b7095a66c37703"
# The file itself (membership, STC frontier and repeats).
PANEL_FILE_SHA256 = "ce263f6ceac060210ed0fc2a7f7c8a703dbb4fae97c2183dfa50444d2f823ffa"


def stratum(case_id: str) -> str:
    parts = case_id.split("/")
    return parts[0] if parts[0] in WHOLE_GROUPS else "/".join(parts[:2])


def _spaced(items, cap):
    if len(items) <= cap:
        return list(items)
    return [items[int(k * len(items) / cap)] for k in range(cap)]


def select(cases, runs, caps=None, stc_all=(), stc_suite_global=(), stc_global_step=STC_STEP):
    """Panel, STC subset, frontier and repeats from per-run quality records.

    ``caps`` optionally overrides the per-stratum cap by group prefix (first id
    component) for panel-v4 candidate designs; ``stc_all`` prefixes contribute every
    panel case to STC (reproducers); ``stc_suite_global`` prefixes take their STC
    subset as every ``stc_global_step``-th case of the whole suite instead of per
    stratum (empirical suites with many small strata). Defaults reproduce panel
    v2/v3 exactly.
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
        stc = [cid for cid in stc if cid.split("/")[0] != suite] + in_suite[::stc_global_step]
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


WEIGHTED_REPRODUCER = "weighted/linear-cancellation"
# Corrected-build (#191) evidence for the weighted reproducer, carried over from
# panel v3: the last-release (0.3.2) wheel predates the weighted-residual fix, so
# fresh release-wheel evidence puts this case in the frontier, not the panel.
WEIGHTED_ADDITION = {
    "case": WEIGHTED_REPRODUCER,
    "pr": 191,
    "base": "panel-v4 membership from fresh evidence; only this case added",
    "evidence_runs": 3,
    "evidence_sha256": "a18006bf42f1cda2e5058c580f16d6101ec39c26d4a0f991c02ca01622f904be",
    "slowest_ms": 0.010166000000000001,
    "repeats": 200,
    "eligibility": (
        "select() rule on the new case only: solved in all runs and "
        "time_ms <= COMFORT*budget in all runs, on the corrected (#191) build"
    ),
}


def with_weighted_reproducer(chosen):
    """Admit the weighted reproducer to panel+STC (panel-v3/v4 addition)."""
    if WEIGHTED_REPRODUCER in chosen["panel"]:
        return chosen
    chosen = deepcopy(chosen)
    if WEIGHTED_REPRODUCER in chosen["frontier"]:
        chosen["frontier"].remove(WEIGHTED_REPRODUCER)
        chosen["frontier_stc"] = chosen["frontier"][::STC_STEP]
    chosen["panel"].append(WEIGHTED_REPRODUCER)
    chosen["stc"].append(WEIGHTED_REPRODUCER)
    chosen["repeats"][WEIGHTED_REPRODUCER] = WEIGHTED_ADDITION["repeats"]
    return chosen


def load(path: Path = PANEL_FILE, pinned: bool = True) -> dict:
    content = path.read_bytes()
    if pinned and hashlib.sha256(content).hexdigest() != PANEL_FILE_SHA256:
        raise ValueError(f"{path.name} changed: a new panel version is required")
    return json.loads(content)


def resolve(ids: list[str], workload: list[dict] | None = None) -> list[dict]:
    by_id = {case["id"]: case for case in (workload or build_compact_v4_workload())}
    missing = [cid for cid in ids if cid not in by_id]
    if missing:
        raise ValueError(f"panel ids missing from the workload: {missing[:5]}")
    return [by_id[cid] for cid in ids]


def stc_ids() -> set[str]:
    """IDs used for the quality signature, already resolved and checked in LTC."""
    spec = load()
    return set(spec["stc"]) | set(spec["frontier_stc"])


def stage_cases(stage: str, workload: list[dict] | None = None) -> dict:
    """Resolved, pin-checked cases for ``stage`` (``stc`` or ``ltc``).

    Returns ``timed`` (panel cases, with ``repeats``) and ``frontier``.
    """
    spec = load()
    workload = workload or build_compact_v4_workload()
    pins = {"panel": PANEL_SHA256, "stc": STC_SHA256, "frontier": FRONTIER_SHA256}
    resolved = {name: resolve(spec[name], workload) for name in pins}
    for name, pin in pins.items():
        if canonical(resolved[name]) != pin:
            raise ValueError(f"panel-v4 {name} cases changed: a new panel version is required")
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


def v4_repeats(repeats):
    """Only the timing sample size changes. The gate weights each case equally."""
    return {
        cid: n if cid.split("/")[0] in PANEL_STC_ALL else n - n // REPEAT_REDUCTION_DIVISOR
        for cid, n in repeats.items()
    }


def _build(args):
    cases = build_compact_v4_workload()
    runs = [run for path in args.evidence for run in json.loads(path.read_text())["runs"]]
    chosen = with_weighted_reproducer(
        select(
            cases,
            runs,
            caps=PANEL_CAPS,
            stc_all=PANEL_STC_ALL,
            stc_suite_global=PANEL_STC_SUITE_GLOBAL,
            stc_global_step=PANEL_STC_GLOBAL_STEP,
        )
    )
    chosen["repeats"] = v4_repeats(chosen["repeats"])
    digest = hashlib.sha256()
    for path in sorted(args.evidence):
        digest.update(path.read_bytes())
    spec = {
        "version": 4,
        "source": {
            "build": args.source,
            "runs": len(runs),
            "evidence_sha256": digest.hexdigest(),
            "tier3_canonical_sha256": canonical(cases),  # the workload digest; key kept from Tier 3
            "rule": {
                "comfort": COMFORT,
                "stratum_cap": STRATUM_CAP,
                "caps": PANEL_CAPS,
                "whole_groups": list(WHOLE_GROUPS),
                "stc_step": STC_STEP,
                "stc_all": list(PANEL_STC_ALL),
                "stc_suite_global": list(PANEL_STC_SUITE_GLOBAL),
                "stc_global_step": PANEL_STC_GLOBAL_STEP,
                "measure_ms": MEASURE_MS,
                "max_repeats": MAX_REPEATS,
                "repeat_reduction_divisor": REPEAT_REDUCTION_DIVISOR,
            },
            "candidate": "D2-rebuilt-trim",
            "addition": WEIGHTED_ADDITION,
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
    ev.add_argument("--workload", choices=("compact", "v4"), default="v4")
    ev.add_argument("--mult", type=float, default=1.0, help="deadline multiple of the budget")
    ev.add_argument("--out", type=Path, required=True)
    bd = sub.add_parser("build", help="write panel-v4.json from evidence files")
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
