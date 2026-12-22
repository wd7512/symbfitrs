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

Panel v4 is built fresh from hosted evidence on
the v4 workload (see ``docs/how-to/how-to-change-the-panel.md``): per-group
stratum caps in ``PANEL_CAPS``, all reproducers forced into STC, and empirical
suites taking their STC subset suite-globally. See the calibration record for
activation criteria.

Panel v5 retains the v4 membership verbatim and adds the deterministic
piecewise cases (``piecewise/...``, #264) to the frontier only: builds
predating the syntax cannot compile them, so release evidence can never
qualify them under ``select()``; eligibility is the corrected-build rule on
the new cases only (solved within ``COMFORT`` in every candidate run, compile
failure in every base run; see ``source.addition`` in the panel file and
``docs/calibration/panel-v5.md``). The timed panel and STC subset are
unchanged, so no recalibration is needed.

Panel v6 stores only the additions to v5. Both files and both resolved
blocks are independently pinned. The ledger identifies their ordered pair.

Panel v7 adds noisy fits scored at the audit's strict parameter tolerance to
the frontier only: every case of ``workload.settle_pool`` that the release
evidence never solves and that finishes within ``COMFORT``. The timed panel is
unchanged, so no recalibration is needed (``docs/calibration/panel-v7.md``).
"""

import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

from .quality import FINISHED, solved
from .workload import (
    NOISE_SHA256,
    SETTLE_SHA256,
    build_compact_v4_workload,
    build_compact_v5_workload,
    build_compact_v6_workload,
    build_compact_workload,
    canonical,
    noise_cases,
    settle_cases,
    settle_digest,
    settle_pool,
)

PANEL_DIR = Path(__file__).resolve().parents[1] / "panel"
PANEL_FILE = PANEL_DIR / "panel-v6.json"
SETTLE_FILE = PANEL_DIR / "panel-v7.json"
PANEL_V5_FILE = PANEL_DIR / "panel-v5.json"
PANEL_V4_FILE = PANEL_DIR / "panel-v4.json"
COMFORT = 0.25
WHOLE_GROUPS = ("mgh", "nist", "fitbenchmarking", "reproducer")
STRATUM_CAP = 64
STC_STEP = 10
MEASURE_MS = 4.0
MAX_REPEATS = 200
# Panel-v4 selection (see source.rule in panel-v4.json).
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
# them means a new panel version, approved by the owner. (Panel-v5 values; the v4
# file digest is kept so the v5 builder can verify the membership it retains.)
PANEL_V5_SHA256 = "82d28333a6bfa30782f0cf9e280fea1b38af3ce3f970a1af42a5750c3b1561a6"
STC_V5_SHA256 = "317f7e77c8088ab78d467faf4c8821d2bbb183e325730d1a693f166b7dac721a"
FRONTIER_SHA256 = "594cae5c7557b88ad58192f592d59f184f8307198716ee3a7821904767023370"
# The file itself (membership, STC frontier and repeats).
PANEL_V5_FILE_SHA256 = "7514d81ee18ae54d497160a696137135d7c7822fc228f9217062b036295b5dda"
PANEL_V4_FILE_SHA256 = "ce263f6ceac060210ed0fc2a7f7c8a703dbb4fae97c2183dfa50444d2f823ffa"
PANEL_FILE_SHA256 = "df5896daac5c5ab5180636f4fa9d0798df2cbdc9750e5b5ff50e8f0b564dbb7e"
SETTLE_FILE_SHA256 = "8abed687cff1cdf009e6206be86e725e2c96dd695387c433b243dd05bfa7fe8d"
# The ledger's key covers the timed blocks only: v7 leaves them alone, so a failure
# recorded before it still counts.
PANEL_SHA256 = canonical([PANEL_V5_SHA256, NOISE_SHA256])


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


PIECEWISE_PREFIX = "piecewise/"
# #264 evidence for the piecewise frontier addition (panel v5): the candidate
# build (#265) solves every piecewise case in every run within COMFORT; the
# 0.3.4 release build cannot compile the expressions and records a failure.
# Recorded evidence: docs/calibration/piecewise-panel-v5-evidence.json.
PIECEWISE_ADDITION = {
    "prefix": PIECEWISE_PREFIX,
    "issue": 264,
    "base": "panel-v4 membership verbatim; only the piecewise cases added, to the frontier",
    "evidence_runs": 3,
    "eligibility": (
        "on the new cases only: solved() and time_ms <= COMFORT*budget in every "
        "candidate run; status 'failure' (compile) in every base (0.3.4) run"
    ),
}


def with_piecewise_frontier(chosen, cases):
    """Admit every ``piecewise/...`` workload case to the frontier, in workload order."""
    piecewise = [c["id"] for c in cases if c["id"].startswith(PIECEWISE_PREFIX)]
    if not piecewise:
        return chosen
    chosen = deepcopy(chosen)
    wanted = set(chosen["frontier"]) | set(piecewise)
    order = {c["id"]: i for i, c in enumerate(cases)}
    chosen["frontier"] = sorted(wanted, key=lambda cid: order[cid])
    chosen["frontier_stc"] = chosen["frontier"][::STC_STEP]
    for key in ("panel", "stc"):
        chosen[key] = [cid for cid in chosen[key] if not cid.startswith(PIECEWISE_PREFIX)]
    return chosen


def _read(path, digest):
    content = path.read_bytes()
    if digest and hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"{path.name} changed: a new panel version is required")
    return json.loads(content)


def load(path: Path = PANEL_FILE, pinned: bool = True) -> dict:
    spec = _read(PANEL_V5_FILE, PANEL_V5_FILE_SHA256)
    addition = _read(path, PANEL_FILE_SHA256 if pinned else None)
    spec["version"] = addition["version"]
    spec["source"] = addition["source"]
    spec["panel"].extend(addition["repeats"])
    spec["stc"].extend(addition["stc"])
    spec["repeats"].update(addition["repeats"])
    settle = _read(SETTLE_FILE, SETTLE_FILE_SHA256)
    spec["version"] = settle["version"]
    spec["source"] |= {"settle": settle["source"]}
    spec["frontier"].extend(settle["frontier"])
    spec["frontier_stc"].extend(settle["frontier_stc"])
    return spec


def build_compact_v7_workload() -> list[dict]:
    """The v6 workload plus the pinned strict-tolerance noisy frontier cases."""
    listed = _read(SETTLE_FILE, SETTLE_FILE_SHA256)["frontier"]
    return build_compact_v6_workload() + settle_cases(listed)


def resolve(ids: list[str], workload: list[dict] | None = None) -> list[dict]:
    by_id = {case["id"]: case for case in (workload or build_compact_v7_workload())}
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
    workload = workload or build_compact_v7_workload()
    pins = {"panel": PANEL_V5_SHA256, "stc": STC_V5_SHA256, "frontier": FRONTIER_SHA256}
    resolved = {name: resolve(spec[name], workload) for name in pins}
    for name, pin in pins.items():
        base = [c for c in resolved[name] if not c["id"].startswith(("noise_audit/", "settle/"))]
        if canonical(base) != pin:
            raise ValueError(f"panel-v5 {name} cases changed: a new panel version is required")
    noise = [c for c in resolved["panel"] if c["id"].startswith("noise_audit/")]
    if canonical(noise) != NOISE_SHA256:
        raise ValueError("panel-v6 noise cases changed: a new panel version is required")
    settle = [c for c in resolved["frontier"] if c["id"].startswith("settle/")]
    if settle_digest(settle) != SETTLE_SHA256:
        raise ValueError("panel-v7 settle cases changed: a new panel version is required")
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

    builders = {
        "compact": build_compact_workload,
        "v4": build_compact_v4_workload,
        "v5": build_compact_v5_workload,
        "v6": build_compact_v6_workload,
        "v7": build_compact_v7_workload,
        "noise": noise_cases,
        "settle": settle_pool,
    }
    cases = builders[getattr(args, "workload", "v7")]()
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


def build_noise(evidence: Path, source: str):
    """Reproduce the v6 additions without fetching the unchanged v5 inputs."""
    content = evidence.read_bytes()
    doc = json.loads(content)
    runs = doc["runs"]
    if doc["mult"] != 1 or len(runs) < 3:
        raise ValueError("need at least three runs at the normal budget")
    cases = noise_cases()
    # Five cases per family would double the usual STC sampling fraction.
    chosen = select(cases, runs, stc_suite_global=("noise_audit",))
    if chosen["panel"] != [case["id"] for case in cases]:
        raise ValueError("all noise additions must be comfortable solves")
    return {
        "version": 6,
        "source": {
            "base": PANEL_V5_FILE_SHA256,
            "noise": NOISE_SHA256,
            "build": source,
            "runs": len(runs),
            "evidence_sha256": hashlib.sha256(content).hexdigest(),
        },
        "stc": chosen["stc"],
        "repeats": v4_repeats(chosen["repeats"]),
    }


def build_settle(evidence: Path, source: str):
    """The v7 frontier additions from release evidence over ``settle_pool``."""
    content = evidence.read_bytes()
    doc = json.loads(content)
    runs = doc["runs"]
    if doc["mult"] != 1 or len(runs) < 3:
        raise ValueError("need at least three runs at the normal budget")
    frontier = select(settle_pool(), runs)["frontier"]
    return {
        "version": 7,
        "source": {
            "base": PANEL_FILE_SHA256,
            "build": source,
            "runs": len(runs),
            "evidence_sha256": hashlib.sha256(content).hexdigest(),
        },
        "frontier": frontier,
        "frontier_stc": frontier[::STC_STEP],
    }


def _build(args):
    """Write panel-v5: v4 membership verbatim plus the piecewise frontier cases.

    Evidence files are calibration records (``builds.candidate.runs`` /
    ``builds.base.runs`` over the piecewise cases; see
    ``docs/calibration/piecewise-panel-v5-evidence.json``). Eligibility is
    checked here, not assumed: every piecewise case solved within COMFORT in
    every candidate run and a compile failure in every base run.
    """
    cases = build_compact_v5_workload()
    piecewise = [c for c in cases if c["id"].startswith(PIECEWISE_PREFIX)]
    cand_runs, base_runs = [], []
    digest = hashlib.sha256()
    for path in sorted(args.evidence):
        digest.update(path.read_bytes())
        doc = json.loads(path.read_text())
        cand_runs.extend(doc["builds"]["candidate"]["runs"])
        base_runs.extend(doc["builds"]["base"]["runs"])
    if not cand_runs or not base_runs:
        raise ValueError("piecewise evidence needs candidate and base runs")
    slowest = 0.0
    for case in piecewise:
        for runs, label in ((cand_runs, "candidate"), (base_runs, "base")):
            for run in runs:
                record = {r["id"]: r for r in run}[case["id"]]
                if label == "candidate":
                    if not solved(case, record) or record["time_ms"] > COMFORT * case["budget_ms"]:
                        raise ValueError(f"{case['id']} is not a comfortable candidate solve")
                    slowest = max(slowest, record["time_ms"])
                elif record["status"] != "failure":
                    raise ValueError(f"{case['id']} does not fail to compile on the base build")
    content = PANEL_V4_FILE.read_bytes()
    if hashlib.sha256(content).hexdigest() != PANEL_V4_FILE_SHA256:
        raise ValueError("panel-v4 file changed: v5 retains its membership verbatim")
    v4 = json.loads(content)
    chosen = with_piecewise_frontier(
        {k: deepcopy(v4[k]) for k in ("panel", "stc", "frontier", "frontier_stc", "repeats")},
        cases,
    )
    spec = {
        "version": 5,
        "source": {
            "build": args.source,
            "runs": len(cand_runs) + len(base_runs),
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
            "candidate": "v4-membership-verbatim-plus-piecewise-frontier",
            "addition": WEIGHTED_ADDITION,
            "frontier_addition": {
                **PIECEWISE_ADDITION,
                "cases": [c["id"] for c in piecewise],
                "evidence_sha256": digest.hexdigest(),
                "evidence_runs": len(cand_runs),
                "slowest_ms": slowest,
            },
        },
        **chosen,
    }
    PANEL_V5_FILE.write_text(json.dumps(spec, indent=1) + "\n")
    by_id = {case["id"]: case for case in cases}
    for name in ("panel", "stc", "frontier"):
        print(name, len(chosen[name]), canonical([by_id[c] for c in chosen[name]]))
    print("panel_file", hashlib.sha256(PANEL_V5_FILE.read_bytes()).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.gate.panel")
    sub = parser.add_subparsers(dest="action", required=True)
    ev = sub.add_parser("evidence", help="record quality runs of one installed build")
    ev.add_argument("--python", required=True, help="the build's venv interpreter")
    ev.add_argument("--runs", type=int, default=3)
    workloads = ("compact", "v4", "v5", "v6", "v7", "noise", "settle")
    ev.add_argument("--workload", choices=workloads, default="v7")
    ev.add_argument("--mult", type=float, default=1.0, help="deadline multiple of the budget")
    ev.add_argument("--out", type=Path, required=True)
    bd = sub.add_parser("build", help="write panel-v5.json from piecewise evidence files")
    bd.add_argument("evidence", type=Path, nargs="+")
    bd.add_argument("--source", required=True, help="the build the evidence came from")
    noise = sub.add_parser("build-noise", help="write panel-v6.json from noise evidence")
    noise.add_argument("evidence", type=Path)
    noise.add_argument("--source", required=True)
    settle = sub.add_parser("build-settle", help="write panel-v7.json from settle evidence")
    settle.add_argument("evidence", type=Path)
    settle.add_argument("--source", required=True)
    cs = sub.add_parser("cases", help="write one stage's resolved cases as JSON")
    cs.add_argument("--stage", choices=("stc", "ltc"), required=True)
    cs.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "build-noise":
        spec = build_noise(args.evidence, args.source)
        PANEL_FILE.write_text(json.dumps(spec, indent=1) + "\n")
        return
    if args.action == "build-settle":
        spec = build_settle(args.evidence, args.source)
        SETTLE_FILE.write_text(json.dumps(spec, indent=1) + "\n")
        return
    if args.action == "cases":
        args.out.write_text(json.dumps(stage_cases(args.stage), allow_nan=False))
        return
    (_evidence if args.action == "evidence" else _build)(args)


if __name__ == "__main__":
    main()
