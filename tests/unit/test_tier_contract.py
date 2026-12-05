"""Enforce the issue #106 gate contract: frozen panels and Tier 2 ⊆ Tier 3.

Tier 1 needs no external data and is always checked. The Tier 3/Tier 2 checks
need ``data/external``, so they run wherever it is fetched (the Tier 2 CI job
runs this file explicitly after its cached fetch).
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from bench.tiers.cases import _select_tier2, _tier3_cases, build_cases

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external"
REQUIRED = (
    EXTERNAL / "nist" / "Misra1a.dat",
    EXTERNAL / "fitbenchmarking" / "examples" / "benchmark_problems",
    EXTERNAL / "stringer2019" / "gratings.npz",
)
requires_data = pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED),
    reason="the Tier 3 builder needs data/external; run python -m bench.fetch",
)

# Canonical sha256 digests. Floats are rounded to six significant digits: full-precision
# values differ in their last bits between the macOS/arm64 developer machine and the
# Linux/x86 CI runner, so a tighter digest is not portable (a twelve-digit version failed
# on Linux for every tier). This still catches any meaningful change to an expression,
# data point, start, target or budget. Verbatim Tier 2 membership is checked exactly,
# field by field, below. The unrounded (full-repr) Tier 3 digest at base
# 7f6b54e8b46884e0cb672674013b15936a44f1fd is
# 35757b02634bc33663087ea7aba286f8752b4dcd660dc9fd1479b90766bc98ff, and the same
# computation at this head returns exactly that value on one machine.
TIER3_SHA256 = "369fd83417f23f1fa45bd652b12bfb2d7657a4dcef521c365fb7ee81cdfa76a8"
TIER1_SHA256 = "7bb02209b7eb8be4281cee1ac46eabc2559bab0ad6f1fcba4aceb816ffa3f38a"
TIER1_CORE_SHA256 = "73e2848d7fc7180781e5b2cd1e1f64c6614b8381439badb26cc1a0d445f776c0"
# The same canonicalisation of the frozen Tier 2 sample.
TIER2_SHA256 = "8795e45399879c57961dda358d69530319ef2b02efef7e34924b4a418e88930d"


def round_floats(value):
    # Six significant digits: double-precision values differ in their last bits between
    # the macOS and Linux runners, so a full-precision digest is not portable (a 12-digit
    # digest failed on Linux for every tier). These digests only guard against a
    # meaningful drift in cases, data, starts, targets or budgets; the verbatim
    # Tier 2 subset check below compares every field exactly, in-run.
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {key: round_floats(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(item) for item in value]
    return value


def canonical(cases):
    encoded = json.dumps(
        round_floats(cases), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


@pytest.fixture(scope="module")
def workloads():
    # Build the Tier 3 Case list once, then derive Tier 2 with the real selector.
    # build_cases("tier3") is exactly this asdict projection, so the pinned digest
    # still validates the public output without a second 858 MB npz load or a
    # second compile of all 3,000 stringer cases.
    cases = _tier3_cases()
    return (
        [asdict(case) for case in cases],
        [asdict(case) for case in _select_tier2(cases)],
    )


def test_tier1_workload_is_pinned():
    tier1 = build_cases("tier1")
    assert canonical(tier1) == TIER1_SHA256
    core = [case for case in tier1 if case["id"].startswith("synthetic/")][:512]
    assert canonical(core) == TIER1_CORE_SHA256


@requires_data
def test_tier3_workload_is_pinned(workloads):
    tier3, _ = workloads
    assert canonical(tier3) == TIER3_SHA256


@requires_data
def test_tier2_is_a_verbatim_stratified_subset_of_tier3(workloads):
    tier3, tier2 = workloads
    assert canonical(tier2) == TIER2_SHA256

    by_id = {case["id"]: case for case in tier3}
    assert len(by_id) == len(tier3), "duplicate Tier 3 case ids"
    assert len({case["id"] for case in tier2}) == len(tier2), "duplicate Tier 2 case ids"
    for case in tier2:
        assert case["id"] in by_id, f"{case['id']} is not a Tier 3 case"
        assert case == by_id[case["id"]], f"{case['id']} differs from its Tier 3 counterpart"

    # Any new Tier 3 group or synthetic sub-family must ship its Tier 2 sample.
    tier2_groups = {case["id"].split("/")[0] for case in tier2}
    tier3_groups = {case["id"].split("/")[0] for case in tier3}
    assert tier3_groups <= tier2_groups, f"unsampled Tier 3 groups: {tier3_groups - tier2_groups}"
    tier2_families = {
        case["id"].split("/")[1] for case in tier2 if case["id"].startswith("synthetic/")
    }
    tier3_families = {
        case["id"].split("/")[1] for case in tier3 if case["id"].startswith("synthetic/")
    }
    assert tier3_families <= tier2_families, (
        f"unsampled synthetic families: {tier3_families - tier2_families}"
    )
    assert any(case["batch"] for case in tier2), "Tier 2 would not measure batch_ms"

    # The MGH helical-valley expression changed between tiers historically; every
    # start must stay and must use the original atan2, never the old rewrite.
    helical3 = {case["id"] for case in tier3 if case["id"].startswith("mgh/07_helical_valley/")}
    helical2 = [case for case in tier2 if case["id"].startswith("mgh/07_helical_valley/")]
    assert helical2, "Tier 2 lost the MGH helical-valley cases"
    assert {case["id"] for case in helical2} == helical3
    assert all("atan2" in case["expr"] for case in helical2), "helical valley lost atan2"
