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

# Canonical sha256 digests. Floats are rounded to twelve significant digits: this
# tolerates only sub-1e-12 relative drift from libm/BLAS differences between
# macOS/arm64 and the Linux/x86 runner, while any meaningful change to an
# expression, data point, start, target or budget moves the digest. The unrounded
# (full-repr) Tier 3 digest at base 7f6b54e8b46884e0cb672674013b15936a44f1fd is
# 35757b02634bc33663087ea7aba286f8752b4dcd660dc9fd1479b90766bc98ff.
TIER3_SHA256 = "5d8015a9d3ca95ff456e7ef4227fdfe2146c5c64f56d738b26f46c702b61d8c0"
TIER1_SHA256 = "c46c420f6d38f0ec5883a51c98b490db7744bb41fd07f79413299887bb0dee86"
TIER1_CORE_SHA256 = "5088d3a842330e700597089dbb83ae807ac87a377bfa61fcdc98881c0cc15abb"
# The same canonicalisation of the frozen Tier 2 sample.
TIER2_SHA256 = "c078d023ea370467a0316d062d7e02815236d88a16353af4633fb8ed850eee7c"


def round_floats(value):
    if isinstance(value, float):
        return float(f"{value:.12g}")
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
