"""Enforce the issue #106 gate contract: frozen panels and Tier 2 ⊆ Tier 3.

Tier 1 needs no external data and is always checked. The Tier 3/Tier 2 checks
need ``data/external``. The builder itself runs the same contract at measurement
time (``bench.tiers.cases._check_tier2_contract``), so the integrity check is not
optional in CI; this file pins it from the test side as well.
"""

from dataclasses import asdict
from pathlib import Path

import pytest

from bench.tiers.cases import (
    TIER2_SHA256,
    TIER3_SHA256,
    _select_tier2,
    _tier3_cases,
    build_cases,
    canonical,
)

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

# Tier 1 needs no data, so its pins live here. TIER3_SHA256 and TIER2_SHA256 are
# imported from the builder because it enforces them on every Tier 2 build.
TIER1_SHA256 = "7bb02209b7eb8be4281cee1ac46eabc2559bab0ad6f1fcba4aceb816ffa3f38a"
TIER1_CORE_SHA256 = "73e2848d7fc7180781e5b2cd1e1f64c6614b8381439badb26cc1a0d445f776c0"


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

    # Scale slots must sit on distinct curves within each family and must include both starts.
    scale = [case for case in tier2 if case["id"].startswith("scale/")]
    by_family = {}
    for case in scale:
        family, curve, start = case["id"].split("/")[1:4]
        by_family.setdefault(family.rsplit("_p", 1)[0], []).append((curve, start))
    for family, slots in by_family.items():
        assert len({curve for curve, _ in slots}) == len(slots), (
            f"{family} scale slots share a curve"
        )
        assert {start for _, start in slots} == {"near", "far"}, (
            f"{family} scale slots must cover both starts"
        )

    # The MGH helical-valley expression changed between tiers historically; every
    # start must stay and must use the original atan2, never the old rewrite.
    helical3 = {case["id"] for case in tier3 if case["id"].startswith("mgh/07_helical_valley/")}
    helical2 = [case for case in tier2 if case["id"].startswith("mgh/07_helical_valley/")]
    assert helical2, "Tier 2 lost the MGH helical-valley cases"
    assert {case["id"] for case in helical2} == helical3
    assert all("atan2" in case["expr"] for case in helical2), "helical valley lost atan2"


def test_worker_batch_repeat_command():
    from bench.tiers.worker import parse_command

    assert parse_command("batch 5") == ("batch", 5, False)
    assert parse_command("batch") == ("batch", 1, False)
    assert parse_command("single") == ("single", 1, False)
    assert parse_command("single 2") == ("single", 2, False)
    assert parse_command("warm") == ("warm", 1, False)
    assert parse_command("warm history") == ("warm", 1, True)
    assert parse_command("single 2 history") == ("single", 2, True)


def test_tier3_build_rejects_an_unpinned_workload(monkeypatch):
    import bench.tiers.cases as cases

    monkeypatch.setattr(cases, "_tier3_cases", lambda: cases._tier1_cases()[:1])
    with pytest.raises(ValueError, match="Tier 3 workload changed"):
        build_cases("tier3")
