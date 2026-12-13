"""Gate v2 panel: the selection rule and the pinned panel-v4 membership."""

import json
from pathlib import Path

import pytest

from bench.gate import panel
from bench.gate.workload import COMPACT_V4_SHA256, build_compact_v4_workload

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external"
requires_data = pytest.mark.skipif(
    not all(
        path.exists()
        for path in (
            EXTERNAL / "nist" / "Misra1a.dat",
            EXTERNAL / "fitbenchmarking" / "examples" / "benchmark_problems",
            EXTERNAL / "stringer2019" / "gratings.npz",
            EXTERNAL / "soil_retention" / "RetMeas.csv",
            EXTERNAL / "ecoli_growth" / "growth.npz",
            EXTERNAL / "xps_spectra" / "manifest.json",
            EXTERNAL / "pstr_investment" / "panel.csv",
        )
    ),
    reason="run bench.prepare and bench.fetch_pstr to restore all panel inputs",
)


def _case(case_id, truth=None):
    return {
        "id": case_id,
        "target_loss": 1e-10,
        "budget_ms": 25.0,
        "truth": truth,
        "param_tol": 1e-5,
        "minimum_norm": None,
    }


def _record(case_id, status="converged", loss=0.0, time_ms=1.0):
    return {
        "id": case_id,
        "status": status,
        "loss": loss,
        "finite_params": True,
        "parameter_error": 0.0,
        "rank_error": None,
        "time_ms": time_ms,
        "nfev": 3,
        "steps": 2,
    }


def test_select_keeps_comfortable_solves_and_finished_misses():
    cases = [_case(f"synthetic/exp/{i:04}") for i in range(4)] + [_case("mgh/01/start1")]
    runs = [
        [
            _record("synthetic/exp/0000"),  # comfortable solve
            _record("synthetic/exp/0001", time_ms=7.0),  # solved but over 25% of 25 ms
            _record("synthetic/exp/0002", loss=1.0),  # finished, unsolved: frontier
            _record("synthetic/exp/0003", status="deadline", loss=1.0),  # neither
            _record("mgh/01/start1"),
        ]
    ] * 3
    chosen = panel.select(cases, runs)
    assert chosen["panel"] == ["synthetic/exp/0000", "mgh/01/start1"]
    assert chosen["frontier"] == ["synthetic/exp/0002"]
    assert chosen["repeats"]["synthetic/exp/0000"] == 4  # 4 ms at 1 ms per fit


def test_one_flaky_run_excludes_a_case():
    cases = [_case("synthetic/exp/0000")]
    runs = [[_record("synthetic/exp/0000")], [_record("synthetic/exp/0000", loss=1.0)]]
    chosen = panel.select(cases, runs)
    assert chosen["panel"] == [] and chosen["frontier"] == []


def test_strata_are_capped_and_stc_takes_every_tenth():
    n = panel.STRATUM_CAP * 2
    cases = [_case(f"synthetic/exp/{i:04}") for i in range(n)]
    runs = [[_record(c["id"]) for c in cases]]
    chosen = panel.select(cases, runs)
    assert len(chosen["panel"]) == panel.STRATUM_CAP
    assert chosen["panel"][:2] == ["synthetic/exp/0000", "synthetic/exp/0002"]
    assert chosen["stc"] == chosen["panel"][:: panel.STC_STEP]


def test_whole_groups_are_not_capped():
    n = panel.STRATUM_CAP + 5
    cases = [_case(f"mgh/{i:03}/start1") for i in range(n)]
    chosen = panel.select(cases, [[_record(c["id"]) for c in cases]])
    assert len(chosen["panel"]) == n


def test_panel_file_is_pinned():
    spec = panel.load()
    assert spec["version"] == 4
    assert spec["source"]["tier3_canonical_sha256"] == COMPACT_V4_SHA256
    for key in ("stc", "panel"):
        assert len({panel.stratum(i) for i in spec[key] if i.startswith("shapes/")}) == 10
    assert set(spec["stc"]) <= set(spec["panel"])
    assert set(spec["frontier_stc"]) <= set(spec["frontier"])
    assert not set(spec["panel"]) & set(spec["frontier"])
    assert set(spec["repeats"]) == set(spec["panel"])
    # Weighted reproducer admitted from corrected-build evidence (see panel.py).
    assert "weighted/linear-cancellation" in spec["panel"]
    assert "weighted/linear-cancellation" in spec["stc"]


def test_edited_panel_file_is_rejected(tmp_path):
    spec = json.loads(panel.PANEL_FILE.read_text())
    spec["panel"] = spec["panel"][1:]
    edited = tmp_path / "panel-v4.json"
    edited.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="new panel version"):
        panel.load(edited)


@requires_data
def test_panel_resolves_to_its_pinned_cases():
    workload = build_compact_v4_workload()
    for stage, sizes in (("stc", (117, 23)), ("ltc", (1016, 227))):
        cases = panel.stage_cases(stage, workload)
        assert (len(cases["timed"]), len(cases["frontier"])) == sizes
        assert all(case["repeats"] >= 1 for case in cases["timed"])


def test_stc_signature_uses_pinned_subset():
    spec = panel.load()
    assert panel.stc_ids() == set(spec["stc"] + spec["frontier_stc"])
    assert panel.stc_ids() <= set(spec["panel"] + spec["frontier"])


def test_build_reproduces_pinned_metadata(tmp_path, monkeypatch):
    """Isolate serialization from fitting and the external evidence files."""
    spec = panel.load()
    source = spec["source"]
    chosen = {k: v for k, v in spec.items() if k not in ("version", "source")}
    # The fixture already contains the final measurement counts.
    monkeypatch.setattr(panel, "v4_repeats", lambda repeats: repeats)
    evidence = tmp_path / "ev.json"
    evidence.write_text(json.dumps({"runs": [[]] * source["runs"]}))
    pinned = panel.PANEL_FILE.read_text()
    output = tmp_path / "panel.json"
    monkeypatch.setattr(panel, "PANEL_FILE", output)
    monkeypatch.setattr(panel, "select", lambda *args, **kwargs: chosen)
    monkeypatch.setattr(
        panel,
        "build_compact_v4_workload",
        lambda: [{"id": cid} for cid in spec["panel"] + spec["frontier"]],
    )
    panel.main(["build", str(evidence), "--source", source["build"]])
    generated = json.loads(output.read_text())
    for key in ("evidence_sha256", "tier3_canonical_sha256"):
        generated["source"][key] = source[key]
    assert json.dumps(generated, indent=1) + "\n" == pinned


def test_v4_repeat_reduction_preserves_short_measurements_and_reproducers():
    counts = {f"synthetic/test/{n}": n for n in (1, 2, 5, 6, 12, 200)}
    counts.update({"reproducer/a": 200, "weighted/linear-cancellation": 200})
    assert list(panel.v4_repeats(counts).values()) == [1, 2, 5, 5, 10, 167, 200, 200]
    assert counts["synthetic/test/200"] == 200
