"""Throughput chart provenance must come from benchmark results."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("matplotlib")

from bench import throughput  # noqa: E402


def _write_meta(root, suite, topology=None):
    path = root / f"{suite}_throughput" / "records.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"type": "meta", "wall_s": {"1": 1.0}}
    if topology is not None:
        meta["cpu_topology"] = topology
    path.write_text(json.dumps(meta) + "\n")


def test_old_results_have_unknown_topology(tmp_path, monkeypatch):
    monkeypatch.setattr(throughput, "SUITES", ["old"])
    _write_meta(tmp_path, "old")
    assert throughput.load(tmp_path)[2] is None


def test_recorded_topology_used(tmp_path, monkeypatch):
    monkeypatch.setattr(throughput, "SUITES", ["new"])
    topo = {"logical_cpus": 4, "physical_cores": 2, "threads_per_core": 2}
    _write_meta(tmp_path, "new", topo)
    assert throughput.load(tmp_path)[2] == topo


def test_mixed_topologies_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(throughput, "SUITES", ["first", "second"])
    _write_meta(tmp_path, "first", {"logical_cpus": 4})
    _write_meta(tmp_path, "second", {"logical_cpus": 8})
    with pytest.raises(ValueError, match="mixed CPU topologies"):
        throughput.load(tmp_path)


def test_unknown_topology_renders(tmp_path):
    for mode, theme in throughput.THEMES.items():
        path = tmp_path / f"{mode}.png"
        throughput.draw({1: 2.0, 2: 1.0}, path, theme, mode, 1, None)
        assert path.stat().st_size > 0
