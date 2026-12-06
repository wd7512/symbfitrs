"""Focused offline checks for the opt-in real-data report."""

import json

import numpy as np
import pytest

from bench.real_data.__main__ import measure
from bench.real_data.cases import DATA, build_cases, load_rows

COUNTS = {
    "physics/norfolk": (240, 96),
    "chemistry/pentenenitrile": (21, 5),
    "biology/adelie": (121, 30),
    "biology/chinstrap": (55, 13),
    "biology/gentoo": (99, 24),
    "geography/iceland": (31, 10),
}


def test_snapshot_load_and_checksum(tmp_path):
    assert [
        len(load_rows(name))
        for name in ("norfolk.csv", "pentenenitrile.csv", "penguins.csv", "iceland.csv")
    ] == [336, 26, 344, 41]
    penguins = load_rows("penguins.csv")
    assert sum(r["flipper_mm"] == "NA" or r["mass_g"] == "NA" for r in penguins) == 2
    (tmp_path / "iceland.csv").write_bytes((DATA / "iceland.csv").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_rows("iceland.csv", tmp_path)


def test_case_ids_and_deterministic_disjoint_splits():
    cases = build_cases()
    assert len(cases) == 12
    by_curve = {}
    for c, again in zip(cases, build_cases(), strict=True):
        p = c.problem
        assert p.pid == again.problem.pid
        curve = p.pid.removeprefix("real_data/").rsplit("/", 1)[0]
        assert (len(c.train_ids), len(c.test_ids)) == COUNTS[curve]
        assert not set(c.train_ids) & set(c.test_ids)
        assert p.ref_mode == "none" and p.ref_loss is None and p.ref_params is None
        assert c.train_ids == again.train_ids and c.test_ids == again.test_ids
        np.testing.assert_array_equal(p.model.x, again.problem.model.x)
        np.testing.assert_array_equal(p.y, again.problem.y)
        np.testing.assert_array_equal(c.test_y, again.test_y)
        np.testing.assert_array_equal(p.starts["default"], again.problem.starts["default"])
        if curve in by_curve:
            assert by_curve[curve] == (c.train_ids, c.test_ids)
        by_curve[curve] = (c.train_ids, c.test_ids)
        if p.dataset in ("physics", "geography"):
            assert max(c.train_ids) < min(c.test_ids)
        elif p.dataset == "chemistry":
            assert c.test_ids == ("312.3", "336.2", "355.1", "372.5", "392.5")
        else:
            ids = sorted(map(int, c.train_ids + c.test_ids))
            assert list(map(int, c.test_ids)) == ids[4::5]
    assert set(by_curve) == set(COUNTS)


@pytest.mark.parametrize("case", build_cases(), ids=lambda c: c.problem.pid)
def test_smoke_report(case):
    r = measure(case)
    assert r["id"] == case.problem.pid
    assert r["finite"] and len(r["params"]) == case.problem.p
    assert r["n_train"] == case.problem.m
    assert r["n_test"] == len(case.test_y)
    assert r["wall_ms"] >= 0 and r["rust_ms"] >= 0
    for partition in ("train", "held_out", "held_out_train_mean"):
        assert r[partition]["rmse"] >= 0
        assert r[partition]["sse"] >= 0
        assert np.isfinite(r[partition]["r2"])
    json.dumps(r, allow_nan=False)
