"""R7 experiment: step 1 must reproduce the register cell; trace selection is deterministic."""

import pytest

from bench.competitive.experiments.r7_dense_mid import _ttt, read_cell, select_traces


def test_cell_matches_register():
    s = read_cell()["summary"]
    assert (s["n_problems"], s["n_cases"]) == (18, 49)
    assert (s["sym_strict_n"], s["minpack_strict_n"], s["both_solve_n"]) == (45, 46, 45)
    assert s["geomean_ratio_ms"] == pytest.approx(0.768748, rel=1e-4)
    assert s["median_ratio_ms"] == pytest.approx(0.603774, rel=1e-4)


def test_selection_slow_and_divergent():
    cell = read_cell()
    full, probs = select_traces(cell, quick=False)
    names = {p["problem"] for p in probs}
    assert "mgh/23_penalty1_n10" in names and "mgh/26_trigonometric_n10" in names
    assert "nist/ENSO" not in names  # symbfitrs wins there; not selected
    assert {c["problem"] for c in full} == names
    assert any(c["start"] == "10x0" and "fails" in c["reason"] for c in full)
    quick, _ = select_traces(cell, quick=True)
    assert [(c["problem"], c["start"]) for c in quick] == [("mgh/23_penalty1_n10", "10x0")]


def test_ttt_first_crossing():
    assert _ttt([1.0, 5.0], [10.0, 0.5], 1.0) == 5.0
    assert _ttt([1.0], [2.0], 1.0) is None
