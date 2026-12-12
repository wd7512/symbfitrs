"""Diagnostics are computed on request and expose identifiability."""

import numpy as np

import symbfitrs as sf


def test_diagnostics_exposes_identifiability():
    m = sf.compile("a*x")
    x = np.array([1.0, 2.0])
    d = m.diagnose(x, 2 * x, [2.0])
    assert d.identifiable and d.rank == 1
    assert d.free == ("a",) and d.warnings == ()


def test_rank_cutoff_comes_from_the_solver():
    # diagnose() uses the Rust rank cut-off (src/constants.rs) rather than a copy of it.
    assert np.finfo(float).eps == sf._core.RANK_RTOL
