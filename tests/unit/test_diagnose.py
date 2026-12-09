"""Diagnostics are computed on request and expose identifiability."""

import numpy as np

import symbfitrs as sf


def test_diagnostics_exposes_identifiability():
    m = sf.compile("a*x")
    x = np.array([1.0, 2.0])
    d = m.diagnose(x, 2 * x, [2.0])
    assert d.identifiable and d.rank >= 1
    assert d.free == ("a",) and d.warnings == ()
