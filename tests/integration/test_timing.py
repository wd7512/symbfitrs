"""Opt-in phase timings (#304): the phases cover the whole fit on every entry point."""

import numpy as np
import pytest

import symbfitrs as sf

X = np.linspace(0, 5, 2000)
Y = 2.0 * np.exp(-0.7 * X) + 0.3
MODEL = sf.compile("a*exp(-b*x) + c")
STARTS = [[1.0, 1.0, 0.0], [3.0, 2.0, 1.0]]


def _pool(x, y, *, p0, **kw):
    return sf.Pool(2).fit_many([(MODEL, x, y, p0)], progress=False, **kw)[0]


@pytest.mark.parametrize("fit", [MODEL.fit, MODEL.fit_with_history, _pool])
@pytest.mark.parametrize("p0", [STARTS[0], STARTS], ids=["one-start", "multi-start"])
def test_phases_sum_to_the_fit_time_and_leave_the_fit_unchanged(fit, p0):
    plain, timed = (fit(X, Y, p0=p0, budget_ms=2000, timing=t) for t in (False, True))
    assert plain.timing is None
    assert list(timed.timing) == ["bind", "estimators", "solve"]
    assert min(timed.timing.values()) > 0
    assert sum(timed.timing.values()) == pytest.approx(timed.time_ms)
    assert (timed.status, timed.loss, timed.nfev) == (plain.status, plain.loss, plain.nfev)
    np.testing.assert_array_equal(timed.params, plain.params)


def test_estimator_time_covers_every_start_not_only_the_winner():
    # A recognised peak shape, so the staged estimator does real work before each start.
    x = 0.01 + 0.99 * np.arange(2000) / 1999.0
    y = 2.0 / (1.0 + (-0.5 + x) ** 2 / 0.01) + 0.3
    m = sf.compile("a/(1 + (-b + x)**2/c**2) + d")

    def estimators(n):
        fits = (m.fit(x, y, p0=[[9.0] * 4] * n, budget_ms=5000, timing=True) for _ in range(5))
        return min(r.timing["estimators"] for r in fits)

    assert estimators(8) > 3 * estimators(1)
