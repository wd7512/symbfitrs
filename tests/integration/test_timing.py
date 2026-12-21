"""Opt-in phase timings (#304): the phases cover the whole call on every entry point."""

import time

import numpy as np
import pytest

import symbfitrs as sf

X = np.linspace(0, 5, 2000)
Y = 2.0 * np.exp(-0.7 * X) + 0.3
MODEL = sf.compile("a*exp(-b*x) + c")
STARTS = [[1.0, 1.0, 0.0], [3.0, 2.0, 1.0]]


needs_split = pytest.mark.skipif(
    "solve_model" not in MODEL.fit(X, Y, timing="split").timing,
    reason="needs maturin develop --features python,split",
)


def _pool(x, y, *, p0, **kw):
    return sf.Pool(2).fit_many([(MODEL, x, y, p0)], progress=False, **kw)[0]


@pytest.mark.parametrize("fit", [MODEL.fit, MODEL.fit_with_history, _pool])
@pytest.mark.parametrize("p0", [STARTS[0], STARTS], ids=["one-start", "multi-start"])
def test_phases_sum_to_the_fit_time_and_leave_the_fit_unchanged(fit, p0):
    plain, timed = (fit(X, Y, p0=p0, budget_ms=2000, timing=t) for t in (False, True))
    assert plain.timing is None
    phases = timed.timing
    assert ("python" in phases) == (fit is not _pool)
    assert min(phases.values()) > 0
    phases.pop("python", None)
    assert list(phases) == ["bind", "estimators", "solve"]
    assert sum(phases.values()) == pytest.approx(timed.time_ms)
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


@pytest.mark.parametrize("fit", [MODEL.fit, MODEL.fit_with_history])
def test_phases_with_python_cover_the_whole_call(fit):
    def gap():
        start = time.perf_counter()
        r = fit(X, Y, p0=STARTS[0], budget_ms=2000, timing=True)
        wall = (time.perf_counter() - start) * 1e3
        return wall - sum(r.timing.values())

    gaps = [gap() for _ in range(50)]
    assert min(gaps) >= 0  # never more than the caller's own clock saw
    assert min(gaps) < 0.01  # and all of it but entering and leaving the call


def test_python_time_grows_with_the_conversion_work():
    # A list is converted element by element in Python; an array is copied once.
    x, y = X.tolist(), Y.tolist()

    def python(*xy):
        return min(MODEL.fit(*xy, p0=STARTS[0], timing=True).timing["python"] for _ in range(10))

    assert python(x, y) > 3 * python(X, Y)


@needs_split
def test_solve_split_times_both_parts_and_a_later_fit_starts_from_zero():
    # Fits on one thread reuse its accumulators: a second fit must not inherit the first's.
    def split(x, y):
        fits = [MODEL.fit(x, y, p0=STARTS[0], timing="split").timing for _ in range(10)]
        return [min(t[name] for t in fits) for name in ("solve_model", "solve_linalg")]

    small = split(X[::100], Y[::100])
    large = split(X, Y)
    assert min(small) > 0
    assert large[0] > 3 * small[0]
    assert split(X[::100], Y[::100])[0] < large[0] / 3


def test_split_level_without_the_feature_reports_the_phases_only():
    phases = MODEL.fit(X, Y, p0=STARTS[0], timing="split").timing
    assert {"bind", "estimators", "solve", "python"} <= set(phases)
    assert ("solve_model" in phases) == ("solve_linalg" in phases)


@needs_split
@pytest.mark.parametrize("fit", [MODEL.fit, MODEL.fit_with_history, _pool])
@pytest.mark.parametrize("p0", [STARTS[0], STARTS], ids=["one-start", "multi-start"])
def test_split_adds_two_parts_of_solve_and_leaves_the_fit_unchanged(fit, p0):
    plain, split = (fit(X, Y, p0=p0, budget_ms=2000, timing=t) for t in (False, "split"))
    phases = split.timing
    parts = [phases.pop(name) for name in ("solve_model", "solve_linalg")]
    assert min(parts) > 0 and sum(parts) < phases["solve"]
    assert sum(ms for name, ms in phases.items() if name != "python") == pytest.approx(
        split.time_ms
    )
    assert (split.status, split.loss, split.nfev) == (plain.status, plain.loss, plain.nfev)
    np.testing.assert_array_equal(split.params, plain.params)
