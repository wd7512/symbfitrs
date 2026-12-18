"""Per-job bounds in `Pool.fit_many`: a job's own box wins over the shared one."""

import numpy as np
import pytest

import symbfitrs as sf

EXPR = "a*exp(-b*x) + c"
X = np.linspace(0, 5, 60)
Y = 2.0 * np.exp(-0.7 * X) + 0.3


def test_per_job_bounds_match_independent_fits_and_keep_order():
    m = sf.compile(EXPR)
    capped, wide = {"b": (None, 0.5)}, {"b": (0.6, 0.8)}
    jobs = [
        (EXPR, X, Y, None, None, capped),
        (m, X, Y, None, None, wide),
        (EXPR, X, -Y),  # a third job with no box of its own: nothing leaks into it
    ]
    out = sf.Pool(threads=2).fit_many(jobs, budget_ms=200, progress=False)
    want = [m.fit(X, Y, budget_ms=200, bounds=capped), m.fit(X, Y, budget_ms=200, bounds=wide)]
    for got, expected in zip(out[:2], want, strict=True):
        assert got.status == expected.status
        np.testing.assert_array_equal(got.params, expected.params)
    assert out[0]["b"] == pytest.approx(0.5)
    assert out[1]["b"] == pytest.approx(0.7)
    assert out[2].as_dict() == pytest.approx({"a": -2.0, "b": 0.7, "c": -0.3})


def test_per_job_bounds_override_shared_and_shared_fills_the_rest():
    # The shared box caps b at 0.5 and keeps a >= 0; the first job's own box replaces
    # the shared b entry as a whole, so its b lower side is unbounded, not the shared 0.
    growing = 2.0 * np.exp(0.7 * X) + 0.3  # b = -0.7
    jobs = [
        (EXPR, X, growing, [2.0, -0.7, 0.3], None, {"b": (None, 0.5)}),
        (EXPR, X, growing, [2.0, -0.7, 0.3]),
    ]
    out = sf.Pool(threads=2).fit_many(
        jobs, budget_ms=200, progress=False, bounds={"b": (0, 0.5), "a": (0, None)}
    )
    assert out[0]["b"] == pytest.approx(-0.7, abs=1e-6)
    assert out[1]["b"] == pytest.approx(0.0, abs=1e-9)
    want = sf.compile(EXPR).fit(
        X, growing, p0=[2.0, -0.7, 0.3], budget_ms=200, bounds={"b": (None, 0.5), "a": (0, None)}
    )
    np.testing.assert_array_equal(out[0].params, want.params)


def test_mixed_parameter_orders_get_bounds_by_name():
    m = sf.compile(EXPR, params=["c", "b", "a"])
    jobs = [
        (m, X, Y, None, None, {"b": (None, 0.5)}),
        (EXPR, X, Y, None, None, {"b": (None, 0.5)}),
        (sf.compile(EXPR), X, Y, None, None, {"c": (0.3, 0.3), "b": (None, 0.5)}),
        (sf.compile("a*exp(-b*t) + c", variables=["t"]), X, Y, None, None, {"b": (None, 0.5)}),
    ]
    out = sf.Pool(threads=2).fit_many(jobs, budget_ms=200, progress=False)
    assert out[0].names == ("c", "b", "a") and out[0]["b"] == pytest.approx(0.5)
    want = m.fit(X, Y, budget_ms=200, bounds={"b": (None, 0.5)})
    np.testing.assert_array_equal(out[0].params, want.params)
    np.testing.assert_array_equal(
        out[1].params, sf.compile(EXPR).fit(X, Y, budget_ms=200, bounds={"b": (None, 0.5)}).params
    )
    assert out[2]["c"] == pytest.approx(0.3) and out[2]["b"] == pytest.approx(0.5)
    assert out[3]["b"] == pytest.approx(0.5)


def test_fixed_and_one_sided_per_job_bounds_with_p0_and_weights():
    m = sf.compile(EXPR)
    w = np.ones(X.size)
    jobs = [
        (m, X, Y, [1, 1, 0], w, {"b": (0.5, 0.5)}),  # fixed
        (m, X, -Y, None, None, {"a": (0, None)}),  # one-sided: a held at 0
        (m, X, Y, None, None, {"b": (0.6, None)}),  # one-sided lower, never binds
    ]
    out = sf.Pool(threads=2).fit_many(jobs, budget_ms=200, progress=False)
    assert out[0]["b"] == pytest.approx(0.5)
    np.testing.assert_array_equal(
        out[0].params,
        m.fit(X, Y, p0=[1, 1, 0], weights=w, budget_ms=200, bounds={"b": (0.5, 0.5)}).params,
    )
    assert abs(out[1]["a"]) < 1e-12
    assert out[2]["b"] == pytest.approx(0.7)


def test_invalid_per_job_bounds_are_errors_for_that_job_only():
    m = sf.compile(EXPR)
    jobs = [
        (m, X, Y, None, None, {"b": (None, 0.5)}),
        (m, X, Y, None, None, {"nope": (0, 1)}),
        (EXPR, X, -Y),
        (m, X, Y, None, None, {"b": (1.0, 0.0)}),
        (m, X, Y, None, None, {"b": (np.nan, 1)}),
        ("a*exp(-b*x", X, Y, None, None, {"b": (0, 1)}),
        (m, X, Y[:-1], None, None, {"b": (0, 1)}),
        (m, X),
        (m, X, Y, None, None, {"b": (0, 1)}, "extra"),
        (EXPR, X, Y, None, None, {"b": (0.6, 0.8)}),
    ]
    out = sf.Pool(threads=2).fit_many(
        jobs, budget_ms=200, progress=False, bounds={"a": (None, None)}
    )
    assert [r.status == "error" for r in out] == [
        False,
        True,
        False,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert "nope" in out[1].message
    assert out[0]["b"] == pytest.approx(0.5)
    assert out[2].as_dict() == pytest.approx({"a": -2.0, "b": 0.7, "c": -0.3})
    assert out[9]["b"] == pytest.approx(0.7)


def test_shared_name_matching_no_job_still_raises_with_per_job_bounds():
    jobs = [(EXPR, X, Y, None, None, {"b": (0, 1)})]
    with pytest.raises(ValueError, match="no job"):
        sf.Pool(threads=1).fit_many(jobs, budget_ms=50, progress=False, bounds={"aa": (0, None)})
