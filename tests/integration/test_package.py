"""The installed package: compile, fit and Pool.fit_many."""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erfc

import symbfitrs as sf
from bench.suites import nist

NIST = Path(__file__).resolve().parents[2] / "data" / "external" / "nist"
X = np.linspace(0, 5, 60)
Y = 2.0 * np.exp(-0.7 * X) + 0.3


def test_compile_names_params_and_linear_set():
    m = sf.compile("a*exp(-b*x) + c")
    assert (m.params, m.variables, m.linear) == (["a", "b", "c"], ["x"], ["a", "c"])
    assert sf.compile("a*exp(-b*x) + c", params=["c", "b", "a"]).params == ["c", "b", "a"]
    for bad in ("a*exp(-b*x", "a*foo(x)", "2*x", "a $ x"):
        with pytest.raises(ValueError):
            sf.compile(bad)


def test_fit_recovers_parameters():
    r = sf.compile("a*exp(-b*x) + c").fit(X, Y, budget_ms=50)
    assert r.success and r.status == "converged"
    np.testing.assert_allclose(r.params, [2.0, 0.7, 0.3], rtol=1e-10)
    assert r["b"] == pytest.approx(0.7) and set(r.as_dict()) == {"a", "b", "c"}
    assert r.loss < 1e-25 and r.nfev > 0 and 0 < r.time_ms < 50


def test_fit_input_forms():
    m = sf.compile("a*x + b*sin(k*t)", variables=["x", "t"])
    x, t = np.linspace(0, 1, 40), np.linspace(0, 3, 40)
    y = 1.5 * x - 0.5 * np.sin(2.0 * t)
    for cols in ({"x": x, "t": t}, np.vstack([x, t]), [x, t]):
        r = m.fit(cols, y, p0=[1, 1, 1.8], budget_ms=50)
        np.testing.assert_allclose(r.params, [1.5, -0.5, 2.0], rtol=1e-8)
    w = np.r_[np.ones(39), 0.0]  # a zero weight hides the outlier
    r = m.fit([x, t], np.r_[y[:-1], 99.0], p0=[1, 1, 1.8], weights=w, budget_ms=50)
    np.testing.assert_allclose(r.params, [1.5, -0.5, 2.0], rtol=1e-8)
    with pytest.raises(ValueError):
        m.fit(x, y)  # one column for two variables
    with pytest.raises(ValueError):
        m.fit([x, t], y, p0=[1, 2])
    with pytest.raises(ValueError):
        m.fit([x, t[:-1]], y)


def test_weighted_loss_subtracts_before_scaling():
    # Residuals are w*(f-y), not w*f - w*y. At 1e16 scale each product below is
    # ~1e15, where the float spacing is 0.125, so the old arithmetic rounds the
    # ~0.4 residuals to 0.5 and misreports the loss by tens of percent; the
    # reported loss must match the Python-computed w*(f-y) loss at the params.
    m = sf.compile("x + a")
    x = np.array([1e16, 1e16])
    y = np.array([1e16 - 2.0, 1e16 + 6.0])
    w = np.array([0.1, 0.1])
    r = m.fit(x, y, p0=[0.0], weights=w, budget_ms=50)
    expected = float(np.mean((w * (m.predict(x, r.params) - y)) ** 2))
    assert r.loss == pytest.approx(expected, rel=1e-9)


def test_deadline_returns_best_so_far():
    m = sf.compile(" + ".join(f"a{k}*exp(-b{k}*x)" for k in range(12)))
    r = m.fit(X, Y, p0=np.linspace(0.1, 3, 24), budget_ms=0.01)
    assert r.status == "deadline" and r.params.shape == (24,)
    assert r.history_ms.size == r.history_loss.size == 0
    assert np.all(np.isfinite(r.params))
    # the 10 us budget can expire while binding, before any evaluation: then there is no
    # best loss yet (NaN) and params is the start
    assert np.isfinite(r.loss) == (r.nfev > 0)
    if r.nfev == 0:
        np.testing.assert_array_equal(r.params, np.linspace(0.1, 3, 24))


def test_fit_many_keeps_order_and_isolates_errors():
    jobs = [
        ("a*exp(-b*x) + c", X, Y),
        ("a*exp(-b*x", X, Y),
        ("a*x + c", X, 3 * X - 1),
        ("a*exp(-b*x) + c", X, Y[:-1]),
        ("a*exp(-b*x) + c", X, -Y, [-1, 1, 0]),
    ] * 50
    out = sf.Pool(threads=4).fit_many(jobs, budget_ms=20, progress=False)
    assert len(out) == len(jobs)
    for i in range(0, len(jobs), 5):
        np.testing.assert_allclose(out[i].params, [2.0, 0.7, 0.3], rtol=1e-8)
        assert out[i + 1].status == "error" and "expected" in out[i + 1].message
        assert out[i + 2].as_dict() == pytest.approx({"a": 3.0, "c": -1.0})
        assert out[i + 3].status == "error" and not out[i + 3].success
        np.testing.assert_allclose(out[i + 4].params, [-2.0, 0.7, -0.3], rtol=1e-8)


@pytest.mark.parametrize("count", [0, 1, 64])
def test_fit_many_reports_every_completed_job(monkeypatch, count):
    from tqdm import auto

    updates = []

    class Progress:
        def __init__(self, total, unit):
            assert total == count

        def update(self, delta):
            assert delta > 0
            updates.append(delta)

        def close(self):
            pass

    monkeypatch.setattr(auto, "tqdm", Progress)
    jobs = [("a*x", X, 2 * X)] * count
    assert len(sf.Pool(2).fit_many(jobs)) == count
    assert sum(updates) == count


@pytest.mark.skipif(not NIST.exists(), reason="uv run -m bench.prepare nist")
def test_nist_certified_rss_from_both_starts():
    for nb in nist.load(NIST):
        m = sf.compile(nb.expr, nb.variables, nb.params)
        x = nb.x if nb.x.ndim == 1 else nb.x.T
        for start in ("start1", "start2"):
            r = m.fit(x, nb.y, p0=nb.starts[start], budget_ms=500)
            rss = r.loss * nb.y.size
            assert rss == pytest.approx(nb.certified_rss, rel=1e-6, abs=1e-20), (nb.name, start)


def test_predict():
    m = sf.compile("a*exp(-b*x) + c")
    np.testing.assert_allclose(m.predict(X, [2.0, 0.7, 0.3]), Y, rtol=1e-15)
    with pytest.raises(ValueError):
        m.predict(X, [1.0, 2.0])


@pytest.mark.parametrize("batch", [False, True])
def test_convergence_history_uses_the_status_and_tracks_the_best_loss(batch):
    m = sf.compile("a*exp(-b*x) + c")
    if batch:
        pool = sf.Pool(threads=1)
        default = pool.fit_many([(m, X, Y)], budget_ms=50, progress=False)[0]
        r = pool.fit_many([(m, X, Y)], budget_ms=50, progress=False, record_history=True)[0]
    else:
        default = m.fit(X, Y, budget_ms=50)
        r = m.fit_with_history(X, Y, budget_ms=50)
    assert default.history_ms.size == default.history_loss.size == 0
    assert default.steps == r.steps and default.n_nonfinite == r.n_nonfinite
    np.testing.assert_array_equal(default.params, r.params)
    assert r.converged == (r.status == "converged")
    assert r.steps > 0
    assert r.history_loss.size > 0 and r.history_loss[-1] == r.loss
    assert np.all(np.diff(r.history_loss) < 0) and np.all(np.diff(r.history_ms) >= 0)
    assert r.history_ms[-1] <= r.time_ms and r.n_nonfinite == 0


def test_wrap_step_expwerfc_and_declared_pi():
    x = np.linspace(-6, 6, 80)
    m = sf.compile("a*wrap(x - b) + c*step(x - 1) + expwerfc(d*x, 2 - x)")
    np.testing.assert_allclose(
        m.predict(x, [1.5, 0.5, 2.0, 0.3]),
        1.5 * np.angle(np.exp(1j * (x - 0.5))) + 2.0 * (x >= 1) + np.exp(0.3 * x) * erfc(2 - x),
        rtol=1e-13,
    )
    assert sf.compile("pi*x", params=["pi"]).predict(X, [2.0])[1] == 2.0 * X[1]


def test_fit_many_takes_models_with_their_own_variables_and_weights():
    m = sf.compile("a*u + b", variables=["u"])
    w = np.r_[np.ones(59), 0.0]
    jobs = [(m, X, np.r_[3 * X[:-1] + 1, 99.0], None, w), ("a*exp(-b*x) + c", X, Y)]
    out = sf.Pool(threads=2).fit_many(jobs, budget_ms=50, progress=False)
    np.testing.assert_allclose(out[0].params, [3.0, 1.0], rtol=1e-10)
    np.testing.assert_allclose(out[1].params, [2.0, 0.7, 0.3], rtol=1e-8)


def test_atan2_matches_numpy():
    x = np.linspace(-3, 3, 41)
    m = sf.compile("atan2(a*x - 1, b)")
    np.testing.assert_allclose(m.predict(x, [1.2, -0.5]), np.arctan2(1.2 * x - 1, -0.5), rtol=1e-15)


def test_extended_functions_support_fitting_and_declared_pi():
    x = np.linspace(-4.0, 4.0, 97)
    m = sf.compile("a*wrap(x) + b*step(x) + c*atan2(x,1) + d*expwerfc(x,0)")
    y = 2.0 * np.angle(np.exp(1j * x)) + 3.0 * (x >= 0) - 0.5 * np.arctan2(x, 1) + 0.1 * np.exp(x)
    r = m.fit(x, y, budget_ms=100)
    np.testing.assert_allclose(r.params, [2, 3, -0.5, 0.1], atol=1e-9)
    pi = sf.compile("pi*x", params=["pi"]).fit(x, 3.0 * x, budget_ms=100)
    assert pi["pi"] == pytest.approx(3.0)


def test_mod_is_euclidean_and_rejects_invalid_or_fitted_periods():
    m = sf.compile("a + b*mod(x, 360)")
    x = np.array([-370.0, -360.0, -10.0, 0.0, 360.0, 720.0])
    np.testing.assert_allclose(
        m.predict(x, [5.0, 2.0]), [705.0, 5.0, 705.0, 5.0, 5.0, 5.0], atol=1e-9
    )
    xs = np.array([-10.0, 10.0, 369.5])  # away from the discontinuities at multiples of 360
    np.testing.assert_allclose(m.jacobian(xs, [5.0, 2.0]), np.c_[np.ones(3), [350, 10, 9.5]])
    eps = 1e-9
    np.testing.assert_allclose(
        m.predict(np.array([360 - eps, 360 + eps]), [0.0, 1.0]), [360 - eps, eps], atol=1e-7
    )
    for bad in (
        "mod(x, 0)",
        "mod(x, -360)",
        "mod(x, p)",
        "mod(x, 360, 1)",
        "mod(x)",
        "mod(x, 1e999)",
    ):
        with pytest.raises(ValueError):
            sf.compile(bad)


def _euclidean(x, period):
    r = math.fmod(x, period)
    if r < 0.0:
        r += period
    return 0.0 if r >= period or r == 0.0 else r


@pytest.mark.parametrize(
    ("x", "period", "expected"),
    [
        (1e20, 3.0, 1.0),
        (-1e20, 3.0, 2.0),
        (-1e-17, 360.0, 0.0),
        (-1e-300, 3.0, 0.0),
        (-360.0, 360.0, 0.0),
        (-370.0, 360.0, 350.0),
        (1e20, 1e-300, 6.999974332962256e-301),
        (1e300, 1e-300, 4.891554850853602e-301),
        (-1e20, 1e-300, 3.000025667037744e-301),
        (1e-320, 1e300, 1e-320),
        (-1e-320, 3.0, 0.0),
    ],
)
def test_mod_exact_remainders_match_fmod(x, period, expected):
    assert _euclidean(x, period) == expected
    m = sf.compile(f"a + mod(x, {period!r})")
    got = m.predict(np.array([x]), [0.0])[0]
    assert got == expected, (x, period, got, expected)


def test_mod_is_always_in_range_even_with_tiny_periods():
    values = [
        -1e300,
        -1e20,
        -720.0,
        -360.0,
        -370.0,
        -1e-300,
        -0.0,
        0.0,
        1e-300,
        1.0,
        math.nextafter(360.0, 0.0),
        math.nextafter(360.0, math.inf),
        360.0,
        720.0,
        1e20,
        1e300,
    ]
    x = np.asarray(values)
    for period in (3.0, 360.0, 1e-300, 1e-320, 1e300):
        m = sf.compile(f"a + mod(x, {period!r})")
        got = m.predict(x, [0.0])
        assert np.all((got >= 0.0) & (got < period)), (period, got)


def test_mod_nonfinite_inputs_and_constant_folding():
    m = sf.compile("a + mod(x, 3)")
    got = m.predict(np.array([np.nan, np.inf, -np.inf]), [0.0])
    assert np.all(np.isnan(got))
    folded_inf = sf.compile("a + mod(1e999, 3)")
    assert np.isnan(folded_inf.predict(np.array([0.0]), [0.0])[0])
    for x, period in [
        (1e20, 3.0),
        (-1e20, 3.0),
        (-1e-300, 3.0),
        (1e20, 1e-300),
        (1e300, 1e-300),
    ]:
        folded = sf.compile(f"a + b*mod({x!r}, {period!r})")
        runtime = sf.compile(f"a + b*mod(x, {period!r})")
        theta = [2.5, -3.0]
        np.testing.assert_array_equal(runtime.predict([x], theta), folded.predict([0.0], theta))
        np.testing.assert_array_equal(runtime.jacobian([x], theta), folded.jacobian([0.0], theta))


def test_mod_phase_offset_is_fitted_nonlinearly():
    x = np.linspace(0, 720, 145)
    # Solving c as linear (it has constant derivative) gave a=4.83, c=-4.83 even from the truth.
    r = sf.compile("a + mod(x - c, 360)").fit(x, 5 + np.mod(x - 20, 360), p0=[5.0, 20.0])
    assert r["a"] == pytest.approx(5.0) and r["c"] == pytest.approx(20.0)


def _exp_problem():
    x = np.linspace(0, 5, 60)
    return x, 2.0 * np.exp(-0.7 * x) + 0.3


def test_trace_is_opt_in_and_starts_at_the_start():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    assert m.fit(x, y, p0=[1, 1, 0]).trace is None
    r = m.fit(x, y, p0=[1, 1, 0], trace=True)
    assert r.trace.shape == (r.steps + 1, 3)
    # step 0 is the start in names order; the linear parameters (a, c) are already solved at it
    assert r.trace[0][1] == 1.0
    full_p0 = sf.compile("exp(-b*x)*sin(c*x)").fit(x, y, p0=[0.5, 2.0], trace=True, max_steps=0)
    np.testing.assert_array_equal(full_p0.trace, [[0.5, 2.0]])  # no linear parameters: exactly p0
    np.testing.assert_allclose(r.trace[-1], r.params)  # accepted updates only improve the loss


def test_max_steps_caps_accepted_updates_and_is_a_trace_prefix():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    full = m.fit(x, y, p0=[1, 1, 0], trace=True)
    assert full.steps > 3
    for k in (0, 1, 3):
        r = m.fit(x, y, p0=[1, 1, 0], trace=True, max_steps=k)
        assert (r.status, r.steps, len(r.trace)) == ("max_iterations", k, k + 1)
        np.testing.assert_array_equal(r.trace, full.trace[: k + 1])
        np.testing.assert_array_equal(r.params, r.trace[-1])
    # a cap beyond convergence changes nothing
    r = m.fit(x, y, p0=[1, 1, 0], trace=True, max_steps=10_000)
    assert r.status == full.status and r.steps == full.steps


def test_trace_follows_names_order_on_the_fallback_and_linear_paths():
    x, y = _exp_problem()
    lin = sf.compile("a*x + c").fit(x, 3 * x + 1, trace=True)  # fully linear: one solve
    assert lin.status == "converged" and lin.trace.shape == (1, 2)
    full = sf.compile("exp(-b*x)*sin(c*x)").fit(x, y, p0=[0.5, 2.0], trace=True, max_steps=2)
    assert full.trace.shape[1] == 2 and full.steps <= 2


def test_deadline_keeps_the_trace_so_far():
    x, y = _exp_problem()
    r = sf.compile("a*exp(-b*x) + c").fit(x, y, p0=[1, 1, 0], budget_ms=0.0, trace=True)
    assert r.status == "deadline" and r.trace.shape[1] == 3
    assert len(r.trace) in (0, r.steps + 1)  # nothing evaluated, or the steps taken so far


def test_fit_many_trace_matches_fit():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    jobs = [(m, x, y, [1, 1, 0]), (m, x, y * 2, [1, 1, 0])]
    pooled = sf.Pool(threads=2).fit_many(jobs, progress=False, trace=True, max_steps=4)
    for (_, xx, yy, p0), got in zip(jobs, pooled, strict=True):
        want = m.fit(xx, yy, p0=p0, trace=True, max_steps=4)
        assert got.status == want.status == "max_iterations" and got.steps == 4
        np.testing.assert_array_equal(got.trace, want.trace)
    assert sf.Pool(threads=1).fit_many(jobs, progress=False)[0].trace is None


def test_default_fit_matches_the_unbounded_baseline():
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(X, Y, budget_ms=50)
    assert (r.status, r.nfev) == ("converged", 6)  # unchanged by the bounds plumbing
    np.testing.assert_array_equal(r.params, m.fit(X, Y, budget_ms=50, bounds=None).params)


def test_bounds_keep_the_fit_inside_the_box_and_validate_names():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(x, y, p0=[1, 0.2, 0], bounds={"b": (None, 0.5)})  # the true b is 0.7
    assert r["b"] == pytest.approx(0.5) and r.success
    for bad in ({"nope": (0, 1)}, {"b": (np.nan, 1)}, {"b": (1.0, 0.0)}, {"b": (None, np.nan)}):
        with pytest.raises(ValueError):
            m.fit(x, y, bounds=bad)
    # bounds that never bind change nothing
    base = m.fit(x, y, p0=[1, 1, 0])
    wide = m.fit(x, y, p0=[1, 1, 0], bounds={"b": (-1e6, 1e6)})
    assert (wide.status, wide.nfev) == (base.status, base.nfev)
    np.testing.assert_array_equal(wide.params, base.params)


def test_a_bounded_linear_parameter_is_held_at_its_bound():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(x, -y, bounds={"a": (0, None)})  # the true amplitude is negative: held at its bound
    assert abs(r["a"]) < 1e-12
    with pytest.raises(ValueError):
        m.fit(x, y, bounds={"b": (1.0, 0.0)})


def test_fit_many_takes_bounds_by_name():
    x, y = _exp_problem()
    expr = "a*exp(-b*x) + c"
    jobs = [
        (expr, x, -y),  # an expression: its parameters are found by name for the bounds
        (sf.compile(expr), x, -y),
        ("k*x", x, y),  # no parameter "a": fitted without bounds
    ]
    r = sf.Pool(threads=2).fit_many(jobs, bounds={"a": (0, None)}, progress=False)
    assert abs(r[0]["a"]) < 1e-12 and abs(r[1]["a"]) < 1e-12
    assert r[2].status == "converged"
    with pytest.raises(ValueError, match="no job"):  # a name that no job has is a typo
        sf.Pool(threads=1).fit_many(jobs, bounds={"aa": (0, None)}, progress=False)


def test_bounds_apply_to_every_start_and_reject_empty_boxes():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(x, y, p0=[[1, 3, 0], [1, -4, 0], [1, 0.1, 0]], bounds={"b": (0, 0.5)})
    assert np.all((r.start_params[:, 1] >= 0) & (r.start_params[:, 1] <= 0.5))
    assert r["b"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        m.fit(x, y, bounds={"b": (np.inf, np.inf)})


def test_several_starts_keep_the_best():
    m = sf.compile("a*sin(c*x)")
    x = np.arange(200) * 0.05
    y = 1.5 * np.sin(3.0 * x)
    one = m.fit(x, y, p0=[1.0, 0.5], budget_ms=200)
    assert one.loss > 1e-3 and one.start_losses.shape == (1,) and one.start_params.shape == (1, 2)
    r = m.fit(x, y, p0=[[1.0, 0.5], [1.0, 2.9], [1.0, 9.0]], budget_ms=300)
    assert r.loss < 1e-20 and r["c"] == pytest.approx(3.0, abs=1e-8)
    assert r.start_losses.shape == (3,) and r.start_params.shape == (3, 2)
    assert r.start_losses[1] == r.loss and r.start_losses[0] == one.loss
    with pytest.raises(ValueError):
        m.fit(x, y, p0=np.ones((1, 2, 2)))


def test_fit_many_takes_several_starts():
    m = sf.compile("a*sin(c*x)")
    x = np.arange(200) * 0.05
    y = 1.5 * np.sin(3.0 * x)
    jobs = [
        (m, x, y, [[1.0, 0.5], [1.0, 2.9]]),
        (m, x, y, [1.0, 0.5]),
        (m, x, y, np.ones((1, 2, 2))),
    ]
    r = sf.Pool(threads=2).fit_many(jobs, budget_ms=300, progress=False)
    assert r[0].loss < 1e-20 and r[0].start_losses.shape == (2,)
    assert r[1].start_losses.shape == (1,) and r[1].loss > 1e-3
    assert r[2].status == "error"


def test_profile_minimum_matches_the_free_fit():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    free = m.fit(x, y, p0=[1, 1, 0])
    grid = np.linspace(free["b"] - 0.2, free["b"] + 0.2, 41)  # contains the free fit's b
    prof = m.profile(x, y, fix={"b": grid}, p0=[1, 1, 0], budget_ms=50)
    assert prof.loss.shape == (41,) and prof.params.shape == (41, 3) and prof.fixed == ("b",)
    k = int(np.nanargmin(prof.loss))
    assert abs(grid[k] - free["b"]) <= 0.01 + 1e-12
    assert np.all(prof.loss >= free.loss - 1e-12)  # fixing a parameter cannot beat the free fit
    np.testing.assert_allclose(prof.params[:, m.params.index("b")], grid)
    assert prof.best()["b"] == grid[k]


def test_profile_two_parameters_and_bad_names():
    m = sf.compile("a*exp(-b*x) + c*x")
    x = np.linspace(0, 4, 60)
    y = 2.0 * np.exp(-0.7 * x) + 0.3 * x
    prof = m.profile(x, y, fix={"b": [0.5, 0.7, 0.9], "c": [0.1, 0.3]}, p0=[1, 1, 1])
    assert prof.loss.shape == (3, 2)
    assert np.unravel_index(np.nanargmin(prof.loss), (3, 2)) == (1, 1)
    with pytest.raises(ValueError):
        m.profile(x, y, fix={"nope": [1.0]})
    with pytest.raises(ValueError):
        m.profile(x, y, fix={})
    with pytest.raises(ValueError, match="no parameter to fit"):
        m.profile(x, y, fix={"a": [1.0], "b": [0.7], "c": [0.3]})
    with pytest.raises(ValueError, match="finite"):
        m.profile(x, y, fix={"b": []}).best()


def test_profile_takes_bounds():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    # bounds on the fixed parameter are dropped; those on free ones apply at every grid point
    prof = m.profile(x, y, fix={"b": [0.6, 0.7]}, bounds={"b": (0, 0.1), "c": (None, 0.2)})
    assert np.all(prof.params[..., m.params.index("c")] <= 0.2 + 1e-12)
    # multi-start is deferred, so p0 must be one vector
    with pytest.raises(ValueError):
        m.profile(x, y, fix={"b": [0.7]}, p0=[[1, 0, 0], [2, 0, 0.3]])


def test_jacobian_matches_finite_differences():
    m = sf.compile("a*exp(-b*x) + c")
    th = np.array([2.0, 0.7, 0.3])
    jac = m.jacobian(X, th)
    h = 1e-7
    fd = np.column_stack(
        [(m.predict(X, th + h * e) - m.predict(X, th - h * e)) / (2 * h) for e in np.eye(3)]
    )
    assert jac.shape == (X.size, 3)
    np.testing.assert_allclose(jac, fd, rtol=1e-6, atol=1e-8)


@pytest.mark.skip(reason="Re-entry in #19")
def test_prior_gives_the_map_estimate():
    m = sf.compile("a*x + b")
    x = np.linspace(0, 1, 20)
    y = 3 * x + 1 + np.random.default_rng(0).normal(0, 0.1, x.size)
    w = np.full(x.size, 10.0)  # 1 / sigma
    mean, cov = np.array([2.0, 0.0]), np.diag([0.5, 0.2]) ** 2
    r = m.fit(x, y, weights=w, prior=(mean, cov), budget_ms=100)
    # linear model + Gaussian prior: the MAP estimate is the ridge solution
    a = np.column_stack([x, np.ones_like(x)]) * w[:, None]
    prec = np.linalg.inv(cov)
    exact = np.linalg.solve(a.T @ a + prec, a.T @ (w * y) + prec @ mean)
    np.testing.assert_allclose(r.params, exact, rtol=1e-8)
    tight = m.fit(x, y, weights=w, prior=(mean, np.eye(2) * 1e-12), budget_ms=100)
    np.testing.assert_allclose(tight.params, mean, atol=1e-4)
    res = sf.Pool(threads=2).fit_many(
        [(m, x, y, None, w)], prior=(mean, cov), budget_ms=2000, progress=False
    )[0]
    np.testing.assert_allclose(res.params, exact, rtol=1e-8)
    with pytest.raises(ValueError, match="positive definite"):
        m.fit(x, y, prior=(mean, -np.eye(2)))


def test_a_zero_basis_column_at_the_start_is_not_convergence():
    # Beale's problem: at b = 1 the basis column 1 - b**i is zero, and variable projection
    # used to stop there at once (loss 4.73) instead of reaching the minimum at (3, 0.5).
    i = np.array([1.0, 2.0, 3.0])
    y = np.array([1.5, 2.25, 2.625])
    m = sf.compile("a*(1 - b**i)", variables=["i"])
    for p0 in ([1.0, 1.0], [1.0, 0.9]):
        r = m.fit([i], y, p0=p0, budget_ms=25)
        assert r.status == "converged" and r.loss < 1e-20, (p0, r)
        np.testing.assert_allclose(r.params, [3.0, 0.5], rtol=1e-8)


@pytest.mark.parametrize("k", [2, 3, 5, 10, 12])
def test_a_rank_one_linear_model_gets_the_least_squares_answer(k):
    # i*(1*x1 + ... + k*xk) has a rank-1 basis; with 10 parameters the linear solve used to
    # return a wrong answer (SSE 7.26 instead of 4.63) as "converged".
    i = np.arange(1, 21, dtype=float)
    expr = "i*(" + " + ".join(f"{j}*x{j}" for j in range(1, k + 1)) + ")"
    r = sf.compile(expr, variables=["i"]).fit([i], np.ones(20), p0=[1.0] * k, budget_ms=25)
    sse_min = 20 - i.sum() ** 2 / (i**2).sum()
    assert r.status == "converged"
    assert r.loss * 20 == pytest.approx(sse_min, rel=1e-12)
    # the minimum-norm solution: x_j proportional to j
    np.testing.assert_allclose(
        r.params,
        np.arange(1, k + 1) * i.sum() / (i**2).sum() / (np.arange(1, k + 1) ** 2).sum(),
        rtol=1e-10,
    )


def test_unrecorded_bounded_fit_returns_the_clamped_start():
    r = sf.compile("a*x").fit(X, 2 * X, p0=[5.0], bounds={"a": (0, 1)}, budget_ms=0)
    np.testing.assert_array_equal(r.params, [1.0])


def test_finite_jacobian_whose_norm_overflows_still_fits():
    x = np.array([0.0, 1.0, 2.0])
    r = sf.compile("1e200*a + b*x").fit(x, x, p0=[0.0, 0.0], bounds={"a": (0, 0)})
    assert r.status == "converged" and r.loss < 1e-25
    np.testing.assert_allclose(r.params, [0.0, 1.0], atol=1e-12)


def test_declared_parameter_may_share_a_function_name():
    np.testing.assert_allclose(sf.compile("max*x", params=["max"]).predict([1, 2], [3]), [3, 6])
    with pytest.raises(ValueError, match="max is a function"):
        sf.compile("max*x")


def test_a_malformed_start_fails_only_its_own_job():
    m = sf.compile("a*x + b")
    with pytest.raises(ValueError):
        m.fit(X, Y, p0=np.ones((1, 2, 2)))
    bad, good = sf.Pool(threads=2).fit_many(
        [(m, X, X, np.ones((1, 2, 2))), (m, X, X, [1.0, 1.0])], progress=False
    )
    assert bad.status == "error" and good.status == "converged"


def test_power_of_a_zero_base_has_a_finite_derivative():
    # abs(x - c)**p at x = c: the derivative's limit is 0, not 0 * inf
    m = sf.compile("a*abs(x - c)**p + b")
    x = np.linspace(0, 4, 41)
    assert np.all(np.isfinite(m.jacobian(x, [1.0, 2.0, 0.7, 0.0])))
    r = m.fit(x, m.predict(x, [1.5, 1.05, 0.8, 0.3]), p0=[1.0, 2.0, 1.0, 0.0])
    assert r.status == "converged" and r.loss < 1e-20
    np.testing.assert_allclose(r.params, [1.5, 1.05, 0.8, 0.3], rtol=1e-8)


def test_quotient_by_an_infinite_power_has_a_finite_derivative():
    # 1/(abs(x - c)**p + 1) with p < 0 at x = c: the quotient is 0, and so is f * db
    m = sf.compile("a/(abs(x - c)**p + 1) + b")
    x = np.linspace(0, 4, 41)
    assert np.all(np.isfinite(m.jacobian(x, [1.0, 2.0, -0.5, 0.0])))
    y = m.predict(x, [1.5, 1.05, -0.8, 0.3])
    r = m.fit(x, y, p0=[1.0, 2.0, -0.5, 0.0])
    assert r.status == "converged" and r.loss < 1e-20
    # a/(u**-p + 1) = a - a/(u**p + 1), so (-a, c, -p, a + b) fits as well: compare the curve
    np.testing.assert_allclose(m.predict(x, r.params), y, atol=1e-12)


def test_large_exponential_mixture_with_offset_fits_to_rounding():
    # A non-orthogonal basis in the low-rank path once ended this at 1e-5, "converged".
    k = 150
    rng = np.random.default_rng([77, 1, k, len("expoff")])
    a = rng.uniform(0.3, 3.0, k)
    x = np.linspace(0, 1.3, 10 * k)
    b = np.exp(rng.uniform(np.log(0.15), np.log(9.0), k))
    start = np.r_[a, b * np.exp(0.2 * rng.standard_normal(k)), 0.0]
    terms = [f"a{i}*(1.0*exp(-b{i}*x))" for i in range(k)]
    while len(terms) > 1:  # a balanced sum keeps the expression shallow
        terms = [f"({'+'.join(terms[i : i + 2])})" for i in range(0, len(terms), 2)]
    params = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)] + ["d"]
    model = sf.compile(terms[0] + "+d", variables=["x"], params=params)
    result = model.fit(x, np.exp(-np.outer(x, b)) @ a + 0.7, p0=start, budget_ms=None, max_nfev=200)
    assert result.loss < 1e-20


def test_large_mixture_started_from_a_few_distinct_rates_does_not_fail():
    # The plain SVD of its Jacobian once gave up here: "factorisation failed".
    k = 128
    rng = np.random.default_rng(1)
    x = np.linspace(0, 4, 800)
    a, b = rng.uniform(0.5, 2, 12), rng.uniform(0.1, 8, 12)
    terms = [f"a{i}*exp(-b{i}*x)" for i in range(k)]
    while len(terms) > 1:
        terms = [f"({'+'.join(terms[i : i + 2])})" for i in range(0, len(terms), 2)]
    params = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)]
    model = sf.compile(terms[0], variables=["x"], params=params)
    start = np.r_[np.ones(k), np.linspace(0.2, 6, 10)[np.arange(k) % 10]]
    result = model.fit(x, np.exp(-np.outer(x, b)) @ a, p0=start, budget_ms=None, max_nfev=200)
    assert result.status != "failure"
    assert result.loss < 1e-18


def test_history_ends_at_the_returned_loss_when_a_new_bend_start_is_dropped():
    m = sf.compile("a*abs(x-b)+abs(u)*x", variables=["x"], params=["a", "b", "u"])
    x = np.linspace(0, 5, 40)
    g = np.random.default_rng(476)
    y = m.predict(x, g.uniform(-3, 6, 3)) + g.choice([0, 0.02, 0.3]) * g.standard_normal(40)
    p0 = g.uniform(-8, 8, 3)
    r = m.fit_with_history(x, y, p0=p0, max_iterations=int(g.integers(3, 30)), budget_ms=1000)
    assert r.history_loss[-1] == r.loss


def test_one_column_input_forms_fit_alike():
    """A float64 column takes a shorter path through `_args`; every form must match a list."""
    model = sf.compile("a*exp(-b*x) + c")
    x = np.linspace(0, 2, 30)
    y = 2 * np.exp(-x) + 0.3
    want = model.fit(list(x), list(y), budget_ms=None, max_iterations=50).params
    for form in (x, x[None, :], np.repeat(x, 2)[::2], x.astype(">f8")):
        assert np.array_equal(model.fit(form, y, budget_ms=None, max_iterations=50).params, want)
    with pytest.raises(ValueError, match=r"x\['x'\] must be 1-D with 30 values"):
        model.fit(x[:-1], y)


@pytest.mark.parametrize(
    "expr, names, x, truth, p0",
    [
        ("v*x^n/(k^n + x^n)", "v k n", (0.3, 8, 60), [10, 2.5, 2], [4.1, 11.0, 12.5]),
        (
            "a/cosh((x - c)/w)^2 + b",
            "a c w b",
            (-8, 8, 80),
            [3, -2, 1.2, 0.5],
            [12.9, -9.4, 5.7, 0.4],
        ),
        ("a*tanh(k*(x - c)) + b", "a k c b", (-5, 5, 60), [2, 3, 1, 1], [7.7, 10.7, 4.0, 0.3]),
    ],
)
def test_a_fit_that_leaps_into_a_flat_region_is_run_again(expr, names, x, truth, p0):
    m = sf.compile(expr, variables=["x"], params=names.split())
    x = np.linspace(*x)
    r = m.fit(x, m.predict(x, np.array(truth, float)), p0=p0, budget_ms=1000)
    assert r.converged and r.loss < 1e-20


def test_a_right_fit_far_from_its_start_is_not_run_again():
    m = sf.compile("a*exp(-b*x) + c")
    x = np.linspace(0, 5, 100)
    y = 500 * np.exp(-0.8 * x) + 2 + np.random.default_rng(0).normal(0, 0.05, x.size)
    r = m.fit(x, y, p0=[1, 1, 1], budget_ms=1000)
    again = m.fit(x, y, p0=r.params, budget_ms=1000)
    assert r.converged and r.nfev < 30 and r.loss == pytest.approx(again.loss)


def test_uneven_weights_and_an_offset_do_not_hide_a_leap():
    m = sf.compile("a*exp(-((x - c)/w)^4) + b", variables=["x"], params=["a", "c", "w", "b"])
    x = np.linspace(0, 10, 60)
    y = 4 * np.exp(-(((x - 6) / 1.2) ** 4)) + 101
    weights = np.linspace(0.5, 1.5, 60)
    r = m.fit(x, y, p0=[1, 1.4, 7, 2.1], weights=weights, budget_ms=1000)
    assert r.converged and r.loss < 1e-20


def test_a_new_run_that_does_not_converge_is_dropped():
    m = sf.compile("a*(x+s)^p+b", variables=["x"], params=["a", "s", "p", "b"])
    x = np.linspace(0.2, 10, 80)
    g = np.random.default_rng(3)
    y = m.predict(x, np.array([2, 1, 1.7, 3.0]))
    y = y + 0.2 * np.std(y) * g.standard_normal(80)
    weights = 1 / (0.05 * np.abs(y) + 0.05 * np.std(y))
    r = m.fit(x, y, p0=np.ones(4), weights=weights, budget_ms=1000)
    assert r.converged and r.nfev < 2100
