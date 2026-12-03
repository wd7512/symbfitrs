"""The installed package: compile, fit and Pool.fit_many."""

from pathlib import Path

import numpy as np
import pytest
from scipy.special import erfc

import symbfitrs as sf
from bench.suites import nist

NIST = Path(__file__).resolve().parents[1] / "data" / "external" / "nist"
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


def test_deadline_returns_best_so_far():
    m = sf.compile(" + ".join(f"a{k}*exp(-b{k}*x)" for k in range(12)))
    r = m.fit(X, Y, p0=np.linspace(0.1, 3, 24), budget_ms=0.01)
    assert r.status == "deadline" and r.params.shape == (24,)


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


@pytest.mark.parametrize("bounds", [None, {"a": (0, None)}])
def test_fit_many_isolates_malformed_jobs(bounds):
    model = sf.compile("a*x")
    valid = (model, X, 2 * X)
    jobs = [valid, (model, X), (*valid, None, None, None), ([], X, Y),
            (*valid, [object()]), valid]  # fmt: skip
    results = sf.Pool(2).fit_many(jobs, bounds=bounds, budget_ms=100, progress=False)
    assert len(results) == len(jobs)
    for result in results[1:-1]:
        assert result.status == "error"
    for result in (results[0], results[-1]):
        np.testing.assert_allclose(result.params, [2.0])


def test_fit_many_malformed_job_cannot_trigger_unused_bounds_error():
    x = np.linspace(0, 5, 10)
    jobs = [("k*x", x, 2 * x), ("a*x", x, 2 * x, None, None, None)]  # only job 1 has "a"
    results = sf.Pool(2).fit_many(jobs, bounds={"a": (0, None)}, budget_ms=20, progress=False)
    assert [r.status for r in results] == ["converged", "error"]
    np.testing.assert_allclose(results[0].params, [2.0], rtol=1e-8)


@pytest.mark.parametrize("bad", [("a*x", X), ([], X, Y), ("a*x(", X, Y)])
def test_fit_many_unreadable_model_cannot_trigger_unused_bounds_error(bad):
    jobs = [("k*x", X, 2 * X), bad]  # only the malformed job could have parameter "a"
    results = sf.Pool(2).fit_many(jobs, bounds={"a": (0, None)}, budget_ms=20, progress=False)
    assert [r.status for r in results] == ["converged", "error"]


def test_fit_many_mixed_job_lengths_still_detect_bound_typos():
    m = sf.compile("a*x")
    jobs = [
        (m, X, 2 * X, [1.0]),
        (m, X, 2 * X, [1.0], np.ones_like(X)),
        (m, X, 2 * X, None, None, None),
    ]
    results = sf.Pool(2).fit_many(jobs, bounds={"a": (0, None)}, budget_ms=20, progress=False)
    assert [r.status for r in results] == ["converged", "converged", "error"]
    for r in results[:2]:
        np.testing.assert_allclose(r.params, [2.0], rtol=1e-8)
    with pytest.raises(ValueError, match="no job"):
        sf.Pool(1).fit_many(jobs, bounds={"typo": (0, None)}, progress=False)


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


@pytest.mark.skipif(not NIST.exists(), reason="run python -m bench.fetch (nist)")
def test_nist_certified_rss_from_both_starts():
    for nb in nist.load(NIST):
        m = sf.compile(nb.expr, nb.variables, nb.params)
        x = nb.x if nb.x.ndim == 1 else nb.x.T
        for start in ("start1", "start2"):
            r = m.fit(x, nb.y, p0=nb.starts[start], budget_ms=500)
            rss = r.loss * nb.y.size
            assert rss == pytest.approx(nb.certified_rss, rel=1e-6, abs=1e-20), (nb.name, start)


def test_predict_and_history():
    m = sf.compile("a*exp(-b*x) + c")
    np.testing.assert_allclose(m.predict(X, [2.0, 0.7, 0.3]), Y, rtol=1e-15)
    with pytest.raises(ValueError):
        m.predict(X, [1.0, 2.0])
    r = m.fit(X, Y, budget_ms=50)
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


def test_wrap_boundaries_match_numpy_negative_cut():
    x = np.array([-3 * np.pi, -np.pi, 0.0, np.pi, 3 * np.pi])
    got = sf.compile("a + wrap(x)").predict(x, [0.0])
    np.testing.assert_allclose(got, np.angle(np.exp(1j * x)), rtol=0, atol=1e-14)
    # atan2(sin, cos) puts the cut at -pi: odd negative multiples stay at -pi, not +pi
    assert got[0] < 0 and got[1] < 0 and got[3] > 0 and got[4] > 0
    assert got[1] == pytest.approx(-np.pi, abs=1e-14)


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
        assert (r.status, r.steps, len(r.trace)) == ("max_steps", k, k + 1)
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
        assert got.status == want.status == "max_steps" and got.steps == 4
        np.testing.assert_array_equal(got.trace, want.trace)
    assert sf.Pool(threads=1).fit_many(jobs, progress=False)[0].trace is None


def test_bounds_keep_the_fit_inside_the_box_and_validate_names():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(x, y, p0=[1, 0.2, 0], bounds={"b": (None, 0.5)}, trace=True)  # the true b is 0.7
    assert r["b"] == pytest.approx(0.5) and np.all(r.trace[:, m.params.index("b")] <= 0.5 + 1e-12)
    with pytest.raises(ValueError, match="unknown"):
        m.fit(x, y, bounds={"nope": (0, 1)})
    # bounds that never bind change nothing
    assert (
        m.fit(x, y, p0=[1, 1, 0], bounds={"b": (-1e6, 1e6)}).steps
        == m.fit(x, y, p0=[1, 1, 0]).steps
    )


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


def test_profile_takes_bounds_and_several_starts():
    x, y = _exp_problem()
    m = sf.compile("a*exp(-b*x) + c")
    # bounds on the fixed parameter are dropped; those on free ones apply at every grid point
    prof = m.profile(x, y, fix={"b": [0.6, 0.7]}, bounds={"b": (0, 0.1), "c": (None, 0.2)})
    assert np.all(prof.params[..., m.params.index("c")] <= 0.2 + 1e-12)
    # a 2-D p0 gives every grid point several starts (fixed entries ignored)
    prof = m.profile(x, y, fix={"b": [0.7]}, p0=[[1, 0, 0], [2, 0, 0.3]])
    assert prof.loss[0] < 1e-20


def test_adam_option():
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(X, Y, p0=[1.5, 0.5, 0.0], method="adam", lr=0.01, max_steps=20_000, budget_ms=2000)
    assert r.status in ("max_steps", "converged") and r.steps > 1000
    np.testing.assert_allclose(r.params, [2.0, 0.7, 0.3], atol=5e-3)
    assert r.loss < 1e-10
    r = m.fit(X, Y, method="adam", max_steps=500, bounds={"b": (0.0, 0.6)}, budget_ms=500)
    assert 0.0 <= r["b"] <= 0.6
    many = sf.Pool(threads=2).fit_many(
        [("a*x + b", X, 3 * X + 1)] * 2, method="adam", lr=0.05, max_steps=3000,
        budget_ms=1000, progress=False,
    )  # fmt: skip
    assert all(abs(f["a"] - 3) < 1e-2 for f in many)
    with pytest.raises(ValueError, match="unknown method"):
        m.fit(X, Y, method="sgd")


def test_adam_matches_torch():
    """Step for step, the same trajectory as torch.optim.Adam (float64, default betas/eps)."""
    torch = pytest.importorskip("torch")
    theta0, lr, steps = [1.5, 0.5, 0.0], 0.01, 300
    r = sf.compile("a*exp(-b*x) + c").fit(
        X, Y, p0=theta0, method="adam", lr=lr, max_steps=steps, trace=True, budget_ms=5000
    )
    xt, yt = torch.tensor(X), torch.tensor(Y)
    th = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([th], lr=lr)
    ref = [th.detach().numpy().copy()]
    for _ in range(steps):
        opt.zero_grad()
        ((th[0] * torch.exp(-th[1] * xt) + th[2] - yt) ** 2).mean().backward()
        opt.step()
        ref.append(th.detach().numpy().copy())
    assert r.trace.shape == (steps + 1, 3)
    np.testing.assert_allclose(r.trace, np.array(ref), rtol=1e-12, atol=1e-14)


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


def test_prior_gives_the_map_estimate():
    m = sf.compile("a*x + b")
    x = np.linspace(0, 1, 20)
    y = 3 * x + 1 + np.random.default_rng(0).normal(0, 0.1, x.size)
    w = np.full(x.size, 10.0)  # 1 / sigma
    mean, cov = np.array([2.0, 0.0]), np.array([[0.25, 0.04], [0.04, 0.04]])
    r = m.fit(x, y, weights=w, prior=(mean, cov), budget_ms=100)
    # linear model + Gaussian prior: the MAP estimate is the ridge solution
    a = np.column_stack([x, np.ones_like(x)]) * w[:, None]
    prec = np.linalg.inv(cov)
    exact = np.linalg.solve(a.T @ a + prec, a.T @ (w * y) + prec @ mean)
    np.testing.assert_allclose(r.params, exact, rtol=1e-8)
    tight = m.fit(x, y, weights=w, prior=(mean, np.eye(2) * 1e-12), budget_ms=100)
    np.testing.assert_allclose(tight.params, mean, atol=1e-4)
    for adam in (False, True):  # the prior applies to Adam and to Pool.fit_many too
        kw = {"method": "adam", "lr": 0.01, "max_steps": 20_000} if adam else {}
        res = sf.Pool(threads=2).fit_many(
            [(m, x, y, None, w)], prior=(mean, cov), budget_ms=2000, progress=False, **kw
        )[0]
        np.testing.assert_allclose(res.params, exact, rtol=1e-3 if adam else 1e-8)
    with pytest.raises(ValueError, match="positive definite"):
        m.fit(x, y, prior=(mean, -np.eye(2)))


def test_empirical_bayes_recovers_the_population_and_shrinks():
    rng = np.random.default_rng(1)
    m = sf.compile("a + b*x")
    mu, sd = np.array([1.0, 2.0]), np.array([0.3, 0.2])
    x = np.linspace(0, 3, 8)
    truth = mu + sd * rng.standard_normal((300, 2))
    curves = [(x, m.predict(x, t) + 0.5 * rng.standard_normal(x.size)) for t in truth]
    eb = sf.empirical_bayes(m, curves, max_iter=300)
    assert eb.converged and eb.used.all() and eb.params.shape == (300, 2)
    np.testing.assert_allclose(eb.mean, mu, atol=0.1)
    np.testing.assert_allclose(np.sqrt(np.diag(eb.cov)), sd, rtol=0.25)
    rmse = lambda a: np.sqrt(np.mean((a - truth) ** 2))  # noqa: E731
    independent = np.array([f.params for f in eb.independent])
    assert rmse(eb.params) < 0.85 * rmse(independent)  # shrinkage helps on noisy curves
    np.testing.assert_allclose(np.median(eb.sigma), 0.5, rtol=0.1)
    with pytest.raises(ValueError, match="two curves"):
        sf.empirical_bayes(m, curves[:1])


@pytest.mark.parametrize("max_iter", [0, 1])
@pytest.mark.parametrize("bad_curve", [False, True])
def test_empirical_bayes_posterior_covariance_uses_final_prior(max_iter, bad_curve):
    model = sf.compile("a*x")
    x = np.arange(1.0, 5.0)
    weights = np.full_like(x, 2.0)
    curves = [(x, a * x, weights) for a in (1, 2, 3)]
    # A bad curve should be excluded without interrupting the other fits.
    if bad_curve:
        curves.append((x[:-1], x, weights))
    eb = sf.empirical_bayes(model, curves, max_iter=max_iter, threads=2, budget_ms=100)
    expected = 1 / (np.sum((x * weights) ** 2) + 1 / eb.cov[0, 0])
    np.testing.assert_allclose(eb.posterior_cov[:3, 0, 0], expected)
    if bad_curve:
        assert not eb.used[-1]
        assert np.isnan(eb.posterior_cov[-1]).all()


@pytest.mark.parametrize("max_iter", [0, 1])
def test_empirical_bayes_posterior_is_nan_without_finite_curvature(monkeypatch, max_iter):
    # A finite fit is not enough: its posterior needs a finite Jacobian and factorisation.
    m = sf.compile("a*x")
    x = np.arange(1.0, 5.0)
    curves = [(x, a * x) for a in (1, 2, 3)]
    jacobian = m.jacobian

    def broken_jacobian(x, params):
        j = jacobian(x, params)
        j[0, 0] = np.nan
        return j

    monkeypatch.setattr(m, "jacobian", broken_jacobian)
    eb = sf.empirical_bayes(m, curves, max_iter=max_iter, threads=2, budget_ms=100)
    assert np.isfinite(eb.params).all()
    assert np.isnan(eb.posterior_cov).all()


def test_empirical_bayes_posterior_matches_diagnose():
    rng = np.random.default_rng(4)
    m = sf.compile("a*exp(-b*x)+c")
    x = np.linspace(0, 5, 30)
    w = np.full(x.size, 20.0)
    curves = [
        (
            x,
            (2 + 0.1 * rng.normal()) * np.exp(-(0.7 + 0.02 * rng.normal()) * x)
            + 0.3
            + 0.01 * rng.normal(x.size),
            w,
        )
        for _ in range(4)
    ]
    eb = sf.empirical_bayes(m, curves, max_iter=2, threads=2, budget_ms=200)
    assert eb.used.all()
    for i, (curve, fit) in enumerate(zip(curves, eb.fits, strict=True)):
        d = m.diagnose(curve[0], curve[1], fit, weights=w, prior=(eb.mean, eb.cov))
        np.testing.assert_allclose(eb.posterior_cov[i], d.cov, rtol=1e-8, atol=1e-12)


def test_empirical_bayes_pooled_init():
    rng = np.random.default_rng(2)
    m = sf.compile("a + b*x")
    x = np.linspace(0, 3, 8)
    truth = np.array([1.0, 2.0]) + np.array([0.3, 0.2]) * rng.standard_normal((100, 2))
    curves = [(x, m.predict(x, t) + 0.5 * rng.standard_normal(x.size)) for t in truth]
    eb = sf.empirical_bayes(m, curves, init="pooled", max_iter=300)
    np.testing.assert_allclose(eb.mean, [1.0, 2.0], atol=0.15)
    assert eb.params.shape == (100, 2)
    with pytest.raises(ValueError, match="init"):
        sf.empirical_bayes(m, curves, init="nope")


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


@pytest.mark.parametrize("m,n", [(4, 2), (17, 4), (64, 8), (64, 12), (8, 12)])
@pytest.mark.parametrize("defect", ["none", "duplicate", "zero"])
@pytest.mark.parametrize("repeat", range(2))
@pytest.mark.parametrize("weighted", [False, True])
def test_linear_solve_matches_lstsq_on_tall_wide_and_rank_deficient_designs(
    m, n, defect, repeat, weighted
):
    # 60 cases: tall/wide x full-rank/duplicate/zero column x two draws x weighted/unweighted.
    rng = np.random.default_rng(
        (m, n, ["none", "duplicate", "zero"].index(defect), repeat, int(weighted))
    )
    a = rng.standard_normal((m, n))
    if defect == "duplicate":
        a[:, -1] = a[:, 0]
    elif defect == "zero":
        a[:, n // 2] = 0.0
    y = a @ rng.standard_normal(n) + 0.1 * rng.standard_normal(m)
    w = rng.uniform(0.5, 2.0, m) if weighted else None
    model = sf.compile(" + ".join(f"b{j}*x{j}" for j in range(n)), [f"x{j}" for j in range(n)])
    r = model.fit(a.T, y, weights=w, budget_ms=25)  # x rows are variables, x columns are points
    assert r.status == "converged"
    aw, yw = (a * w[:, None], y * w) if weighted else (a, y)
    want = np.linalg.lstsq(aw, yw, rcond=None)[0]
    np.testing.assert_allclose(r.params, want, rtol=1e-9, atol=1e-12)  # minimum-norm coefficients
    np.testing.assert_allclose(a @ r.params, a @ want, rtol=1e-9, atol=1e-12)  # fitted subspace
    with pytest.raises(ValueError, match="x must give"):
        model.fit(a, y)  # wrong orientation: (m, n) instead of (n, m)
