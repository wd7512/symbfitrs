"""Each stopping criterion can be driven and reported on its own."""

import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import symbfitrs as sf

X = np.linspace(0, 5, 50)
Y = 2.0 * np.exp(-0.7 * X) + 0.3
MODEL = sf.compile("a*exp(-b*x) + c")
P0 = [1.0, 1.0, 0.0]


def test_gtol_stops_before_any_step():
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, gtol=2.0, ftol=1e-300, xtol=1e-300)
    assert r.status == "converged" and r.converged and r.success
    assert r.reason == "gtol" and r.steps == 0


def test_xtol_stops_before_the_trial_step_is_taken():
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, xtol=1e6, ftol=1e-300, gtol=1e-300)
    assert r.status == "converged" and r.reason == "xtol" and r.steps == 0


def test_ftol_stops_after_one_improving_step():
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, ftol=2.0, xtol=1e-300, gtol=1e-300)
    assert r.status == "converged" and r.reason == "ftol" and r.steps == 1


def test_exact_fit_and_linear_solve_report_their_reasons():
    exact = sf.compile("exp(a*x)").fit(X, np.ones_like(X), p0=[0.0], budget_ms=100)
    assert exact.status == "converged" and exact.reason == "exact" and exact.steps == 0
    linear = sf.compile("a*x + b").fit(X, 2.0 * X + 1.0, budget_ms=100)
    assert linear.status == "converged" and linear.reason == "linear"


def test_omitted_tolerances_match_the_documented_defaults():
    plain = MODEL.fit(X, Y, p0=P0, budget_ms=100)
    explicit = MODEL.fit(X, Y, p0=P0, budget_ms=100, ftol=1e-12, xtol=1e-12, gtol=1e-15)
    assert plain.status == "converged" and plain.reason in ("ftol", "xtol", "gtol", "exact")
    assert (explicit.status, explicit.reason, explicit.steps, explicit.nfev) == (
        plain.status,
        plain.reason,
        plain.steps,
        plain.nfev,
    )
    np.testing.assert_array_equal(explicit.params, plain.params)


@pytest.mark.parametrize(
    "kw",
    [{"ftol": -1.0}, {"xtol": float("nan")}, {"gtol": float("inf")}, {"ftol": float("-inf")}],
)
def test_invalid_tolerances_are_rejected(kw):
    name = next(iter(kw))
    with pytest.raises(ValueError, match=name):
        MODEL.fit(X, Y, budget_ms=100, **kw)


def test_a_bound_held_parameter_is_excluded_from_the_gtol_cosine():
    # b is clamped to its upper bound at the start, and the unconstrained optimum
    # (b = 0.7) lies beyond it: with b held, the free set is empty, the cosine is 0
    # and the fit converges on gtol without a step, gradient on b notwithstanding.
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, bounds={"b": (None, 0.5)})
    assert r.status == "converged" and r.reason == "gtol" and r.steps == 0
    assert abs(r.params[1] - 0.5) < 1e-12


def test_reason_is_empty_when_the_fit_did_not_converge():
    r = sf.compile("exp(a*x)").fit([1.0, 2.0], [1.0, 1.0], p0=[1000.0], budget_ms=100)
    assert r.status == "failure" and r.reason == "" and r.message


def test_pooled_tolerances_apply_to_every_job():
    jobs = [("a*exp(-b*x) + c", X, Y), ("a*exp(-b*x) + c", X, Y)]
    pool = sf.Pool(threads=2)
    gtol = pool.fit_many(jobs, budget_ms=100, progress=False, gtol=2.0, ftol=1e-300, xtol=1e-300)
    assert [(r.status, r.reason, r.steps) for r in gtol] == [("converged", "gtol", 0)] * 2
    ftol = pool.fit_many(jobs, budget_ms=100, progress=False, ftol=2.0, xtol=1e-300, gtol=1e-300)
    assert [(r.status, r.reason) for r in ftol] == [("converged", "ftol")] * 2


def test_a_pooled_invalid_tolerance_errors_each_job():
    r = sf.Pool(threads=2).fit_many(
        [("a*exp(-b*x) + c", X, Y)], budget_ms=100, progress=False, ftol=-1.0
    )
    assert r[0].status == "error" and r[0].reason == "" and "ftol" in r[0].message


def test_fit_with_history_accepts_tolerances():
    r = MODEL.fit_with_history(X, Y, p0=P0, budget_ms=100, ftol=2.0, xtol=1e-300, gtol=1e-300)
    assert r.status == "converged" and r.reason == "ftol" and r.steps == 1
    assert len(r.history_loss) == 2


def test_result_sets_every_dataclass_field():
    raw = (["a"], [1.5], 0.25, "converged", "", "ftol", (3, 0.1, 2, 0, None))
    built = sf._result(raw)
    expected = sf.FitResult(
        ("a",), np.asarray([1.5]), 0.25, "converged", "", 3, 0.1, 2, 0, None, "ftol"
    )
    assert set(vars(built)) == {f.name for f in dataclasses.fields(sf.FitResult)}
    assert repr(built) == repr(expected) and built.reason == "ftol" and built["a"] == 1.5


@pytest.mark.parametrize(
    "expr",
    ["c*u+(w+f*w)*e", "p5*(p2*(p0*u+p1*v) + p4*(p3*w+w))"],
)
def test_loss_is_the_models_own_when_parts_cancel(expr):
    u, v, w, y = np.random.default_rng(0).standard_normal((4, 20))
    x = np.array([u, v, w])
    params = [f"p{i}" for i in range(6)] if "p0" in expr else None
    model = sf.compile(expr, variables=["u", "v", "w"], params=params)
    result = model.fit(x, y)
    assert result.loss == pytest.approx(np.mean((model.predict(x, result.params) - y) ** 2))


def test_loss_is_the_models_own_under_large_weights():
    x = np.array([np.linspace(-1.5, 2.0, 20), np.cos(1.7 * np.arange(20))])
    model = sf.compile("(w/(1+a^2)+(b+a))*a", variables=["u", "w"])
    y, weights = model.predict(x, [-1.5, 1.9]), np.full(20, 1e16)
    result = model.fit(x, y, p0=[1.0, 1.0], weights=weights)
    miss = (model.predict(x, result.params) - y) * weights
    assert result.loss == pytest.approx(np.mean(miss**2))


def test_a_right_fit_with_a_huge_parameter_keeps_its_status():
    u, _, w, y = np.random.default_rng(0).standard_normal((4, 30))
    model = sf.compile("(w/(1+u^2)-a/(1+u^2))*(c+exp(a))", variables=["u", "w"])
    assert model.fit(np.array([u, w]), (y + 100) * 1e-6).status == "converged"


def test_loose_ftol_still_tries_the_step():
    """A prediction below a loose `ftol` alone ended this fit 100 times worse."""
    model = sf.compile(
        "a*exp(-((x-b)/c)^2)+d*exp(-((x-e)/f)^2)", variables=["x"], params=list("abcdef")
    )
    rng = np.random.default_rng(112)
    x = np.linspace(0, 10, 20)
    true = [2, 3, 1, 1.5, 7, 1]
    y = model.predict(x, true) + 0.05 * rng.standard_normal(20)
    start = np.array(true) * rng.uniform(0.5, 1.6, 6)
    bounds = dict.fromkeys("abcdef", (0.05, 20))
    assert model.fit(x, y, p0=start, bounds=bounds, ftol=0.1).loss < 0.01


@pytest.mark.parametrize("height, width", [(1.0, 1.0), (1e-100, 1.0), (1.0, 1e8), (1e-100, 1e8)])
def test_zeroed_peak_tails_keep_tiny_and_badly_scaled_answers(height, width):
    """36 parameters, so tails that underflow are zeroed; tiny y and wide x must not be."""
    x = np.linspace(0, 10 * width, 400)
    peaks = " + ".join(f"a{i}*exp(-((x - c{i})/w{i})^2)" for i in range(12))
    names = [f"{kind}{i}" for i in range(12) for kind in "acw"]
    model = sf.compile(peaks, variables=["x"], params=names)
    truth, start = (
        np.array(
            [
                v
                for i in range(12)
                for v in (scale * height, (i + 0.5 + shift) * width / 1.2, wide * width)
            ]
        )
        for scale, shift, wide in ((2.0, 0.0, 0.12), (1.5, 0.03, 0.15))
    )
    result = model.fit(x, model.predict(x, truth), p0=start)
    assert result.success
    np.testing.assert_allclose(result.params, truth, rtol=1e-6)


def test_a_noisy_fit_keeps_its_last_step():
    """Issue 414: stopping without the step that promises nothing left the parameters off."""
    x = np.linspace(0.0, 5.0, 40)
    y = 1.3 * (x + 1) ** 0.7 + 0.5 + 0.2 * np.sin(7.3 * np.arange(40) ** 2 + 1.0)
    model = sf.compile("a*(x+1)^b + c", ["x"], ["a", "b", "c"])
    result = model.fit(x, np.round(y, 6), p0=[1.625, 0.525, 0.625], budget_ms=1000)
    # The least-squares optimum, from SciPy.
    assert result.params == pytest.approx(
        [1.0178643299310663, 0.7958156411054675, 0.8354861052128043], rel=5e-7
    )


def test_a_last_step_is_not_taken_past_the_edge_of_a_root():
    x = np.linspace(0.1, 2, 30)
    model = sf.compile("sqrt(c)*cos(x) + a*exp(-d*x)", ["x"], ["c", "a", "d"])
    basis = np.linalg.qr(np.stack([np.cos(x), np.exp(-x), x * np.exp(-x)], axis=1))[0]
    random = np.random.default_rng(2716)
    edge = random.choice([0, 1, -1]) * 10.0 ** random.uniform(-9, -3)
    a = random.uniform(0.3, 1.5)
    noise = 10.0 ** random.uniform(-2, 0) * random.standard_normal(len(x))
    y = edge * np.cos(x) + a * np.exp(-x) + noise - basis @ (basis.T @ noise)
    fit = model.fit(x, y, p0=[2.0319914611110152e-07, 0.2854798982363398, 0.9783830261465573])
    assert np.isfinite(model.predict(x, fit.params)).all()


def test_a_last_step_does_not_give_zero_a_negative_power():
    x = np.r_[0.0, np.linspace(0.1, 2, 29)]
    positive = (x > 0).astype(float)
    log_x = np.log(np.where(x > 0, x, 1.0))
    model = sf.compile("a*x^b", ["x"], ["a", "b"])
    random = np.random.default_rng(10)
    flat = random.choice([0, 1, -1]) * 10.0 ** random.uniform(-9, -3)
    a = random.uniform(0.3, 1.5)
    random.uniform(-1, 1)
    noise = 10.0 ** random.uniform(-2, 0) * random.standard_normal(len(x))
    basis = np.linalg.qr(np.stack([positive, log_x * positive], axis=1))[0]
    y = a * positive * (1 + flat * log_x) + noise - basis @ (basis.T @ noise)
    start = [a * random.uniform(0.8, 1.2)]
    random.uniform(0.8, 1.2)
    start.append(10.0 ** random.uniform(-8, 0))
    fit = model.fit(x, y, p0=start)
    assert np.isfinite(model.predict(x, fit.params)).all()


def test_a_dense_fit_runs_when_memory_allows_and_says_so_when_not():
    """Issue 427: 200 parameters on 100,000 points, which a step limit keeps from the sparse
    solve. Under a limit on the process's memory the fit either runs or says why, and no longer
    ends the process."""
    resource = pytest.importorskip("resource")
    status = Path("/proc/self/status")
    if not status.exists():
        pytest.skip("needs /proc to set the limit")
    expr = " + ".join(f"h{i}*exp(-((x - {i}.5)/w{i})^2)" for i in range(100))
    names = [f"{kind}{i}" for i in range(100) for kind in "hw"]
    model = sf.compile(expr, variables=["x"], params=names)
    x = np.linspace(0.0, 100.0, 100_000)
    before = resource.getrlimit(resource.RLIMIT_AS)
    results = []
    try:
        for spare in (100 << 20, 2 << 30):
            used = int(status.read_text().split("VmSize:")[1].split()[0]) * 1024
            resource.setrlimit(resource.RLIMIT_AS, (used + spare, before[1]))
            results.append(
                model.fit(x, np.ones_like(x), step_limit=1.0, budget_ms=60_000, max_nfev=2)
            )
    finally:
        resource.setrlimit(resource.RLIMIT_AS, before)
    short, enough = results
    assert short.status == "failure"
    assert short.message.startswith("not enough memory")
    assert enough.status == "max_nfev"


TANH_OUT_OF_MEMORY = """
import resource
import numpy as np
import symbfitrs as sf

names = [f"w{i}" for i in range(59)] + ["s"]
inputs = [f"x{i}" for i in range(59)]
expr = "s*tanh(" + " + ".join(f"w{i}*x{i}" for i in range(59)) + ")"
model = sf.compile(expr, variables=inputs, params=names)
x = list(np.ones((59, 300_000)))
with open("/proc/self/status") as status:
    used = int(status.read().split("VmSize:")[1].split()[0]) * 1024
resource.setrlimit(resource.RLIMIT_AS, (used + (600 << 20), resource.RLIM_INFINITY))
result = model.fit(x, x[0], budget_ms=60_000, max_nfev=2)
print(result.status, result.message)
"""


def test_an_estimator_out_of_memory_fails_the_fit_not_the_process():
    """Issue 427: the tanh start runs before the solver and reports the same way. It needs a
    fresh process, where the memory left is what the limit says."""
    pytest.importorskip("resource")
    if not Path("/proc/self/status").exists():
        pytest.skip("needs /proc to set the limit")
    run = subprocess.run(
        [sys.executable, "-c", TANH_OUT_OF_MEMORY], capture_output=True, text=True, timeout=300
    )
    assert run.stdout.startswith("failure not enough memory"), run.stderr
