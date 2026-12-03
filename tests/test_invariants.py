"""Layer 1 deterministic sanity and numerical invariants on fixed seeds.

Runs fast on every PR without timing-sensitive assertions.
Note: ``Model.diagnose`` is not yet implemented in ``symbfitrs``; add its
deterministic checks here once it lands on the public API.
"""

from __future__ import annotations

import numpy as np
import pytest

import symbfitrs as sf


@pytest.mark.parametrize(
    "expr,theta,x",
    [
        ("a*exp(-b*x) + c", [2.0, 0.7, 0.3], np.linspace(0.0, 5.0, 60)),
        ("a*sin(w*x) + c", [1.5, 2.2, -0.4], np.linspace(0.0, 4.0, 80)),
        ("L/(1 + exp(-k*(x - x0))) + c", [4.0, 1.5, 2.5, 0.2], np.linspace(0.0, 6.0, 60)),
    ],
)
def test_model_fit_finite_shapes_and_monotonic_history(expr, theta, x):
    m = sf.compile(expr)
    y = m.predict(x, theta)
    p = len(m.params)
    p0 = np.asarray(theta, dtype=float) + 0.15

    r = m.fit(x, y, p0=p0, trace=True, budget_ms=100.0)
    assert np.isfinite(r.loss)
    assert r.params.shape == (p,)
    assert np.all(np.isfinite(r.params))
    assert r.n_nonfinite == 0
    assert r.trace is not None and r.trace.shape == (r.steps + 1, p)
    assert np.all(np.isfinite(r.trace))
    assert r.history_loss.size > 0
    assert np.all(np.isfinite(r.history_loss))
    assert np.all(np.diff(r.history_loss) < 0)

    # Multi-start invariants
    starts = np.vstack([p0, p0 + 0.2, p0 - 0.1])
    rm = m.fit(x, y, p0=starts, budget_ms=150.0)
    assert rm.start_losses.shape == (3,)
    assert rm.start_params.shape == (3, p)
    assert np.isfinite(rm.loss) and rm.params.shape == (p,)


def test_pool_fit_many_matches_single_thread_and_preserves_shapes():
    rng = np.random.default_rng(12345)
    m = sf.compile("a*exp(-b*x) + c")
    x = np.linspace(0.0, 4.0, 50)
    jobs = []
    for _ in range(20):
        th = np.array([2.0, 0.8, 0.5]) + 0.2 * rng.standard_normal(3)
        y = m.predict(x, th) + 0.02 * rng.standard_normal(x.size)
        jobs.append((m, x, y, [1.5, 1.0, 0.2]))

    res1 = sf.Pool(threads=1).fit_many(jobs, budget_ms=50.0, progress=False)
    res4 = sf.Pool(threads=4).fit_many(jobs, budget_ms=50.0, progress=False)
    assert len(res1) == len(res4) == len(jobs)

    for r1, r4 in zip(res1, res4, strict=True):
        assert r1.params.shape == (3,) and r4.params.shape == (3,)
        assert np.isfinite(r1.loss) and np.isfinite(r4.loss)
        assert np.all(np.isfinite(r1.params)) and np.all(np.isfinite(r4.params))
        np.testing.assert_allclose(r1.loss, r4.loss, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("init", ["independent", "pooled"])
def test_empirical_bayes_numerical_invariants_fixed_seed(init):
    rng = np.random.default_rng(77)
    m = sf.compile("a*exp(-k*x) + c")
    x = np.linspace(0.0, 4.0, 10)
    mu = np.array([2.0, 0.8, 0.5])
    sd = np.array([0.4, 0.2, 0.15])
    truth = mu + sd * rng.standard_normal((80, 3))
    curves = [(x, m.predict(x, t) + 0.2 * rng.standard_normal(x.size)) for t in truth]

    eb = sf.empirical_bayes(m, curves, p0=[1.0, 1.0, 0.0], budget_ms=25.0, max_iter=30, init=init)
    p = len(m.params)
    assert eb.mean.shape == (p,) and np.all(np.isfinite(eb.mean))
    assert eb.cov.shape == (p, p) and np.all(np.isfinite(eb.cov))
    np.testing.assert_allclose(eb.cov, eb.cov.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(eb.cov) > 0)
    assert eb.posterior_cov.shape == (len(curves), p, p)
    assert np.all(np.isfinite(eb.posterior_cov))
    assert eb.sigma.shape == (len(curves),) and np.all(eb.sigma > 0)
    assert eb.used.sum() >= 2
    assert eb.params.shape == (len(curves), p)
    assert np.all(np.isfinite(eb.params))
    rmse_eb = np.sqrt(np.mean((eb.params - truth) ** 2))
    rmse_ind = np.sqrt(np.mean((np.array([f.params for f in eb.independent]) - truth) ** 2))
    assert rmse_eb < rmse_ind
