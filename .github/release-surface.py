"""Smoke the required v0.2.0 Python surface in the installed candidate wheel."""

import numpy as np

import symbfitrs as sf

x = np.linspace(0.0, 3.0, 60)
params = [2.0, 0.7, 0.3]
y = 2.0 * np.exp(-0.7 * x) + 0.3
m = sf.compile("a*exp(-b*x) + c")
r = m.fit_with_history(x, y, budget_ms=100.0)
assert r.converged == (r.status == "converged")
assert r.history_loss[-1] == r.loss and r.history_ms[-1] <= r.time_ms
assert r.steps >= 0 and r.loss < 1e-20
np.testing.assert_allclose(m.predict(x, params), y)
assert m.jacobian(x, params).shape == (x.size, len(params))
(batch,) = sf.Pool(threads=2).fit_many(
    [(m, x, y)], budget_ms=100.0, progress=False, record_history=True
)
assert batch.loss < 1e-20 and batch.history_loss[-1] == batch.loss
for expr in ("atan2(a*x,b)", "a*wrap(x)", "a*step(x)", "expwerfc(a*x,b)"):
    assert sf.compile(expr).params
