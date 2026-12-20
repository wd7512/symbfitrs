"""Exercise both sides of the blocked product cutoff with unequal Jacobian widths."""

import numpy as np
import pytest

import symbfitrs as sf


@pytest.mark.parametrize("linear", [63, 64, 65])
def test_dense_projection_recovers_both_parameter_blocks(linear):
    p = linear + 67
    rng = np.random.default_rng(302)
    x = rng.standard_normal((517, p)) / np.sqrt(p)
    truth = rng.uniform(-0.5, 0.5, p)
    y = x[:, :linear] @ truth[:linear] + np.sin(x[:, linear:] @ truth[linear:])

    variables = [f"x{i}" for i in range(p)]
    params = [f"a{i}" for i in range(p)]
    terms = [f"x{i}*a{i}" for i in range(p)]
    expr = "+".join(terms[:linear]) + "+sin(" + "+".join(terms[linear:]) + ")"
    model = sf.compile(expr, variables=variables, params=params)
    result = model.fit(list(x.T), y, p0=np.zeros(p), budget_ms=2000)
    np.testing.assert_allclose(result.params, truth, atol=1e-9, rtol=0)
