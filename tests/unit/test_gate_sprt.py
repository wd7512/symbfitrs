"""Gate v2 sequential test: designed error rates hold in simulation (PLAN_0_3_0.md §6.5)."""

import math

import pytest

from bench.gate import sprt

DESIGN = sprt.Design(alpha=0.05, beta=0.05, sigma_floor=0.005, min_passes=4, max_passes=60)
TRIALS = 3000
SLACK = 3 * math.sqrt(0.05 * 0.95 / TRIALS)  # three Monte Carlo standard errors


def test_bounds_match_alpha_and_beta():
    assert DESIGN.upper == pytest.approx(2.944, abs=1e-3)
    assert DESIGN.lower == pytest.approx(-2.944, abs=1e-3)


@pytest.mark.parametrize(
    "hyp", [sprt.Hypotheses.non_regression(0.01), sprt.Hypotheses.gainer(0.01)]
)
@pytest.mark.parametrize("sigma", [0.003, 0.005])
def test_error_rates_hold_when_the_floor_covers_the_noise(hyp, sigma):
    """With sigma at or below the floor, false passes and false fails stay within design."""
    at_h0 = sprt.simulate(hyp.mu0, sigma, hyp, DESIGN, TRIALS, seed=1)
    at_h1 = sprt.simulate(hyp.mu1, sigma, hyp, DESIGN, TRIALS, seed=2)
    assert at_h0["pass"] <= DESIGN.alpha + SLACK
    assert at_h1["fail"] + at_h1["capped"] <= DESIGN.beta + SLACK


def test_no_decision_before_min_passes_and_capped_at_max():
    hyp = sprt.Hypotheses.non_regression(0.01)
    assert sprt.state([0.05, 0.05, 0.05], hyp, DESIGN)[0] == "continue"
    assert sprt.state([0.05] * 4, hyp, DESIGN)[0] == "pass"
    assert sprt.state([-0.05] * 4, hyp, DESIGN)[0] == "fail"
    midpoint = (hyp.mu0 + hyp.mu1) / 2
    assert sprt.state([midpoint] * DESIGN.max_passes, hyp, DESIGN)[0] == "capped"


def test_llr_uses_the_variance_floor():
    hyp = sprt.Hypotheses.gainer(0.01)
    xs = [0.01] * 4  # zero sample variance
    expected = hyp.mu1 / DESIGN.sigma_floor**2 * sum(x - hyp.mu1 / 2 for x in xs)
    assert sprt.llr(xs, hyp, DESIGN) == pytest.approx(expected)
