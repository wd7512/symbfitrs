"""Multi-start fitting (#183): budgets, failures, the winning start and its own limits."""

import numpy as np
import pytest

import symbfitrs as sf

X = np.linspace(0, 5, 60)
Y = 2.0 * np.exp(-0.7 * X) + 0.3
SIN_X = np.arange(200) * 0.05
SIN_Y = 1.5 * np.sin(3.0 * SIN_X)
STARTS = [[1.0, 1.0, 0.0], [0.5, 0.5, 0.1], [3.0, 2.0, 1.0]]


def _exp():
    return sf.compile("a*exp(-b*x) + c")


def test_a_spent_budget_reports_a_deadline_and_keeps_every_start():
    r = _exp().fit(X, Y, p0=STARTS, budget_ms=0.0)
    assert r.status == "deadline" and np.isnan(r.loss)  # nothing was evaluated
    assert (r.nfev, r.steps) == (0, 0)
    assert r.start_losses.shape == (3,) and np.all(np.isnan(r.start_losses))
    assert r.start_params.shape == (3, 3)  # every start still ran and was reported


def test_work_limits_skip_the_staged_estimator_for_every_start():
    # A recognised peak shape (see test_budgets): the staged estimator would move each start
    # before any counted evaluation, so a zero work budget must return every start unchanged.
    x = 0.01 + 0.99 * np.arange(128) / 127.0
    y = 2.0 / (1.0 + (-0.5 + x) ** 2 / 0.01) + 0.3
    m = sf.compile("a/(1 + (-b + x)**2/c**2) + d")
    starts = [[9.0, 9.0, 9.0, 9.0], [8.0, 7.0, 6.0, 5.0]]
    for limit in ({"max_nfev": 0}, {"max_steps": 0}):
        r = m.fit(x, y, p0=starts, budget_ms=None, **limit)
        assert r.steps == 0 and r.nfev == (0 if "max_nfev" in limit else 2)
        np.testing.assert_array_equal(r.start_params[:, 1:3], [[9.0, 9.0], [7.0, 6.0]])


def test_an_empty_start_array_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        _exp().fit(X, Y, p0=np.empty((0, 3)))


def test_every_start_failing_is_one_failure_reporting_each_start():
    m = sf.compile("exp(a*x)")  # each start overflows before any progress
    r = m.fit(X, np.zeros_like(X), p0=[[100.0], [200.0], [300.0]])
    assert r.status == "failure" and "non-finite initial residual" in r.message
    assert r.nfev == 3 and np.all(np.isnan(r.start_losses))  # one evaluation per start
    np.testing.assert_array_equal(r.start_params, [[100.0], [200.0], [300.0]])


def test_a_later_start_can_win_and_the_result_is_theirs():
    m = sf.compile("a*sin(c*x)")
    r = m.fit(SIN_X, SIN_Y, p0=[[1.0, 0.5], [1.0, 2.9]], budget_ms=300)
    assert r.start_losses[1] == r.loss and r.start_losses[0] > 1e-3
    np.testing.assert_allclose(r.params, [1.5, 3.0], rtol=1e-8)
    assert r.nfev > 0 and r.steps > 0


def test_max_steps_caps_every_start_and_is_the_max_iterations_cap():
    m = _exp()
    uncapped = m.fit(X, Y, p0=STARTS, budget_ms=200)  # converges well inside the budget
    assert uncapped.steps > 3
    capped = m.fit(X, Y, p0=STARTS, budget_ms=None, max_steps=3, trace=True)
    assert (capped.status, capped.steps, len(capped.trace)) == ("max_iterations", 3, 4)
    same = m.fit(X, Y, p0=STARTS, budget_ms=None, max_iterations=3)
    assert (same.status, same.steps, same.nfev) == (capped.status, capped.steps, capped.nfev)
    # the cap is per start: three starts each take their own steps, not a shared three
    assert capped.nfev == sum(
        m.fit(X, Y, p0=start, budget_ms=None, max_steps=3).nfev for start in STARTS
    )


def test_nfev_is_summed_while_steps_and_trace_are_the_winning_starts():
    m = _exp()
    r = m.fit(X, Y, p0=STARTS, budget_ms=None, max_steps=0, trace=True)
    assert (r.status, r.steps, len(r.trace)) == ("max_iterations", 0, 1)
    assert r.nfev == len(STARTS)  # one evaluation per start, not one for the batch
    winner = int(np.argmin(r.start_losses))
    one = m.fit(X, Y, p0=STARTS[winner], budget_ms=None, max_steps=0, trace=True)
    np.testing.assert_array_equal(r.trace, one.trace)
    np.testing.assert_array_equal(r.params, one.params)


def test_history_belongs_to_the_winning_start_and_nfev_to_all_of_them():
    m = sf.compile("a*sin(c*x)")
    starts = [[1.0, 0.5], [1.0, 2.9], [1.0, 9.0]]
    r = m.fit_with_history(SIN_X, SIN_Y, p0=starts, budget_ms=None, max_iterations=6)
    winner = int(np.argmin(r.start_losses))
    one = m.fit_with_history(SIN_X, SIN_Y, p0=starts[winner], budget_ms=None, max_iterations=6)
    assert (r.status, r.steps) == (one.status, one.steps)
    np.testing.assert_array_equal(r.history_loss, one.history_loss)
    np.testing.assert_array_equal(r.params, one.params)
    assert r.history_ms.shape == r.history_loss.shape
    assert r.history_ms[-1] <= r.time_ms  # local to that start, not to the whole call
    assert r.nfev > one.nfev  # the evaluations of all three starts


def test_multi_start_runs_under_transforms_and_a_step_limit():
    m = _exp()
    r = m.fit(X, Y, p0=STARTS, transforms={"b": "log"}, step_limit=0.05, budget_ms=100)
    assert r.status in ("converged", "stalled")
    assert r.loss == min(r.start_losses) and np.all(r.start_params[:, 1] > 0)
    # a start outside the transform's domain fails the fit before anything runs
    with pytest.raises(ValueError, match="outside a transformed parameter's domain"):
        m.fit(X, Y, p0=[STARTS[0], [1.0, -1.0, 0.0]], transforms={"b": "log"})
    # the trace stays physical with the cap and the step limit in play
    t = m.fit(X, Y, p0=STARTS, transforms={"b": "log"}, step_limit=0.05, max_steps=4, trace=True)
    assert (t.status, t.steps, len(t.trace)) == ("max_iterations", 4, 5)
    assert np.all(t.trace[:, 1] > 0)
    np.testing.assert_array_equal(t.trace[-1], t.params)


def test_start_lengths_are_validated():
    with pytest.raises(ValueError, match="p0 has 2 values, the model has 3 parameters"):
        _exp().fit(X, Y, p0=np.ones((2, 2)))


def test_an_error_result_reports_one_empty_start():
    (r,) = sf.Pool(threads=1).fit_many([("a*", X, Y)], variables=["x"], progress=False)
    assert r.status == "error"
    assert r.start_params.shape == (1, 0) and r.start_losses.shape == (1,)
