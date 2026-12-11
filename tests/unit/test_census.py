"""The non-finite-Jacobian census: row building, the abort split and the summary counts."""

from types import SimpleNamespace

from bench import census


def _case(**extra):
    return {
        "id": "c",
        "p0": [1.0, 1.0],
        "target_loss": 1e-16,
        "truth": None,
        "param_tol": 1e-5,
        "equivalent_truth": [],
        "minimum_norm": None,
    } | extra


def _result(**extra):
    defaults = {
        "status": "failure",
        "message": "non-finite Jacobian",
        "loss": 1.0,
        "params": [1.0, 1.0],
        "nfev": 1,
        "steps": 0,
        "n_nonfinite": 0,
        "time_ms": 1.0,
        "n_jacobian_abort": 1,
        "jacobian_abort_best_loss": 1.0,
        "jacobian_abort_steps": 0,
    }
    return SimpleNamespace(**(defaults | extra))


def _row(case_extra=None, **result_extra):
    return census.make_record(_case(**(case_extra or {})), _result(**result_extra), 500.0)


def test_abort_at_target_requires_the_loss_and_every_checked_tolerance():
    case = {"truth": [2.0, 1.0]}
    at_target = _row(
        case,
        loss=1e-18,
        params=[2.0, 1.0],
        steps=5,
        jacobian_abort_best_loss=1e-18,
        jacobian_abort_steps=5,
    )
    assert at_target["bucket"] == "abort_at_target"
    assert not at_target["gate_solved"]  # a failure never counts as solved
    assert at_target["parameter_ok"] is True
    assert at_target["budget_left_ms"] == 499.0

    wrong_params = _row(
        case,
        loss=1e-18,
        params=[3.0, 1.0],
        steps=5,
        jacobian_abort_best_loss=1e-18,
        jacobian_abort_steps=5,
    )
    assert wrong_params["bucket"] == "abort_after_progress_not_at_target"
    assert wrong_params["parameter_ok"] is False


def test_the_rank_tolerance_gates_at_target_too():
    # Loss at target and no truth to check, but the norm is off the minimum-norm value.
    row = _row(
        {"minimum_norm": 1.0},
        loss=1e-18,
        params=[2.0, 0.0],
        jacobian_abort_best_loss=1e-18,
        jacobian_abort_steps=0,
    )
    assert row["rank_error"] == 1.0
    assert row["rank_ok"] is False
    assert row["bucket"] == "abort_before_any_progress"


def test_aborts_split_on_whether_any_step_was_accepted():
    assert _row()["bucket"] == "abort_before_any_progress"
    midway = _row(
        steps=3,
        jacobian_abort_steps=3,
    )
    assert midway["bucket"] == "abort_after_progress_not_at_target"


def test_a_finished_fit_at_target_is_solved_not_an_abort_bucket():
    row = _row(
        status="converged",
        message="",
        loss=1e-18,
        steps=4,
        n_jacobian_abort=0,
        jacobian_abort_best_loss=float("inf"),
        jacobian_abort_steps=0,
    )
    assert row["bucket"] == "solved"
    assert row["gate_solved"]


def test_an_unrunnable_case_is_an_error_row():
    row = census.error_record(_case(), "boom", 500.0)
    assert row["status"] == "error"
    assert row["bucket"] == "not_solved_no_abort"
    assert row["budget_left_ms"] is None


def test_summary_counts_the_split_and_the_statuses():
    rows = [
        _row(loss=1e-18, jacobian_abort_best_loss=1e-18, jacobian_abort_steps=2),
        _row(),
        _row(
            status="converged",
            message="",
            loss=1e-18,
            n_jacobian_abort=0,
            jacobian_abort_best_loss=float("inf"),
        ),
        census.error_record(_case(id="bad"), "boom", 500.0),
    ]
    summary = census.summarize(rows)
    assert summary["cases"] == 4
    assert summary["gate_solved"] == 1
    assert summary["jacobian_abort_cases"] == 2
    assert summary["jacobian_aborts_total"] == 2
    assert summary["abort_at_target"] == 1
    assert summary["abort_before_any_progress"] == 1
    assert summary["abort_after_progress_not_at_target"] == 0
    assert summary["failure_nonfinite_jacobian"] == 2
    assert summary["by_status"] == {"converged": 1, "error": 1, "failure": 2}
    line = census.summary_line(summary)
    assert line.startswith("SUMMARY cases=4 solved=1")
    assert "abort_at_target=1" in line
