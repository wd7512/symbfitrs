"""Gate v2 deterministic quality: the solved rule, S and the bench signature."""

from bench.gate import quality


def _case(**extra):
    return {"id": "c", "target_loss": 1e-10, "truth": None, "param_tol": 1e-5} | extra


def _record(**extra):
    return {
        "id": "c",
        "status": "converged",
        "loss": 1e-12,
        "nfev": 4,
        "steps": 3,
        "finite_params": True,
        "parameter_error": None,
        "rank_error": None,
    } | extra


def test_only_finished_fits_at_target_count():
    assert quality.solved(_case(), _record())
    assert quality.solved(_case(), _record(status="stalled"))
    assert not quality.solved(_case(), _record(status="deadline"))
    assert not quality.solved(_case(), _record(status="failure"))
    assert not quality.solved(_case(), _record(loss=1e-9))
    assert not quality.solved(_case(), _record(finite_params=False))


def test_reference_parameters_and_minimum_norm_are_required():
    truth = _case(truth=[1.0])
    assert quality.solved(truth, _record(parameter_error=1e-6))
    assert not quality.solved(truth, _record(parameter_error=1e-3))
    assert not quality.solved(truth, _record(parameter_error=None))
    rank = _case(minimum_norm=0.5)
    assert quality.solved(rank, _record(rank_error=1e-9))
    assert not quality.solved(rank, _record(rank_error=1e-6))


def test_compare_counts_lost_gained_and_s():
    panel, frontier = ["p1", "p2"], ["f1", "f2"]
    base = {"p1": True, "p2": True, "f1": False, "f2": True}
    cand = {"p1": True, "p2": False, "f1": True, "f2": True}
    result = quality.compare(panel, frontier, base, cand)
    assert result["lost"] == ["p2"]
    assert result["gained"] == ["f1"]
    assert (result["s_base"], result["s_cand"]) == (3, 3)


def test_signature_ignores_time_and_last_digits_only():
    records = [_record(time_ms=1.0)]
    same = [_record(time_ms=9.0, loss=1e-12 * (1 + 1e-13))]
    assert quality.signature(records) == quality.signature(same)
    assert quality.signature(records) != quality.signature([_record(nfev=5)])
    assert quality.signature(records) != quality.signature([_record(loss=1.1e-12)])


def test_status_bugs_are_judged_on_the_status():
    stuck = _case() | {"stuck": True}
    assert quality.solved(stuck, _record(status="stalled", loss=1.0))
    assert not quality.solved(stuck, _record(status="converged", loss=1.0))
    guard = _case() | {"converges": True}
    assert quality.solved(guard, _record())
    assert not quality.solved(guard, _record(status="stalled"))


def test_unconverged_names_solved_fits_that_stop_saying_converged():
    solved = {"right": True, "stuck": False, "same": True}
    base = [{"id": i, "status": "converged"} for i in solved]
    cand = [{"id": i, "status": "stalled"} for i in ("right", "stuck")]
    cand.append({"id": "same", "status": "converged"})
    assert quality.unconverged(solved, base, cand) == ["right"]
