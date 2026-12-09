"""Gate v2 acceptance rules (DECISIONS_0_3_0.md §3.6-3.7) and the ledger."""

import json

from bench.gate import ledger, run


def _q(**extra):
    return {
        "lost": [],
        "s_base": 10,
        "s_cand": 10,
        "bench_base": "a" * 64,
        "bench_cand": "b" * 64,
    } | extra


def test_a_lost_panel_case_or_falling_s_fails_every_mode():
    for mode in run.MODES:
        assert run.quality_failures(mode, _q(lost=["p1"]), -1)
        assert run.quality_failures(mode, _q(s_cand=9), -1)


def test_mode_specific_quality_rules():
    assert run.quality_failures("accuracy", _q(), None)
    assert not run.quality_failures("accuracy", _q(s_cand=11), None)
    assert run.quality_failures("speed", _q(bench_cand="a" * 64), None)
    assert run.quality_failures("simplify", _q(), 0)
    assert not run.quality_failures("simplify", _q(), -3)
    assert not run.quality_failures("feature", _q(), None)


def test_rising_s_is_judged_on_non_regression():
    assert run.timing_test("speed", _q()) == "gainer"
    assert run.timing_test("speed", _q(s_cand=11)) == "non_regression"
    for mode in ("feature", "simplify", "accuracy"):
        assert run.timing_test(mode, _q()) == "non_regression"


def test_capped_tests():
    assert run.verdict("gainer", "capped") == "fail"
    assert run.verdict("non_regression", "capped") == "inconclusive"
    assert run.verdict("gainer", "pass") == "pass"
    assert run.verdict("non_regression", "fail") == "fail"


def test_ledger_rejects_a_hash_that_failed_in_the_same_mode_and_stage(tmp_path):
    path = tmp_path / "ledger.jsonl"
    summary = {
        "mode": "speed",
        "stage": "ltc",
        "result": "fail",
        "quality": {"bench_cand": "c" * 64},
        "timing": {"test": "gainer", "llr": -3.1, "passes": [{}] * 6, "m": {"m": 1.001}},
    }
    path.write_text(json.dumps(ledger.entry(summary, 7, "f" * 40)) + "\n")
    entries = ledger.read(path)
    assert ledger.failed(entries, "c" * 64, "speed", "ltc")
    assert not ledger.failed(entries, "c" * 64, "feature", "ltc")
    assert not ledger.failed(entries, "c" * 64, "speed", "stc")
    assert entries[0]["passes"] == 6
