"""Gate v2 acceptance rules (DECISIONS_0_3_0.md §3.6-3.7) and the ledger."""

import json
import math

import pytest

from bench.gate import ledger, pool, run


def _q(**extra):
    return {
        "lost": [],
        "s_base": 10,
        "s_cand": 10,
        "bench_base": "a" * 64,
        "bench_cand": "b" * 64,
        "runtime_base": "1" * 64,
        "runtime_cand": "2" * 64,
    } | extra


def test_a_lost_panel_case_or_falling_s_fails_every_mode():
    for mode in run.MODES:
        assert run.quality_failures(mode, _q(lost=["p1"]), -1)
        assert run.quality_failures(mode, _q(s_cand=9), -1)


def test_mode_specific_quality_rules():
    assert run.quality_failures("accuracy", _q(), None)
    assert not run.quality_failures("accuracy", _q(s_cand=11), None)
    # Speed mode needs a changed build, not a changed bench hash: a trajectory-preserving
    # speed-up keeps the hash.
    assert not run.quality_failures("speed", _q(bench_cand="a" * 64), None)
    assert run.quality_failures("speed", _q(runtime_cand="1" * 64), None)
    assert run.quality_failures("simplify", _q(), 0)
    assert not run.quality_failures("simplify", _q(), -3)
    assert not run.quality_failures("feature", _q(), None)


def test_rising_s_is_judged_on_non_regression():
    assert run.timing_test("speed", _q(), "ltc") == "gainer"
    assert run.timing_test("speed", _q(s_cand=11), "ltc") == "non_regression"
    # Speed mode's STC stage is a non-regression screen; the gain is decided on pooled LTC.
    assert run.timing_test("speed", _q(), "stc") == "non_regression"
    for mode in ("feature", "simplify", "accuracy"):
        for stage in ("stc", "ltc"):
            assert run.timing_test(mode, _q(), stage) == "non_regression"


def test_accuracy_mode_uses_the_wider_delta():
    assert run.hypotheses("non_regression", "accuracy").mu0 == pytest.approx(math.log(0.98))
    assert run.hypotheses("non_regression", "feature").mu0 == pytest.approx(math.log(0.99))
    assert run.hypotheses("gainer", "speed").mu1 == pytest.approx(math.log(1.01))


def test_capped_tests():
    assert run.verdict("gainer", "capped") == "fail"
    assert run.verdict("non_regression", "capped") == "inconclusive"
    assert run.verdict("gainer", "pass") == "pass"
    assert run.verdict("non_regression", "fail") == "fail"


def test_experiment_options_parse_strictly():
    assert run.Experiment.parse(None) == run.Experiment()
    exp = run.Experiment.parse("same-binary order=baab warmup=3 spawn=cand-first")
    assert (exp.same_binary, exp.order, exp.warmup, exp.spawn) == (True, "baab", 3, "cand-first")
    assert not run.Experiment().native and not run.Experiment().portable_timing
    exp = run.Experiment.parse("native portable-timing")
    assert exp.native and exp.portable_timing
    assert exp.describe() == "native=True portable_timing=True"
    assert run.Experiment.parse("tunables=glibc.cpu.hwcaps=-AVX2,-FMA").tunables
    for bad in ("order=xyz", "warmup=0", "tunables=a;b", "bogus", "portable", "fresh=off"):
        try:
            run.Experiment.parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_ledger_rejects_a_build_that_failed_in_the_same_mode_and_stage(tmp_path):
    path = tmp_path / "ledger.jsonl"
    summary = {
        "mode": "speed",
        "stage": "ltc",
        "result": "fail",
        "panel": "p" * 64,
        "quality": {"bench_cand": "b" * 64, "runtime_cand": "c" * 64},
        "timing": {"test": "gainer", "llr": -3.1, "passes": [{}] * 6, "m": {"m": 1.001}},
    }
    path.write_text(json.dumps(ledger.entry(summary, 7, "f" * 40)) + "\n")
    entries = ledger.read(path)
    assert ledger.failed(entries, "c" * 64, "speed", "ltc", "p" * 64)
    assert not ledger.failed(entries, "c" * 64, "feature", "ltc", "p" * 64)
    assert not ledger.failed(entries, "c" * 64, "speed", "stc", "p" * 64)
    # A new panel version is a new test.
    assert not ledger.failed(entries, "c" * 64, "speed", "ltc", "q" * 64)
    # Entries from before the panel field were measured on panel-v1.
    legacy = [{k: v for k, v in entries[0].items() if k != "panel"}]
    assert ledger.failed(legacy, "c" * 64, "speed", "ltc", ledger.PANEL_V1)
    assert not ledger.failed(legacy, "c" * 64, "speed", "ltc", "q" * 64)
    assert entries[0]["passes"] == 6


def _runner(logs, result="pooled", model="cpu", failures=()):
    return {
        "stage": "ltc",
        "mode": "speed",
        "quality": {"bench_cand": "b" * 64, "runtime_cand": "c" * 64},
        "runner": {"model": model, "features": ["avx2"]},
        "result": result,
        "failures": list(failures),
        "timing": {"passes": [{"log_m": x} for x in logs]},
    }


def _pooled(*means, sd=0.004, n=8):
    # n passes alternating mean +- sd, so each runner's sample SD is about sd
    return [_runner([m + (sd if i % 2 else -sd) for i in range(n)]) for m in means]


def test_pooled_speed_test():
    gain = math.log(1.01)
    passed = pool.combine(_pooled(gain, gain * 0.9, gain * 1.1))
    assert passed["result"] == "pass"
    assert passed["timing"]["power_at_gain"] > 0.95
    assert passed["timing"]["m"]["m"] == pytest.approx(1.01, abs=1e-3)
    assert len(passed["timing"]["runners"]) == 3
    # No change: the pooled mean is far below the threshold.
    assert pool.combine(_pooled(0.0, 0.0005, -0.0005))["result"] == "fail"
    # The threshold is z(0.95) standard errors (sigma_runner dominates: 0.0025 / sqrt(3)).
    threshold = passed["timing"]["threshold_log"]
    assert 0.0024 < threshold < 0.0035
    # Runners that disagree widely widen the standard error beyond the model's.
    spread = pool.combine(_pooled(0.0, 0.0, 0.03))
    assert spread["timing"]["se_log"] > passed["timing"]["se_log"]
    assert spread["result"] == "fail"


def test_pooled_failures():
    gain = math.log(1.02)
    runners = _pooled(gain, gain, gain)
    assert pool.combine(runners[:2])["result"] == "fail"
    lost = [*runners[:2], _runner([gain] * 8, "fail", failures=["panel case lost: p1"])]
    assert pool.combine(lost)["failures"] == ["panel case lost: p1"]
    # S rose: every runner ran non-regression on its own, and all passed.
    rose = [_runner([gain] * 4, "pass") for _ in range(3)]
    assert pool.combine(rose)["result"] == "pass"
    mixed = [*rose[:2], _runner([gain] * 4, "inconclusive")]
    assert pool.combine(mixed)["result"] == "fail"


def test_pooled_summary_is_a_ledger_entry():
    summary = pool.combine(_pooled(0.01, 0.01, 0.01))
    entry = ledger.entry(summary, 9, "f" * 40)
    assert entry["result"] == "pass" and entry["passes"] == 24 and entry["cpu"] == "pooled"
    assert "pooled gainer" in pool.markdown(pool.combine(_pooled(0.0, 0.0, 0.0)))


def test_every_case_alternates_abba_and_baab_between_passes(monkeypatch):
    from bench.gate import timing

    calls = []

    def measure(proc, index, repeats):
        calls.append((proc, index))
        # The outer two of four measurements are slower: an order effect.
        return 105 if sum(1 for _, i in calls if i == index) % 4 in (1, 0) else 100

    monkeypatch.setattr(timing, "_measure", measure)
    timed = [{"id": f"c{i}", "repeats": 1} for i in range(7)]
    first = {}
    for k in range(4):
        calls.clear()
        result = timing.one_pass("A", "B", timed, k)
        order = {i: calls[j][0] for j, (_, i) in enumerate(calls) if j % 4 == 0}
        assert sum(1 for who in order.values() if who == "A") in (3, 4)
        for i, who in order.items():
            if k == 0:
                first[i] = who
            assert (who == first[i]) == (k % 2 == 0)
        assert set(result["cases"]) == {t["id"] for t in timed}
    # Over two passes the order effect cancels exactly for every case.
    logs = [timing.one_pass("A", "B", timed, k)["cases"] for k in (0, 1)]
    for case in logs[0]:
        assert logs[0][case] + logs[1][case] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "experiment,quality,timing",
    [
        ("", "portable", "native"),
        ("native", "native", "native"),
        ("portable-timing", "portable", "portable"),
    ],
)
def test_stage_inputs_preserve_measurement_environments(monkeypatch, experiment, quality, timing):
    monkeypatch.setattr(run, "stage_cases", lambda stage: {"timed": ["native", stage]})
    monkeypatch.setattr(run, "portable_stage_cases", lambda stage: {"timed": ["portable", stage]})
    cases, timed = run.stage_inputs("ltc", run.Experiment.parse(experiment))
    assert cases["timed"] == [quality, "ltc"]
    assert timed == [timing, "ltc"]


def test_portable_pin_error_stops_timing(monkeypatch):
    def invalid(stage):
        raise ValueError("panel digest mismatch")

    monkeypatch.setattr(run, "stage_cases", lambda stage: {"timed": []})
    monkeypatch.setattr(run, "portable_stage_cases", invalid)
    with pytest.raises(ValueError, match="digest mismatch"):
        run.stage_inputs("stc", run.Experiment())
