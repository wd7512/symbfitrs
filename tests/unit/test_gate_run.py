"""Gate v2 acceptance rules (DECISIONS_0_3_0.md §3.6-3.7) and the ledger."""

import json
import math

import pytest

from bench.gate import ledger, pool, record, run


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
    assert pool.timing_test("speed", _q(), "ltc") == "gainer"
    assert pool.timing_test("speed", _q(s_cand=11), "ltc") == "non_regression"
    # Speed mode's STC stage is a non-regression screen; the gain is decided on pooled LTC.
    assert pool.timing_test("speed", _q(), "stc") == "non_regression"
    for mode in ("feature", "simplify", "accuracy"):
        for stage in ("stc", "ltc"):
            assert pool.timing_test(mode, _q(), stage) == "non_regression"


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


def _runner(m, result="timed", failures=()):
    logs = [math.log(m) + (0.004 if i % 2 else -0.004) for i in range(8)]
    return {
        "stage": "ltc",
        "mode": "feature",
        "part": "timing",
        "quality": {"runtime_base": "1" * 64, "runtime_cand": "c" * 64},
        "runner": {"model": "cpu", "features": []},
        "result": result,
        "failures": list(failures),
        "timing": {"passes": [{"log_m": x} for x in logs]},
    }


def _combine(runners, mode="feature", **check):
    quality = {"runtime_base": "1" * 64, "runtime_cand": "c" * 64, "bench_cand": "b" * 64}
    checked = {"stage": "ltc", "mode": mode, "part": "quality", "result": "checked"}
    checked |= {"quality": quality | {"s_base": 10, "s_cand": 10}} | check
    return pool.combine([checked, *runners])


@pytest.mark.parametrize(
    "m,first,doubled",
    [
        (1.0, "pass", "pass"),
        (0.9985, "more", "pass"),
        (0.9975, "more", "fail"),
        (0.996, "fail", "fail"),
    ],
)
def test_one_line_with_more_runners_when_close(m, first, doubled):
    assert _combine([_runner(m)] * 4)["result"] == first
    assert _combine([_runner(m)] * 8)["result"] == doubled


def test_pooled_speed_test():
    passed = _combine([_runner(1.01)] * 4, "speed")
    assert passed["result"] == "pass" and passed["timing"]["test"] == "gainer"
    assert passed["timing"]["m"]["m"] == pytest.approx(1.01, abs=1e-4)
    assert _combine([_runner(1.0)] * 4, "speed")["result"] == "fail"
    # Runners that disagree widely widen the standard error beyond the model's.
    spread = [_runner(m) for m in (1.0, 1.0, 1.0, 1.03)]
    assert _combine(spread, "speed")["result"] == "fail"


def test_pooled_failures():
    fast = [_runner(1.02)] * 4
    assert _combine(fast[:3])["result"] == "fail"
    # A lost case on the quality runner fails fast timings, and so does its absence.
    lost = _combine(fast, result="fail", failures=["panel case lost: p1"])
    assert lost["result"] == "fail" and lost["failures"] == ["panel case lost: p1"]
    assert pool.combine(fast)["result"] == "fail"
    identical = [_runner(1.0, result="pass")] * 4
    assert _combine(identical)["result"] == "pass"
    assert _combine([*identical[:3], _runner(1.0)])["result"] == "fail"
    # Behind the speed record the timing runners share a base the quality runner doesn't.
    against_record = [_runner(1.0) for _ in range(4)]
    for runner in against_record:
        runner["quality"]["runtime_base"] = "9" * 64
    assert _combine(against_record)["result"] == "pass"
    against_record[0]["quality"]["runtime_base"] = "1" * 64
    assert _combine(against_record)["result"] == "fail"


def test_pooled_summary_is_a_ledger_entry():
    summary = _combine([_runner(1.01)] * 4)
    entry = ledger.entry(summary, 9, "f" * 40)
    assert entry["result"] == "pass" and entry["passes"] == 32 and entry["cpu"] == "pooled"
    assert entry["bench"] == "b" * 64
    assert "4 runners" in pool.markdown(summary)


def _compared(result, m=None):
    return {"result": result, "timing": None if m is None else {"m": {"m": m}}}


def test_the_record_moves_only_on_a_clear_win():
    first = record.update([], "a", None)
    assert (first["record"], first["behind"]) == ("a", False)
    for m in (1.0, 1.0029, None):
        assert record.update([first], "b", _compared("pass", m))["record"] == "a"
    assert record.update([first], "b", _compared("pass", 1.004))["record"] == "b"
    slower = record.update([first], "b", _compared("fail", 0.997))
    assert (slower["record"], slower["behind"]) == ("a", True)
    # A run that timed nothing says nothing about dev.
    for undecided in (_compared("fail"), _compared("more", 0.997)):
        with pytest.raises(ValueError, match="no decision"):
            record.update([first], "b", undecided)


def test_a_compared_head_is_not_judged_again():
    first = record.update([], "a", None)
    slower = record.update([first], "b", _compared("fail", 0.997))
    with pytest.raises(ValueError, match="stands"):
        record.update([first, slower], "b", _compared("pass", 1.0))
    assert record.update([first, slower], "b", None)["record"] == "b"  # the owner's reset


def test_a_lost_case_leaves_dev_behind():
    first = record.update([], "a", None)
    lost = {"result": "fail", "quality": {"lost": ["x"], "s_base": 10, "s_cand": 9}}
    assert record.update([first], "b", lost)["behind"]


def test_record_cli_reads_and_appends_the_ledger(tmp_path, capsys):
    path, summary = tmp_path / "ledger.jsonl", tmp_path / "summary.json"
    path.write_text(json.dumps({"stage": "stc"}) + "\n")
    record.main(["append", "--ledger", str(path), "--head", "a"])
    record.main(["behind", "--ledger", str(path)])
    assert capsys.readouterr().out == ""
    summary.write_text(json.dumps(_compared("fail", 0.99)))
    record.main(["append", "--ledger", str(path), "--head", "b", "--summary", str(summary)])
    record.main(["behind", "--ledger", str(path)])
    assert capsys.readouterr().out == "a\n"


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
