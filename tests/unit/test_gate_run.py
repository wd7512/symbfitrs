"""Gate v2 acceptance rules (DECISIONS_0_3_0.md §3.6-3.7) and the ledger."""

import json
import math
import subprocess
import sys

import pytest

from bench.gate import areas, ledger, memory, pool, run, timing, worker
from bench.gate.workers import write_cases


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
    assert ledger.failed(entries, "c" * 64, "speed", "ltc")
    assert not ledger.failed(entries, "c" * 64, "feature", "ltc")
    assert not ledger.failed(entries, "c" * 64, "speed", "stc")
    slower = [entries[0] | {"test": "non_regression"}]
    assert ledger.failed(slower, "c" * 64, "feature", "ltc")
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


def test_pooled_summary_is_a_ledger_entry():
    summary = _combine([_runner(1.01)] * 4)
    entry = ledger.entry(summary, 9, "f" * 40)
    assert entry["result"] == "pass" and entry["passes"] == 32 and entry["cpu"] == "pooled"
    assert entry["bench"] == "b" * 64
    assert "4 runners" in pool.markdown(summary)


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


def test_a_stalled_label_alone_is_no_gain():
    q = {"lost": [], "s_base": 5, "s_cand": 6, "gained": ["bug/331-stuck"]}
    assert run.quality_failures("accuracy", q, 0)
    assert not run.quality_failures("accuracy", q | {"s_cand": 7}, 0)


def _with_areas(overall, **areas):
    """A runner whose passes carry case log ratios: the areas' own, and the rest at ``overall``."""
    runner = _runner(overall)
    for p in runner["timing"]["passes"]:
        cases = {"mgh/a": p["log_m"]}
        cases |= {f"area/{k}/p50-n1": p["log_m"] + math.log(m / overall) for k, m in areas.items()}
        p["cases"] = cases
    return runner


def test_each_area_has_its_own_line():
    slow = [_with_areas(1.0, sparse=0.98)]
    assert _combine(slow * 4)["result"] == "more"
    failed = _combine(slow * 8)
    assert failed["result"] == "fail" and "sparse" in failed["failures"][-1]
    assert _combine([_with_areas(1.0, sparse=0.995)] * 4)["result"] == "pass"


def test_a_speed_up_may_show_in_one_area():
    assert _combine([_with_areas(1.0, sparse=1.02)] * 4, "speed")["result"] == "pass"
    assert _combine([_with_areas(1.0, sparse=1.0)] * 4, "speed")["result"] == "fail"
    # A small one is not enough, however clear.
    assert _combine([_with_areas(1.0, sparse=1.008)] * 4, "speed")["result"] == "fail"
    # Not at the price of the whole, or of another area.
    assert _combine([_with_areas(0.99, sparse=1.02)] * 4, "speed")["result"] == "fail"
    both = [_with_areas(1.0, sparse=1.02, large_n=0.98)]
    assert _combine(both * 4, "speed")["result"] == "fail"


def test_stc_has_no_area_lines():
    slow = [_with_areas(1.0, sparse=0.98) | {"stage": "stc"}] * 4
    assert _combine(slow, stage="stc")["result"] == "pass"


def test_areas_follow_the_map():
    ids = {
        "compact_scale/coupled_tanh_p99/0/near": "structured",
        "compact_scale/exp_mixture_p2/0/near": "separable",
        "area/separable/p160-n960": "separable_large",
        "area/sparse/p504-n1512": "sparse",
        "mgh/x": "dense_small",
        "pstr_investment/x": None,
    }
    assert {i: pool.area(i) for i in ids} == ids


def test_a_family_of_enough_cases_has_the_same_line():
    cases = {f"nist/{i}": math.log(0.98) for i in range(pool.FAMILY_FLOOR)}
    cases |= {f"shapes/{i}": 0.0 for i in range(pool.FAMILY_FLOOR - 1)}
    summary = {"timing": {"passes": [{"log_m": 0.0, "cases": cases}]}}
    assert list(pool.by_family([summary])) == ["family/nist"]
    assert pool.judge_areas("gainer", "pass", 0.0, 4, {}, {"family/nist": (-0.02, 0.001)}) == "fail"
    assert pool.judge_areas("speed", "fail", 0.0, 4, {}, {"family/nist": (0.02, 0.001)}) == "fail"


def test_the_pooling_job_needs_the_standard_library_only():
    subprocess.run([sys.executable, "-S", "-c", "import bench.gate.pool"], check=True)


def test_written_cases_are_for_one_stage(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"stage": "stc", "quality": {"timed": []}, "timed": []}))
    assert run.written_inputs("stc", path) == ({"timed": []}, [])
    with pytest.raises(ValueError, match="not the ltc"):
        run.written_inputs("ltc", path)


def test_m_is_the_panel_cases_alone(monkeypatch):
    slow = {0: 100, 1: 200}
    monkeypatch.setattr(timing, "_measure", lambda proc, i, r: slow[i] if proc == "B" else 100)
    timed = [{"id": "mgh/a", "repeats": 1}, {"id": "area/sparse/p60-n1-0", "repeats": 1}]
    result = timing.one_pass("A", "B", timed, 0)
    assert result["log_m"] == 0.0
    assert result["cases"]["area/sparse/p60-n1-0"] == pytest.approx(math.log(0.5))


@pytest.mark.parametrize(
    ("overall", "areas", "test"),
    [
        (1.0, {}, "gainer"),  # only the speed claim failed
        (1.0, {"sparse": 0.98}, "non_regression"),
        (0.99, {}, "non_regression"),
    ],
)
def test_a_slowdown_under_speed_mode_is_recorded_as_one(overall, areas, test):
    out = _combine([_with_areas(overall, **areas)] * 8, "speed")
    assert out["result"] == "fail" and out["timing"]["test"] == test


def test_memory_scenarios_find_their_cases_and_a_worker_reports_its_peak(tmp_path):
    scenarios = memory.scenarios(areas.cases("ltc"))
    assert all(cases for name, (cases, _, _) in scenarios.items() if name != "import")
    small = scenarios["small_queue8"][0][:2]
    casefile = write_cases(small, tmp_path / "cases.json")
    assert memory.peak(sys.executable, casefile, 8, 2)[0] > 10


def test_memory_times_the_threaded_queues_and_the_large_fits(tmp_path, monkeypatch):
    rows = areas.cases("ltc")
    monkeypatch.setattr(memory, "REPEATS", 1)
    monkeypatch.setattr(memory, "peak", lambda *_: (100.0, 2.0, []))
    measured = memory.measure("base", "cand", rows)
    assert {n for n, m in measured.items() if "base_s" in m} == {
        n
        for n, (_, threads, _) in memory.scenarios(rows).items()
        if threads > 1 or n.startswith("million_")
    }


@pytest.mark.parametrize(
    ("measured", "reasons"),
    [
        ({"a": (100, 100), "b": (100, 102)}, 1),  # identical code, within noise
        ({"a": (100, 98), "b": (100, 100)}, 0),  # 1% down over all
        ({"a": (200, 179)} | {f"b{i}": (100, 100) for i in range(7)}, 0),  # or 10% in one
        ({"a": (200, 182)} | {f"b{i}": (100, 100) for i in range(14)}, 1),  # 9% in one
        ({"a": (200, 150), "b": (100, 106)}, 1),  # a saving does not pay for a rise
        ({"a": (100, 89)} | {f"b{i}": (100, 103) for i in range(7)}, 1),  # mean up over 0.5%
    ],
)
def test_memory_mode_needs_a_saving_and_no_rise(measured, reasons):
    table = {name: {"base": b, "cand": c} for name, (b, c) in measured.items()}
    assert len(memory.claim(table)) == reasons


@pytest.mark.parametrize(("seconds", "reasons"), [(1.08, 0), (1.12, 1)])
def test_memory_mode_fails_a_slower_queue(seconds, reasons):
    table = {"q": {"base": 100, "cand": 50, "base_s": 1.0, "cand_s": seconds}}
    assert len(memory.claim(table)) == reasons


def test_memory_mode_needs_a_changed_build():
    q = _q(runtime_base="a", runtime_cand="a")
    assert run.quality_failures("memory", q, 0)
    assert not run.quality_failures("memory", _q(runtime_base="a", runtime_cand="b"), 0)


def test_each_large_memory_fit_builds_its_data_and_solves(monkeypatch):
    monkeypatch.setattr(memory, "POINTS", 10_000)
    for spec in memory.LARGE:
        cases = worker.Cases([memory._large(*spec)])
        assert len(cases.data[0][1]) == 10_000
        assert cases.fit(0, 60_000).loss < 2e-6, spec[0]


@pytest.mark.parametrize(
    ("cand", "count"),
    [
        (["converged", 1.0], 0),
        (["converged", 1.00001], 1),
        (["max_nfev", 1.0], 1),
        (["converged", None], 1),
    ],
)
def test_memory_counts_fits_that_ended_worse(cand, count):
    assert memory.worse([["converged", 1.0]], [cand]) == count
    table = {"a": {"base": 100, "cand": 50, "worse": count}}
    assert len(memory.claim(table)) == count


def test_only_one_off_cases_compile_inside_the_timed_call(monkeypatch):
    rows = areas.cases("ltc")
    one_off = [r for r in rows if r.get("compile")]
    assert {pool.area(r["id"]) for r in one_off} == {"one_off"} and len(one_off) == 15
    cases = worker.Cases([one_off[0], next(r for r in rows if not r.get("compile"))])
    compiled, real = [], worker.symbfitrs.compile
    monkeypatch.setattr(worker.symbfitrs, "compile", lambda *a: compiled.append(a) or real(*a))
    for i, inside in ((0, 2), (1, 0)):
        run_fit = cases.call(i, 1000.0)
        compiled.clear()
        run_fit(), run_fit()
        assert len(compiled) == inside


def test_the_exception_covers_one_build_one_family_and_one_recorded_failure():
    one_off = pool.POLICY["exception"]
    build, family = one_off["runtime"], one_off["family"]
    own = pool.lines(build)
    assert own == {family: 0.985} and pool.lines("another") == {}

    def judged(name, m):
        slow = {name: (math.log(m), 0.001)}
        return pool.judge_areas("non_regression", "pass", 0.0, 8, {}, slow, own)

    assert judged(family, 0.987) == "pass"
    assert judged(family, 0.984) == "fail"
    assert judged("family/nist", 0.987) == "fail"

    entry = {"runtime": build, "time": one_off["failed_at"], "mode": "accuracy"}
    entry |= {"stage": "ltc", "result": "fail", "test": "non_regression"}
    assert ledger.failed([entry], build, "accuracy", "ltc") is None
    again = entry | {"time": "2099-01-01T00:00:00Z"}  # the same head failing once more
    assert ledger.failed([entry, again], build, "accuracy", "ltc") == again
