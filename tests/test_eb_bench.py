"""The empirical Bayes benchmark runs end to end (quick mode) and shrinkage helps."""

import json

import pytest

from bench import eb


@pytest.mark.skip(reason="Empirical Bayes re-entry in #63")
def test_quick_run_writes_records_and_eb_beats_independent(tmp_path):
    eb.main(["run", "--quick", "--out", str(tmp_path)])
    recs = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    syn = [r for r in recs if r["suite"] == "synthetic"]
    assert {r["method"] for r in syn} == set(eb.METHODS)

    def err(method, n):
        return next(r["func_median"] for r in syn if r["method"] == method and r["n"] == n)

    for n in (6, 10):  # short noisy curves: shrinkage beats one fit per curve
        assert err("empirical_bayes", n) < err("independent", n)
        assert err("oracle", n) <= err("independent", n)
    assert "synthetic" in (tmp_path / "summary.md").read_text()
