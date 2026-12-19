"""The competitive advantage map regenerates exactly from its evidence (#291)."""

import tomllib

import numpy as np
import pandas as pd

from bench import competitive


def test_map_is_up_to_date():
    assert competitive.main(["build", "--check"]) == 0


def test_status_combines_success_and_time():
    assert competitive.status_of(1, 0) == "advantage"
    assert competitive.status_of(0, -1) == "disadvantage"
    assert competitive.status_of(1, -1) == "mixed"
    assert competitive.status_of(0, 0) == "parity"


def test_bins():
    p = competitive.bin_of(
        pd.Series([1, 8, 9, 1000, 1001, 6000]),
        [[1, 8], [9, 32], [501, 1000], [1001, 5000], [5001, 0]],
    )
    assert list(p) == ["1–8", "1–8", "9–32", "501–1,000", "1,001–5,000", ">5,000"]
    ratio = competitive.bin_of(pd.Series([4.0, 4.5, 100.0]), [[0, 4], [4, 16], [64, 0]], "np")
    assert list(ratio) == ["n:p ≤ 4", "n:p 4–16", "n:p > 64"]


def test_each_box_lists_every_measured_solver_and_the_worst_sets_it():
    tax = tomllib.loads((competitive.BASE / "taxonomy.toml").read_text())
    reg = pd.DataFrame(
        dict(view="runtime", row="sparse", bin_kind="p", bin="251–500", target="strict", grade="sweep",
             competitor=c, status=s, delta_pp=0.0, time_ratio=1.0, rss_ratio=1.0)
        for c, s in [("scipy_lm", "advantage"), ("ceres_sparse", "disadvantage"),
                     ("ceres_lm", "parity"), ("scipy_trf", "unverified")]
    )  # fmt: skip
    cells = competitive.least_favourable(reg, per_competitor=True)
    grid = competitive.matrix(tax, cells, "runtime", "p", "strict")
    sparse = next(
        line
        for line in grid[1:]
        if line[0] == tax["row"][[r["id"] for r in tax["row"]].index("sparse")]["label"]
    )
    status, worst, per = sparse[1 + grid[0].index("251–500")]
    assert (status, worst) == ("disadvantage", "ceres_sparse")
    assert sorted(per) == [
        ("ceres_lm", "parity"),
        ("ceres_sparse", "disadvantage"),
        ("scipy_lm", "advantage"),
    ]
    assert competitive.tally(per) == "1▼ 1● 1▲"


def test_disjoint_solves_are_too_thin_for_parity():
    policy = tomllib.loads((competitive.BASE / "taxonomy.toml").read_text())["policy"]
    cases = pd.DataFrame(dict(suite="s", problem=range(12), start=0, outcome="ran"))
    misses = [np.nan] * 6
    hits = [1.0] * 6

    def status(ours, theirs):
        result = competitive.compare(
            cases.assign(ttt=ours),
            cases.assign(ttt=theirs),
            "ttt",
            policy,
            np.random.default_rng(0),
        )
        return result["status"]

    assert status(hits + misses, misses + hits) == "unverified"
    assert status(misses * 2, [1.0, 1.0] + [np.nan] * 10) == "unverified"
    assert status(misses * 2, misses * 2) == "parity"
    assert status(hits * 2, misses * 2) == "advantage"


def test_equal_pilot_results_share_the_pareto_front():
    tax = {
        "competitors": {"other": {"short": "Other", "label": "Other"}},
        "policy": {"ram_budgets_mib": [128]},
    }
    records = [
        dict(p=8, solver=solver, rss_mib=128, time_to_target_s={"strict": 0.0})
        for solver in ("symbfitrs", "other")
    ]
    assert competitive.pareto_table(tax, records, "strict").count("| yes |") == 2
    assert competitive.ram_table(tax, records, "strict").count("p = 8") == 2
    records[1]["rss_mib"] = 127
    assert "no (Other)" in competitive.pareto_table(tax, records, "strict")


def test_chart_names_both_extremes_excluding_unsupported():
    tax = tomllib.loads((competitive.BASE / "taxonomy.toml").read_text())
    per = [("scipy_l_bfgs", "disadvantage"), ("scipy_lm", "advantage"), ("varpropy", "unsupported")]
    grid = [["101–250"], ["Large dense", ("disadvantage", "scipy_l_bfgs", per)]]
    svg = competitive.svg_matrix(tax, grid, "test", "test")
    assert "Worst: L-BFGS-B" in svg
    assert "Best: SciPy lm" in svg
    assert "Best: VarProPy" not in svg
    assert competitive.extremes(per[-1:]) == (None, None)


def test_estimate_selects_only_requested_cases(capsys):
    assert competitive.main(["run", "large_dense", "101-250", "--estimate"]) == 0
    assert "30 cases × 6 fitters = 180 fits" in capsys.readouterr().out
    assert (
        competitive.main(
            ["run", "large_dense", "101-250", "--against", "scipy_l_bfgs", "--quick", "--estimate"]
        )
        == 0
    )
    assert "3 cases × 2 fitters = 6 fits" in capsys.readouterr().out


def test_replay_uses_archived_seeds_and_numpy_derivatives(monkeypatch):
    from bench import replay
    from bench.experiments import r1_dense

    def run_one(case, solver):
        assert case == dict(
            family="rational", p=250, n=1000, seed=4, suite="r1_dense", deriv="numpy"
        )
        return {"solver": solver, "outcome": "ran"}, ""

    monkeypatch.setattr(r1_dense, "run_one", run_one)
    cases = pd.DataFrame(
        [dict(suite="r1_dense", model="rational", p=250, m=1000, problem="rational/p250/m1000/s4")]
    )
    rows = replay.experiment(cases, ["symbfitrs", "scipy_l_bfgs"], 60000)
    assert [r["solver"] for r in rows] == ["symbfitrs", "scipy_l_bfgs"]


def test_full_replay_and_partial_verdicts(tmp_path, monkeypatch, capsys):
    import pytest

    from bench import replay

    def archived(tax, src, solvers, cases):
        raw = pd.read_csv(competitive.BASE / src["cases"])
        return raw[raw.solver.isin(solvers)].merge(cases[competitive.CASE_KEY])

    monkeypatch.setattr(competitive, "ROOT", tmp_path)
    monkeypatch.setattr(replay, "measure", archived)
    monkeypatch.setattr(replay, "check_dependencies", lambda _: None)
    args = ["run", "large_dense", "101-250"]
    assert competitive.main(args) == 0
    output = capsys.readouterr().out
    assert "Local box: disadvantage (worst: scipy_l_bfgs)" in output
    for flags in (["--quick"], ["--against", "scipy_l_bfgs"]):
        assert competitive.main(args + flags) == 0
        output = capsys.readouterr().out
        assert "No box verdict" in output and "Local box:" not in output
    monkeypatch.setattr(replay, "measure", lambda *a: archived(*a).iloc[:-1])
    with pytest.raises(SystemExit, match="Incomplete"):
        competitive.main(args)
