"""The competitive advantage map regenerates exactly from its evidence (#291)."""

import tomllib

import numpy as np
import pandas as pd
import pytest

from bench.competitive import __main__ as cli
from bench.competitive import register, render
from bench.competitive.build import join


def test_map_is_up_to_date():
    assert cli.main(["build", "--check"]) == 0


def test_status_combines_success_and_time():
    assert register.status_of(1, 0) == "advantage"
    assert register.status_of(0, -1) == "disadvantage"
    assert register.status_of(1, -1) == "mixed"
    assert register.status_of(0, 0) == "parity"


def test_bins():
    p = register.bin_of(
        pd.Series([1, 8, 9, 1000, 1001, 6000]),
        [[1, 8], [9, 32], [501, 1000], [1001, 5000], [5001, 0]],
    )
    assert list(p) == ["1–8", "1–8", "9–32", "501–1,000", "1,001–5,000", ">5,000"]
    ratio = register.bin_of(pd.Series([4.0, 4.5, 100.0]), [[0, 4], [4, 16], [64, 0]], "np")
    assert list(ratio) == ["n:p ≤ 4", "n:p 4–16", "n:p > 64"]


def test_each_box_lists_every_measured_solver_and_the_worst_sets_it():
    tax = tomllib.loads((register.BASE / "taxonomy.toml").read_text())
    reg = pd.DataFrame(
        dict(view="runtime", row="sparse", objective="loss", bin_kind="p", bin="251–500",
             target="strict", grade="sweep",
             competitor=c, status=s, delta_pp=0.0, time_ratio=1.0, rss_ratio=1.0)
        for c, s in [("scipy_lm", "advantage"), ("ceres_sparse", "disadvantage"),
                     ("ceres_lm", "parity"), ("scipy_trf", "unverified")]
    )  # fmt: skip
    cells = register.least_favourable(reg, per_competitor=True)
    grid = render.matrix(tax, cells, "runtime", "p", "strict", "loss")
    sparse = next(line for line in grid[1:] if line[0]["id"] == "sparse")
    status, worst, per = sparse[1 + grid[0].index("251–500")]
    assert (status, worst) == ("disadvantage", "ceres_sparse")
    assert sorted(c[:2] for c in per) == [
        ("ceres_lm", "parity"),
        ("ceres_sparse", "disadvantage"),
        ("scipy_lm", "advantage"),
    ]
    assert render.tally(per) == "1▼ 1● 1▲"


def test_disjoint_solves_are_too_thin_for_parity():
    policy = tomllib.loads((register.BASE / "taxonomy.toml").read_text())["policy"]
    cases = pd.DataFrame(dict(suite="s", problem=range(12), start=0, outcome="ran"))
    misses = [np.nan] * 6
    hits = [1.0] * 6

    def status(ours, theirs):
        result = register.compare(
            cases.assign(ttt=ours),
            cases.assign(ttt=theirs),
            "ttt",
            policy,
            np.random.default_rng(0),
        )
        return result["status"]

    assert status(hits + misses, misses + hits) == "unverified"
    assert status(misses * 2, [1.0, 1.0] + [np.nan] * 10) == "unverified"
    assert status(misses * 2, misses * 2) == "unsolved"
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
    assert render.pareto_table(tax, records, "strict").count("| yes |") == 2
    assert render.ram_table(tax, records, "strict").count("p = 8") == 2
    records[1]["rss_mib"] = 127
    assert "no (Other)" in render.pareto_table(tax, records, "strict")


def _box(comparisons):
    """The strict 101–250 large-dense box from (competitor, status, strong) triples."""
    tax = tomllib.loads((register.BASE / "taxonomy.toml").read_text())
    reg = pd.DataFrame(
        dict(view="runtime", row="large_dense", objective="loss", bin_kind="p", bin="101–250", target="strict",
             grade="sweep", competitor=c, status=s, strong=strong, delta_pp=0.0, time_ratio=1.0)
        for c, s, strong in comparisons
    )  # fmt: skip
    cells = register.least_favourable(reg, True)
    grid = render.matrix(tax, cells, "runtime", "p", "strict", "loss")
    line = next(line for line in grid[1:] if line[0]["id"] == "large_dense")
    return tax, line[1 + grid[0].index("101–250")]


def test_a_weak_win_cannot_decide_a_box():
    tax, (status, _, per) = _box([("torch_adam", "advantage", False)])
    assert status == "weak_field"
    assert render.caption(tax["competitors"], status, per) == ("Only weaker", "solvers run")


def test_the_strong_competitor_decides_and_a_weak_loss_still_counts():
    _, (status, decider, _) = _box(
        [("scipy_l_bfgs", "parity", True), ("torch_adam", "advantage", False)]
    )
    assert (status, decider) == ("parity", "scipy_l_bfgs")
    tax, (status, _, per) = _box([("scipy_l_bfgs", "advantage", True)])
    assert render.caption(tax["competitors"], status, per) == ("Next best:", "L-BFGS-B")
    tax, (status, decider, per) = _box(
        [("scipy_l_bfgs", "advantage", True), ("sarah", "disadvantage", False)]
    )
    assert (status, decider) == ("disadvantage", "sarah")
    assert render.caption(tax["competitors"], status, per) == ("Beaten by:", "SARAH")


def test_chart_outlines_strong_competitors_and_drops_best():
    tax, box = _box([("scipy_l_bfgs", "disadvantage", True), ("varpropy", "unsupported", False)])
    row = {"id": "large_dense", "label": "Large dense"}
    svg = render.svg_matrix(tax, [("loss", [["101–250"], [row, box]])], "test", "test")
    assert "Beaten by:" in svg and "L-BFGS-B" in svg and "Worst" not in svg
    assert svg.count('stroke="#191919"') == 1


def test_strength_needs_the_row_list_and_exact_derivatives():
    from bench.competitive.competitors import home_row, is_strong

    tax = tomllib.loads((register.BASE / "taxonomy.toml").read_text())
    assert is_strong(tax, "dense_small", "minpack_rs", "native, exact derivatives")
    assert not is_strong(tax, "dense_small", "torch_adam", "Python, autograd")
    assert not is_strong(tax, "batched", "scipy_lm", "Python, finite differences")
    assert home_row(tax, [{"suite": "synthetic_scale", "models": ["coupled_tanh"]}]) == "structured"


def test_estimate_selects_only_requested_cases(capsys):
    assert cli.main(["run", "large_dense", "101-250", "--estimate"]) == 0
    assert "30 cases × 6 fitters = 180 fits" in capsys.readouterr().out
    assert (
        cli.main(
            ["run", "large_dense", "101-250", "--against", "scipy_l_bfgs", "--quick", "--estimate"]
        )
        == 0
    )
    assert "3 cases × 2 fitters = 6 fits" in capsys.readouterr().out


def test_replay_uses_archived_seeds_and_numpy_derivatives(monkeypatch):
    from bench.competitive import replay
    from bench.competitive.experiments import r1_dense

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

    from bench.competitive import replay

    def archived(tax, src, solvers, cases):
        raw = pd.read_csv(register.BASE / src["cases"])
        return raw[raw.solver.isin(solvers)].merge(cases[register.CASE_KEY])

    monkeypatch.setattr(register, "ROOT", tmp_path)
    monkeypatch.setattr(replay, "measure", archived)
    monkeypatch.setattr(replay, "check_dependencies", lambda _: None)
    args = ["run", "large_dense", "101-250"]
    assert cli.main(args) == 0
    output = capsys.readouterr().out
    assert "Local box: disadvantage (worst: scipy_l_bfgs)" in output
    for flags in (["--quick"], ["--against", "scipy_l_bfgs"]):
        assert cli.main(args + flags) == 0
        output = capsys.readouterr().out
        assert "No box verdict" in output and "Local box:" not in output
    monkeypatch.setattr(replay, "measure", lambda *a: archived(*a).iloc[:-1])
    with pytest.raises(SystemExit, match="Incomplete"):
        cli.main(args)


def test_quick_replay_fits_a_release_sweep_box(tmp_path, monkeypatch, capsys):
    """Unlike the tests above, this runs the real fits."""
    monkeypatch.setattr(register, "ROOT", tmp_path)
    args = ["run", "dense_small", "np-16-64", "--against", "scipy_lm", "--quick"]
    assert cli.main(args) == 0
    assert "Local " in capsys.readouterr().out


def test_checkpoint_cases_take_the_final_cap_and_its_elapsed_time(tmp_path):
    from bench.competitive import checkpoints

    rows = [
        # problem, solver, budget, outcome, elapsed, loose, strict
        ("nist/a", "symbfitrs", 1, "completed", 0.8, True, False),
        ("nist/a", "symbfitrs", 10, "completed", 2.5, True, True),
        ("nist/a", "varpropy", 10, "unsupported", None, False, False),
        ("nist/a", "scipy_lm", 10, "deadline", None, False, False),
        ("nist/a", "gsl_lm", 10, "failure", None, False, False),
    ]
    frame = pd.DataFrame(
        [dict(problem=p, dataset="nist", model="m", p=2, m=9, solver=s, start="start1",
              budget_ms=b, objective="fixed", outcome=o, elapsed_ms=e, loose=lo, strict=st)
         for p, s, b, o, e, lo, st in rows]
    )  # fmt: skip
    frame.to_csv(tmp_path / "checkpoints.csv", index=False)
    cases = checkpoints.cases(tmp_path / "checkpoints.csv", {"nist": "nist_strd"}).set_index(
        "solver"
    )
    assert list(cases.suite.unique()) == ["nist_strd"]
    assert cases.loc["symbfitrs", "ttt_strict"] == 2.5  # the 10 ms call, not the 1 ms one
    assert cases.outcome.to_dict() == {
        "gsl_lm": "error", "scipy_lm": "ran", "symbfitrs": "ran", "varpropy": "unsupported"
    }  # fmt: skip
    with pytest.raises(ValueError, match="no suite"):
        checkpoints.cases(tmp_path / "checkpoints.csv", {})


def test_joined_rows_keep_each_box_and_its_rerun_row():
    tax = {"competitors": {"x": {"short": "X", "label": "X"}}}
    small = {"id": "small", "label": "Small"}
    large = {"id": "large", "label": "Large", "joins": {"row": "small", "label": "Dense"}}
    won, lost = (("advantage", "x", [("x", "advantage", True, True)]),
                 ("disadvantage", "x", [("x", "disadvantage", True, True)]))  # fmt: skip
    na = ("n/a", "", [])
    grid = join([["1–8", "33–100"], [small, won, na], [large, na, lost]])
    assert [line[1:] for line in grid[1:]] == [[won, lost]]
    assert grid[1][0]["label"] == "Dense"
    table = render.md_matrix(tax, grid)
    assert "run small 1-8" in table and "run large 33-100" in table
    alone = [["1–8", "33–100"], [large, na, lost]]
    assert join(alone) == alone
