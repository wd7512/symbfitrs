import numpy as np
import pandas as pd

from bench import headline

PANELS = (("NIST", {"nist"}, "fixed"),)
TOL = "{'loose': {'rtol': 1e-06}, 'strict': {'rtol': 1e-06}}"


def _rows(objective="fixed"):
    rows = []
    # symbfitrs solves both problems in 0.1 ms; MINPACK solves one in 2 ms; SciPy none.
    for solver, wins, ms, loss in (("symbfitrs", 2, 0.1, 1.0), ("minpack_rs", 1, 2.0, 1.0),
                                   ("scipy_lm", 0, 9.0, 2.0), ("unmapped", 2, 0.1, 1.0)):  # fmt: skip
        for budget in (1, 10):
            for i, problem in enumerate(("a", "b")):
                for start in ("near", "far"):
                    rows.append(dict(dataset="nist", objective=objective, solver=solver,
                                     problem=problem, start=start, budget_ms=budget,
                                     elapsed_ms=min(ms, budget), loose=True, tolerances=TOL,
                                     strict=i < wins and ms <= budget, outcome="completed",
                                     error=None, best_loss=loss if i < wins else 1.5))  # fmt: skip
    return pd.DataFrame(rows)


def test_curves_count_a_fit_from_when_the_longest_call_returned_at_target():
    grid = np.array([0.05, 0.5, 5.0, 10.0])
    panels = headline.curves(_rows(), PANELS, grid)
    _, share, problems = panels["NIST"]
    assert problems == 2
    assert share["symbfitrs"].tolist() == [0, 1, 1, 1]
    assert share["minpack_rs"].tolist() == [0, 0, 0.5, 0.5]
    assert share["scipy_lm"].tolist() == [0, 0, 0, 0]


def test_head_to_head_counts_lower_tie_and_higher_per_problem():
    rows = _rows("competitive")
    table = headline.head_to_head(rows, headline.roster(set(rows.solver)))
    # Problem a: symbfitrs 1.0 vs MINPACK 1.0 (tie), vs SciPy 1.5 (symbfitrs lower).
    # Problem b: symbfitrs 1.0 vs MINPACK 1.5 (lower), vs SciPy 1.5 (lower).
    assert table.loc["minpack_rs", ["lower", "tie", "higher"]].tolist() == [50, 50, 0]
    assert table.loc["scipy_lm", ["lower", "tie", "higher"]].tolist() == [100, 0, 0]


def test_head_to_head_leaves_out_problems_a_rival_cannot_express():
    rows = _rows("competitive")
    gone = (rows.solver == "scipy_lm") & (rows.problem == "b")
    rows.loc[gone, "error"] = "needs both linear and nonlinear parameters"
    rows.loc[gone, "best_loss"] = np.nan
    table = headline.head_to_head(rows, headline.roster(set(rows.solver)))
    assert table.loc["scipy_lm", "problems"] == 1
    assert table.loc["scipy_lm", "lower"] == 100


def test_roster_is_the_maps_fixed_list_not_the_results():
    rows = headline.roster({"symbfitrs", "minpack_rs", "scipy_lm", "unmapped"})
    assert [r[0] for r in rows] == ["symbfitrs", "minpack_rs", "scipy_lm"]
    assert dict((r[0], r[2]) for r in rows) == {
        "symbfitrs": True,
        "minpack_rs": True,
        "scipy_lm": False,
    }


def test_every_mapped_competitor_has_a_hue():
    assert all(headline.LIBRARY[c] in headline.HUES for c in headline.LIBRARY)


def test_charts_render(tmp_path):
    rows = _rows()
    roster = headline.roster(set(rows.solver))
    best = _rows("competitive")
    for mode in headline.THEMES:
        headline.draw_curves(headline.curves(rows, PANELS), roster, tmp_path / f"c{mode}.png",
                             mode, "title")  # fmt: skip
        headline.draw_head_to_head(headline.head_to_head(best, roster), tmp_path / f"h{mode}.png",
                                   mode)  # fmt: skip
        assert (tmp_path / f"c{mode}.png").stat().st_size > 0
        assert (tmp_path / f"h{mode}.png").stat().st_size > 0
