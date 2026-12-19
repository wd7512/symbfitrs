import pandas as pd

from bench import headline


def _rows():
    rows = []
    for solver, wins in (("symbfitrs", 2), ("minpack_rs", 1), ("scipy_lm", 0), ("unmapped", 2)):
        for budget in (1, 10):
            for i, problem in enumerate(("a", "b")):
                for start in ("near", "far"):
                    rows.append(dict(objective="recovery", solver=solver, problem=problem,
                                     start=start, budget_ms=budget,
                                     strict=budget == 10 and i < wins, loose=True))  # fmt: skip
    return pd.DataFrame(rows)


def test_table_scores_the_final_cap_with_equal_problem_weights():
    wide, cap, counts = headline.table(_rows())
    assert cap == 10 and counts == {"recovery": 2}
    assert wide.loc["symbfitrs", "recovery"] == 100
    assert wide.loc["minpack_rs", "recovery"] == 50
    assert wide.loc["scipy_lm", "recovery"] == 0


def test_roster_is_the_maps_fixed_list_not_the_results():
    rows = headline.roster({"symbfitrs", "minpack_rs", "scipy_lm", "unmapped"})
    assert [r[0] for r in rows] == ["symbfitrs", "minpack_rs", "scipy_lm"]
    assert dict((r[0], r[2]) for r in rows) == {
        "symbfitrs": True,
        "minpack_rs": True,
        "scipy_lm": False,
    }


def test_charts_render(tmp_path):
    wide, cap, counts = headline.table(_rows())
    rows = headline.roster(set(wide.index))
    for mode in headline.THEMES:
        headline.draw(wide, rows, cap, counts, tmp_path / f"{mode}.png", mode)
        assert (tmp_path / f"{mode}.png").stat().st_size > 0
