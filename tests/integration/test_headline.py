import numpy as np
import pandas as pd

from bench import headline


def _rows():
    rows = []
    # symbfitrs solves both problems in 0.1 ms; MINPACK solves one in 2 ms; SciPy none.
    for solver, wins, ms in (("symbfitrs", 2, 0.1), ("minpack_rs", 1, 2.0), ("scipy_lm", 0, 9.0),
                             ("unmapped", 2, 0.1)):  # fmt: skip
        for budget in (1, 10):
            for i, problem in enumerate(("a", "b")):
                for start in ("near", "far"):
                    rows.append(dict(dataset="nist", objective="fixed", solver=solver,
                                     problem=problem, start=start, budget_ms=budget,
                                     elapsed_ms=min(ms, budget), loose=True,
                                     strict=i < wins and ms <= budget))  # fmt: skip
    return pd.DataFrame(rows)


def test_curves_count_a_fit_from_when_the_longest_call_returned_at_target():
    grid = np.array([0.05, 0.5, 5.0, 10.0])
    panels = headline.curves(_rows(), grid)
    assert list(panels) == ["nist_strd"]
    _, share, counts = panels["nist_strd"]
    assert counts == {"fixed": 2}
    assert share["symbfitrs"].tolist() == [0, 1, 1, 1]
    assert share["minpack_rs"].tolist() == [0, 0, 0.5, 0.5]
    assert share["scipy_lm"].tolist() == [0, 0, 0, 0]


def test_roster_is_the_maps_fixed_list_not_the_results():
    rows = headline.roster({"symbfitrs", "minpack_rs", "scipy_lm", "unmapped"})
    assert [r[0] for r in rows] == ["symbfitrs", "minpack_rs", "scipy_lm"]
    assert dict((r[0], r[2]) for r in rows) == {
        "symbfitrs": True,
        "minpack_rs": True,
        "scipy_lm": False,
    }


def test_every_mapped_competitor_has_a_hue():
    import tomllib

    competitors = tomllib.loads(headline.TAXONOMY.read_text())["competitors"]
    shown = [c for c in competitors if c in headline.LIBRARY]
    assert all(headline.LIBRARY[c] in headline.HUES for c in shown)


def test_charts_render(tmp_path):
    rows = _rows()
    panels = headline.curves(rows)
    for mode in headline.THEMES:
        headline.draw(panels, headline.roster(set(rows.solver)), tmp_path / f"{mode}.png", mode)
        assert (tmp_path / f"{mode}.png").stat().st_size > 0
