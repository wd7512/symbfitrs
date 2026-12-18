"""The competitive advantage map regenerates exactly from its evidence (#291)."""

import tomllib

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
