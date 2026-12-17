"""The competitive advantage map regenerates exactly from its evidence (#291)."""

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
