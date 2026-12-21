"""``bench.profile_fits`` measures a gate case and tabulates the rows by family."""

from dataclasses import asdict

from bench.gate import workload
from bench.profile_fits import profile_case, summarise


def test_profile_rows_and_table():
    cases, _ = workload._synthetic_panel(8)
    rows = [profile_case(asdict(case), calls=3) for case in cases[:2]]
    for row in rows:
        assert 0 < row["python_us"] < row["wall_us"]
        assert min(row["bind_us"], row["solve_us"]) > 0
        if row["model_pct"] is not None:  # a `split` build
            assert 0 < row["linalg_pct"] < 100 - row["model_pct"]
    # both are noiseless fits whose 1e-16 target the solver reaches before it stops
    assert all(0 <= row["after_pct"] < 100 for row in rows)
    unreached = rows[0] | {"id": "synthetic/linear/9999", "after_pct": None}
    table = summarise([*rows, unreached]).splitlines()
    assert [line.split("|")[1].strip() for line in table[2:]] == [
        "synthetic/exp",
        "synthetic/linear",
        "all",
    ]
    assert table[-1].split("|")[2].strip() == "3" and table[-1].split("|")[-2].strip() == "2"
