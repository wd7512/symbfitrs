"""R5 experiment: the budget walk stops at the first fit that is not killed."""

from bench.competitive.experiments import r5_ram_cap


def test_walk_stops_after_first_survivor(monkeypatch):
    seen = []

    def fake(case, solver, prefix):
        seen.append(prefix[0])
        killed = prefix[0] < 512
        row = dict(
            outcome="error" if killed else "ran", ttt_strict="" if killed else "1.0", rss_mib="1"
        )
        return row, "no child result" if killed else ""

    monkeypatch.setattr(r5_ram_cap.r1_dense, "run_one", fake)
    case = dict(family="tanh_sin", p=50, n=200, seed=0)
    rows = r5_ram_cap.walk(case, "symbfitrs", "test", lambda mib: [mib], [128, 256, 512, 1024])
    assert seen == [128, 256, 512]
    assert [r["outcome"] for r in rows] == ["oom", "oom", "ran"]


def test_grid_quick_is_small():
    cases, solvers, budgets = r5_ram_cap.grid(quick=True)
    assert len(cases) * len(solvers) * len(budgets) <= 6
