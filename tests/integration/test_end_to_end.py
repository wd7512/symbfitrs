import pytest

from bench import cli


@pytest.mark.xdist_group("cargo-and-benchmark")
@pytest.mark.parametrize("config", ["quick"])
def test_run_writes_a_report_and_plot(root, tmp_path, monkeypatch, config):
    monkeypatch.chdir(root)  # the worker subprocess imports bench from here
    cli.main(["run", config, "--out", str(tmp_path)])
    summary = (tmp_path / "summary.md").read_text()
    assert "scipy_trf" in summary and "scipy_lm" in summary
    for obj in ("fixed", "recovery"):
        for kind in ("time", "dataset", "p", "error"):
            assert (tmp_path / f"{obj}_{kind}.png").stat().st_size > 0
    assert (tmp_path / "manifest.json").exists()
    assert not list(tmp_path.glob("competitive_*.png"))

    import pandas as pd

    rows = pd.read_csv(tmp_path / "checkpoints.csv")
    keys = ["solver", "problem", "start", "budget_ms"]
    assert not rows.duplicated(keys).any()
    assert set(rows.budget_ms) == {1, 5, 10, 25}
    assert len(rows) == rows.solver.nunique() * 9 * 2 * 4
    assert not rows.outcome.eq("missing").any()
    sensitivity = pd.read_csv(tmp_path / "sensitivity.csv")
    groups = ["objective", "solver", "budget_ms", "dataset"]
    for level in ["strict", "loose"]:
        table = sensitivity.pivot(index=groups, columns="tolerance_multiplier", values=level)
        assert (table[0.1] <= table[1]).all() and (table[1] <= table[10]).all()
        expected = rows.groupby(groups + ["problem"])[level].mean().groupby(level=groups).mean()
        pd.testing.assert_series_equal(table[1], expected, check_names=False)
