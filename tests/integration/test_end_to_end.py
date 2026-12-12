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
