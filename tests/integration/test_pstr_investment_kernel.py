"""Reference kernel tests using synthetic arrays, not empirical evidence."""

import numpy as np
import pytest

from bench.suites.pstr_investment import design, within


def test_within_transform():
    groups = np.array([0, 1, 0, 1])
    values = np.array([[1.0, 2.0], [8.0, 1.0], [3.0, 4.0], [4.0, 5.0]])
    out = within(values, groups)
    np.testing.assert_allclose(out, [[-1, -1], [2, -2], [1, 1], [-2, 2]])
    np.testing.assert_allclose(within(out, groups), out)


def test_pstr_design():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(42, 17))
    groups = np.repeat(np.arange(3), 14)
    q = x[:, 13]
    cols = [13, 14, 15, 16]
    a = design(x, groups, q, cols, [])
    b = design(x, groups, q, cols, [np.log(2), 0.5])
    g = 1 / (1 + np.exp(-2 * (q - 0.5)))
    expected = within(x[:, cols] * g[:, None], groups)
    assert a.shape == (42, 17)
    assert b.shape == (42, 21)
    np.testing.assert_allclose(b[:, :17], a)
    np.testing.assert_allclose(b[:, 17:], expected)
    assert b.shape[1] + 2 == 23
    for group in range(3):
        np.testing.assert_allclose(b[groups == group].mean(axis=0), 0, atol=1e-14)


def test_exact_contrast_export():
    import symbfitrs
    from bench.fitter.export import symbolic_form
    from bench.suites.pstr_investment import contrast_model

    rng = np.random.default_rng(42)
    x = rng.normal(size=(42, 17))
    groups = np.tile(np.arange(3), 14)
    q = x[:, 13]
    y = rng.normal(size=42)
    cols = [13, 14, 15, 16]
    for nonlinear in (False, True):
        model, target = contrast_model(x, y, groups, q, cols, nonlinear)
        assert model.m == 39
        assert model.p == (23 if nonlinear else 17)
        assert model.n_linear == (21 if nonlinear else 17)
        expr, variables, names, data = symbolic_form(model)
        native = symbfitrs.compile(expr, variables, names)
        for _ in range(3):
            theta = rng.normal(size=model.p)
            z = theta[-2:] if nonlinear else []
            beta = theta[:-2] if nonlinear else theta
            ref = design(x, groups, q, cols, z) @ beta - within(y, groups)
            pred = model.predict(theta)
            np.testing.assert_allclose(np.mean((pred - target) ** 2), np.mean(ref**2), rtol=2e-13)
            np.testing.assert_allclose(native.predict(data, theta), pred, rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(
                native.jacobian(data, theta), model.jacobian(theta), rtol=1e-9, atol=1e-10
            )


def test_kernel_error_paths():
    import pytest

    from bench.suites.pstr_investment import design, predict, within

    x = np.ones((6, 3))
    groups = np.array([0, 0, 0, 1, 1, 1])
    q = np.ones(6)
    with pytest.raises(ValueError, match="1-D or 2-D"):
        within(np.ones((2, 2, 2)), np.array([0, 1]))
    with pytest.raises(ValueError, match="one label per row"):
        within(x, np.array([0, 1]))
    with pytest.raises(ValueError, match="log gamma"):
        design(x, groups, q, [0], [1.0])
    with pytest.raises(ValueError, match="finite"):
        bad = x.copy()
        bad[0, 0] = np.inf
        design(bad, groups, q, [0], [])
    for bad_cols in ([99], [-1], [0, 0], ["a"]):
        with pytest.raises(ValueError, match="transition columns"):
            design(x, groups, q, bad_cols, [0.0, 0.0])
    with pytest.raises(ValueError, match="linear coefficients"):
        predict(x, groups, q, [0], [], np.ones(2))


def test_within_ols_equals_firm_dummy_ls():
    rng = np.random.default_rng(3)
    firms, periods, d = 5, 8, 4
    x = rng.normal(size=(firms * periods, d))
    groups = np.repeat(np.arange(firms), periods)
    beta_true = np.array([1.0, -2.0, 0.5, 3.0])
    y = x @ beta_true + np.repeat(rng.normal(size=firms) * 10, periods)
    from bench.suites.pstr_investment import design, within

    beta_within, *_ = np.linalg.lstsq(
        design(x, groups, x[:, 0], [], []), within(y, groups), rcond=None
    )
    dummies = np.zeros((len(y), firms))
    dummies[np.arange(len(y)), groups] = 1.0
    beta_dummy, *_ = np.linalg.lstsq(np.column_stack((x, dummies)), y, rcond=None)
    np.testing.assert_allclose(beta_within, beta_dummy[:d], rtol=1e-10, atol=1e-10)


def test_contrast_jacobian_matches_finite_differences():
    from bench.suites.pstr_investment import contrast_model

    rng = np.random.default_rng(11)
    groups = np.tile(np.arange(3), 5)
    x = rng.normal(size=(15, 4))
    y = rng.normal(size=15)
    model, _ = contrast_model(x, y, groups, x[:, 0], [0, 1], nonlinear=True)
    theta = rng.normal(size=model.p) * 0.3
    analytic = model.jacobian(theta)
    eps = 1e-6
    fd = np.column_stack(
        [
            (model.predict(theta + eps * e) - model.predict(theta - eps * e)) / (2 * eps)
            for e in np.eye(model.p)
        ]
    )
    np.testing.assert_allclose(analytic, fd, rtol=1e-4, atol=1e-6)


def test_fetcher_parse_and_prepared():
    import pytest

    from bench.fetch_pstr import parse_invest, prepared_csv

    text = "\n".join(" ".join(["0.1"] * 4) for _ in range(15)) + "\n"
    data = parse_invest(text)
    assert data.shape == (15, 4)
    lines = prepared_csv(data).decode().splitlines()
    assert lines[0] == "firm_id,year,inva,vala,debta,cfa"
    assert lines[1].startswith("0,1973,") and lines[-1].startswith("0,1987,")
    with pytest.raises(ValueError, match="4 columns"):
        parse_invest("1 2 3\n")
    with pytest.raises(ValueError, match="non-numeric"):
        parse_invest("a b c d\n")
    with pytest.raises(ValueError, match="not a multiple"):
        prepared_csv(np.ones((7, 4)))


def _write_panel(tmp_path, firms=4):
    rows = ["firm_id,year,inva,vala,debta,cfa"]
    for f in range(firms):
        for t, year in enumerate(range(1973, 1988)):
            rows.append(f"{f},{year},{f + t * 0.01:.4f},{1 + t:.4f},{2 + t:.4f},{3 + t:.4f}")
    path = tmp_path / "panel.csv"
    path.write_text("\n".join(rows) + "\n")
    return path


def test_load_panel_construction_and_errors(tmp_path):
    import pytest

    from bench.suites.pstr_investment import load_panel

    with pytest.raises(FileNotFoundError, match="fetch_pstr"):
        load_panel(tmp_path / "missing.csv")
    path = _write_panel(tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        load_panel(path, sha256="0" * 64)
    y, x, groups, q, cols = load_panel(path)
    assert len(y) == 4 * 14 and x.shape == (56, 16) and cols == [13, 14, 15]
    assert y[0] == pytest.approx(0.01)  # inva 1974
    assert x[0, 13] == pytest.approx(1.0)  # vala lagged from 1973
    assert x[0, :13].sum() == 0.0  # 1974 is the omitted dummy year
    assert x[1, 0] == 1.0  # 1975 dummy
    assert q[0] == pytest.approx(1.0)
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="columns"):
        load_panel(bad)


def test_build_folds_deterministic(tmp_path):
    import numpy as np

    from bench.experiment import ExperimentConfig, PstrDataset
    from bench.suites import build_problems

    path = _write_panel(tmp_path, firms=6)
    cfg = ExperimentConfig(
        name="t",
        datasets=[PstrDataset(kind="pstr_investment", path=path, n_folds=3)],
    )
    first = build_problems(cfg, np.random.default_rng(5))
    second = build_problems(cfg, np.random.default_rng(5))
    assert [p.pid for p in first] == [p.pid for p in second]
    assert len(first) == 6
    assert sorted(p.p for p in first) == [16, 16, 16, 21, 21, 21]
    assert all(p.m == 2 * 13 for p in first)
    for p in first:
        assert all(np.isfinite(p.loss_at(s)) for s in p.starts.values())
        if p.model_name == "fixed_effects":
            # Reference optimisation: OLS start is the exact given reference.
            assert p.objective == "fixed"
            np.testing.assert_allclose(p.fitted_params, p.starts["estimate"])
            assert p.ref_loss == pytest.approx(p.loss_at(p.starts["estimate"]))
        else:
            assert p.objective == "competitive"
        if p.model_name == "pstr":
            # Conditional-OLS starts: regime coefficients are generally
            # nonzero and the (s, c) Jacobian columns do not vanish.
            names = p.model.param_names
            for start in p.starts.values():
                assert np.any(np.abs(start[[names.index(f"d{j}") for j in range(3)]]) > 1e-12)
                jac = p.model.jacobian(start)
                assert np.linalg.norm(jac[:, names.index("s")]) > 0
                assert np.linalg.norm(jac[:, names.index("c")]) > 0


def test_deterministic_ols_matches_svd_on_full_rank_panel():
    from bench.suites._det import ols

    rng = np.random.default_rng(204)
    groups = np.repeat(np.arange(70), 14)
    x = rng.normal(size=(len(groups), 16))
    q = x[:, 13]
    target = within(rng.normal(size=len(groups)), groups)
    for transition in ([], [0.15, -0.1]):
        matrix = design(x, groups, q, [13, 14, 15], transition)
        beta, *_ = np.linalg.lstsq(matrix, target, rcond=None)
        np.testing.assert_allclose(ols(matrix, target), beta, rtol=1e-10, atol=1e-12)
