"""Pinned observations and deterministic, explicitly held-out fitting problems."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from bench.models import SymbolicModel
from bench.problem import Problem

DATA = Path(__file__).parent / "data"
SHA256 = {
    "iceland.csv": "88ed42aca7d6af30735d6cec1028240b32a3114fb7fd076631804409d53262a8",
    "norfolk.csv": "58ccabc28f9fbc7596c11891b3225524bc6075448d50d2e782a4ca7eecc2528e",
    "penguins.csv": "144b2ae70212f365d668c1e0238bcc245ef60bfeb7072956241a2f20136a6b76",
    "pentenenitrile.csv": "671d95a1e8110f206ef7283b6738c7c2198daf44eb79b1371a7c4bf11217a619",
}


def load_rows(name: str, data_dir: Path = DATA) -> list[dict]:
    raw = (data_dir / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256[name]:
        raise ValueError(f"{name}: snapshot checksum mismatch")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


@dataclass(frozen=True)
class HoldoutCase:
    problem: Problem  # training rows only; no certified target or truth
    test_model: SymbolicModel
    test_y: np.ndarray
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    unit: str


def _case(domain, curve, name, expr, params, p0, x, y, ids, held_out, unit):
    train = ~held_out
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f"{domain}/{curve}: non-finite input")
    if len(set(ids)) != len(ids) or train.sum() <= len(params) or not held_out.any():
        raise ValueError(f"{domain}/{curve}: invalid split")
    pid = f"real_data/{domain}/{curve}/{name}"
    model = SymbolicModel(name, expr, params, ["x"], x[train])
    test_model = SymbolicModel(name, expr, params, ["x"], x[held_out])
    problem = Problem(
        pid,
        domain,
        name,
        curve,
        model,
        y[train],
        {"default": np.array(p0, dtype=float)},
        loss_norm="mse",
    )
    ids = np.asarray(ids)
    return HoldoutCase(
        problem, test_model, y[held_out], tuple(ids[train]), tuple(ids[held_out]), unit
    )


def _numeric(rows, key):
    return np.array([float(row[key]) for row in rows])


def physics():
    rows = load_rows("norfolk.csv")
    ids = [row["utc"] for row in rows]
    start = datetime(2015, 1, 1, tzinfo=UTC)
    if [datetime.fromisoformat(i.replace("Z", "+00:00")) for i in ids] != [
        start + timedelta(hours=h) for h in range(336)
    ]:
        raise ValueError("Norfolk snapshot must contain every hour in the fixed window")
    x = np.arange(len(rows), dtype=float)  # hours
    y = _numeric(rows, "height_m")
    hold = x >= 240  # Jan 11--14
    offset = float(y[~hold].mean())
    # M2 (principal lunar semidiurnal), K1 (lunisolar diurnal).
    m2, k1 = np.deg2rad([28.9841042, 15.0410686])
    expr = f"a+b*cos({m2}*x)+c*sin({m2}*x)"
    yield _case(
        "physics", "norfolk", "m2", expr, ["a", "b", "c"], [offset, 0.1, 0.1], x, y, ids, hold, "m"
    )
    yield _case(
        "physics",
        "norfolk",
        "m2_k1",
        expr + f"+d*cos({k1}*x)+e*sin({k1}*x)",
        ["a", "b", "c", "d", "e"],
        [offset, 0.1, 0.1, 0.1, 0.1],
        x,
        y,
        ids,
        hold,
        "m",
    )


def chemistry():
    rows = load_rows("pentenenitrile.csv")
    t = _numeric(rows, "temperature_K")
    p = _numeric(rows, "pressure_kPa")
    if np.any(p <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError("expected positive pressure and increasing temperatures")
    x = t / 300
    y = np.log(p)
    ids = [row["temperature_K"] for row in rows]
    hold = np.arange(len(rows)) % 5 == 2  # interior interpolation, no repeated temperatures
    for name, expr, params, p0 in [
        ("clausius_clapeyron", "a-b/x", ["a", "b"], [15, 13]),
        ("antoine", "a-b/(x+c)", ["a", "b", "c"], [15, 13, 0]),
    ]:
        yield _case(
            "chemistry", "pentenenitrile", name, expr, params, p0, x, y, ids, hold, "ln(P/kPa)"
        )


def biology():
    rows = load_rows("penguins.csv")
    for species in ("Adelie", "Chinstrap", "Gentoo"):
        selected = [
            row
            for row in rows
            if row["species"] == species and row["flipper_mm"] != "NA" and row["mass_g"] != "NA"
        ]
        ids = [row["source_row"] for row in selected]
        x = _numeric(selected, "flipper_mm") / 200
        y = _numeric(selected, "mass_g") / 1000
        hold = np.arange(len(selected)) % 5 == 4
        center = float(y[~hold].mean())
        for name, expr, p0 in [
            ("linear", "a+b*(x-1)", [center, 1]),
            ("power", "a*x**b", [center, 1]),
        ]:
            yield _case(
                "biology", species.lower(), name, expr, ["a", "b"], p0, x, y, ids, hold, "kg"
            )


def geography():
    rows = load_rows("iceland.csv")
    years = _numeric(rows, "year")
    if not np.array_equal(years, np.arange(1980, 2021)):
        raise ValueError("Iceland snapshot must contain 1980--2020")
    x = (years - 1980) / 10  # decades
    y = _numeric(rows, "population") / 1000  # thousands of people
    ids = [row["year"] for row in rows]
    hold = years >= 2011
    for name, expr, p0 in [
        ("linear", "a+b*x", [y[0], 10]),
        ("log_linear", "a*exp(b*x)", [y[0], 0.05]),
    ]:
        yield _case(
            "geography", "iceland", name, expr, ["a", "b"], p0, x, y, ids, hold, "thousand people"
        )


def build_cases() -> list[HoldoutCase]:
    cases = [*physics(), *chemistry(), *biology(), *geography()]
    if len({c.problem.pid for c in cases}) != len(cases):
        raise ValueError("duplicate real-data problem IDs")
    return cases
