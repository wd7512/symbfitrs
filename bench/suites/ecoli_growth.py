"""Raw OD growth curves, one randomly selected eligible replicate per condition."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..models import SymbolicModel
from ..problem import Problem

EQUATIONS = {
    "logistic": "b + a/(1 + exp(-exp(s)*(x-c)))",
    "gompertz": "b + a*exp(-exp(-exp(s)*(x-c)))",
}


def load_curves(path):
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run bench.fetch_ecoli (see bench/ECOLI.md)")
    with np.load(path, allow_pickle=False) as data:
        labels, conditions, rounds = (data[k] for k in ("labels", "conditions", "rounds"))
        offsets, times, od = (data[k] for k in ("offsets", "times", "od"))
    problems = []
    if len(labels) != len(conditions) or len(labels) != len(rounds):
        problems.append("label/condition/round length mismatch")
    if len(labels) != len(set(labels)):
        problems.append("duplicate curve labels")
    if len(offsets) != len(labels) + 1:
        problems.append("offsets length mismatch")
    elif offsets[0] != 0 or offsets[-1] != len(times):
        problems.append("offsets do not span the points")
    if len(times) != len(od):
        problems.append("times/od length mismatch")
    if len(offsets) > 1 and np.any(np.diff(offsets) < 0):
        problems.append("offsets decrease")
    if problems:
        raise ValueError(f"Invalid growth archive: {'; '.join(problems)}")
    curves = {}
    for i, label in enumerate(labels):
        x = times[offsets[i] : offsets[i + 1]]
        y = od[offsets[i] : offsets[i + 1]]
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        if np.unique(x).size < 8 or np.ptp(y) <= 0:
            continue
        order = np.argsort(x, kind="stable")
        curves[str(label)] = (str(conditions[i]), str(rounds[i]), x[order], y[order])
    if not curves:
        raise ValueError("No eligible measured growth curves")
    return curves


def build(spec, rng: np.random.Generator):
    curves = load_curves(spec.path)
    groups = defaultdict(list)
    for label, (condition, _, _, _) in sorted(curves.items()):
        groups[condition].append(label)
    conditions = sorted(groups)
    indices = np.sort(
        rng.choice(len(conditions), min(len(conditions), spec.max_conditions), replace=False)
    )
    out = []
    for i in indices:
        condition = conditions[i]
        label = groups[condition][rng.integers(len(groups[condition]))]
        _, round_id, x, y = curves[label]
        b = float(np.min(y))
        a = float(np.ptp(y))
        c = float(x[np.argmin(np.abs(y - (b + 0.5 * a)))])
        span = float(np.ptp(x))
        s = float(np.log(4.0 / span))
        for name, expr in EQUATIONS.items():
            model = SymbolicModel(name, expr, ["b", "a", "c", "s"], ["x"], x, linear=["b", "a"])
            out.append(
                Problem(
                    pid=f"{spec.name}/{name}/{label}",
                    dataset=spec.name,
                    model_name=name,
                    curve=label,
                    model=model,
                    y=y,
                    starts={
                        "estimate": np.array([b, a, c, s]),
                        "displaced": np.array([b, 0.5 * a, c + span / 4, s - 1]),
                    },
                    objective="competitive",
                    loss_norm=spec.loss_norm,
                    tags={"condition_id": condition, "round": round_id},
                )
            )
    return out
