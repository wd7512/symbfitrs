"""The denominator is fixed before fitting, including non-exportable problems."""

import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from uuid import uuid4

import numpy as np


def data_digest(pb):
    """Abscissas, observations, weights and starts: what a rebuilt problem must reproduce."""
    digest = hashlib.sha256()
    for vector in (getattr(pb.model, "x", None), pb.y, pb.weights, *pb.starts.values()):
        if vector is not None:
            digest.update(np.asarray(vector, dtype="<f8").tobytes())
    return digest.hexdigest()


def schedule(problems):
    rows = []
    for pb in problems:
        if not pb.starts:
            raise ValueError(f"{pb.pid}: no starts")
        rows.append({**pb.metadata(), "starts": list(pb.starts), "data_sha256": data_digest(pb)})
    if not rows or len({r["problem"] for r in rows}) != len(rows):
        raise ValueError("require nonempty schedule with unique problems")
    return rows


def versions():
    result = {}
    for name in (
        "numpy",
        "scipy",
        "lmfit",
        "iminuit",
        "jax",
        "optimistix",
        "pyceres",
        "torch",
        "symbfitrs",
        "varpropy",
    ):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            continue
    return result


def plan(problems, run_id=None):
    rows = schedule(problems)
    encoded = json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    return {
        "protocol": "independent-capped-v1",
        "run_id": run_id or uuid4().hex,
        "schedule": rows,
        "versions": versions(),
        "schedule_sha256": hashlib.sha256(encoded).hexdigest(),
    }
