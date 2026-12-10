"""The gate workload (``bench/gate/workload.py``): pinned, and the solved rule.

Carried over from the Tier gate's tests at the cutover: the workload is the former Tier 3
list, unchanged.
"""

from pathlib import Path

import pytest

from bench.gate import workload
from bench.gate.workload import WORKLOAD_SHA256, build_workload, canonical, solved

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external"
REQUIRED = (
    EXTERNAL / "nist" / "Misra1a.dat",
    EXTERNAL / "fitbenchmarking" / "examples" / "benchmark_problems",
    EXTERNAL / "stringer2019" / "gratings.npz",
)
requires_data = pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED),
    reason="the workload builder needs data/external; run python -m bench.fetch",
)


@requires_data
def test_workload_is_pinned():
    assert canonical(build_workload()) == WORKLOAD_SHA256


def test_build_rejects_an_unpinned_workload(monkeypatch):
    monkeypatch.setattr(workload, "_cases", lambda: list(workload._reproducers())[:1])
    with pytest.raises(ValueError, match="gate workload changed"):
        build_workload()


def _case():
    return {"id": "a", "target_loss": 1e-7, "truth": [1.0], "param_tol": 1e-4}


def _record(loss, **fields):
    return {
        "loss": loss,
        "parameter_error": 0.0,
        "status": "stalled",
        "finite_params": True,
        **fields,
    }


def test_solved_requires_loss_and_parameter_recovery():
    case = _case()
    assert solved(case, _record(0.0, status="deadline"))
    assert not solved(case, _record(1.0, status="converged"))
    assert not solved(case, _record(0.0, parameter_error=0.1))
    assert not solved(case, _record(None))
    assert not solved(case, _record(0.0, status="failure"))
    assert not solved(case, _record(0.0, finite_params=False))
    assert solved(case | {"truth": None}, _record(0.0, parameter_error=None))
