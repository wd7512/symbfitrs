"""Map cases from a scored comparison (PR #236): independent capped calls with one objective per
problem (recovery, fixed reference loss or best found).

A case is one (suite, problem, start, solver). It passes a target when the call at the final
cap passes it. Its time is that call's elapsed time: every cap starts a fresh call, so a
passing call's elapsed time is the time the solver needed to converge to that answer.

    uv run python -m bench.competitive extract RESULTS_DIR OUT.csv.gz
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .experiments import CASE_COLS as BASE_COLS

COLUMNS = ["problem", "dataset", "model", "p", "m", "solver", "start", "budget_ms", "objective",
           "outcome", "elapsed_ms", "loose", "strict"]  # fmt: skip
# The register's case columns, with the #236 objective after the model.
CASE_COLS = [*BASE_COLS[:3], "objective", *BASE_COLS[3:]]
# A scored outcome as the map counts it: unsupported leaves the denominator, a crash or an
# invalid answer is an error, and every other call (deadline, late, missing) simply did not pass.
OUTCOME = {"unsupported": "unsupported", "failure": "error", "invalid parameters": "error",
           "invalid loss": "error"}  # fmt: skip


def cases(checkpoints: Path, suites: dict[str, str]) -> pd.DataFrame:
    """``suites`` maps a comparison dataset to the suite name the taxonomy matches on."""
    d = pd.read_csv(checkpoints, usecols=COLUMNS, low_memory=False)
    final = d[d.budget_ms == d.budget_ms.max()].copy()
    unknown = sorted(set(final.dataset) - set(suites))
    if unknown:
        raise ValueError(f"no suite for datasets {unknown}: add them to [datasets]")
    final["suite"] = final.dataset.map(suites)
    final["outcome"] = final.outcome.map(OUTCOME).fillna("ran")
    for level in ("loose", "strict"):
        passed = final[level].astype(str).str.lower().eq("true")
        final[f"ttt_{level}"] = final.elapsed_ms.where(passed, np.nan)
    return final[CASE_COLS].sort_values(["suite", "problem", "start", "solver"])


def write(frame: pd.DataFrame, out: Path) -> None:
    text = frame.to_csv(index=False, float_format="%.4g", lineterminator="\n")
    with out.open("wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as fh:
        fh.write(text.encode())  # no name or time in the header: byte-identical reruns
