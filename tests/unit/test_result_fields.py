import dataclasses

import numpy as np

from symbfitrs import FitResult, _result


def test_result_sets_every_dataclass_field():
    raw = (["a"], [1.5], 0.25, "converged", "", "ftol", (3, 0.1, 2, 0, None))
    built = _result(raw)
    expected = FitResult(("a",), np.asarray([1.5]), 0.25, "converged", "", 3, 0.1, 2, 0, None, "ftol")
    assert set(vars(built)) == {f.name for f in dataclasses.fields(FitResult)}
    assert repr(built) == repr(expected) and built.reason == "ftol" and built["a"] == 1.5
