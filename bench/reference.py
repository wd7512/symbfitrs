"""Predeclared scientific targets. The gate keeps its own calibrated tolerances."""

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Objective = Literal["recovery", "fixed", "competitive"]
LEVELS = ("loose", "strict")
TITLES = {
    "recovery": "1 · Parameter recovery",
    "fixed": "2 · Fixed reference loss",
    "competitive": "3 · Experiment best-found loss (uncertified)",
}


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    # Pairs in loose, strict order. Absolute coefficients multiply the problem scale.
    relative: tuple[float, float] = (1e-2, 1e-6)
    absolute: tuple[float, float] = (1e-8, 1e-12)
    reason: str = Field(
        min_length=1, default="Numerical fallback in scaled units, docs/benchmarks.md"
    )

    @model_validator(mode="after")
    def ordered(self):
        for loose, strict in (self.relative, self.absolute):
            if not 0 <= strict <= loose:
                raise ValueError("require loose >= strict >= 0")
        return self


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    objective: Objective
    source: str = Field(min_length=1)
    certified: bool = False
    fixed_loss: float | None = Field(default=None, ge=0)
    truth: tuple[float, ...] | None = None
    symmetry: Literal[
        "identity",
        "exp_mixture",
        "sin_mixture",
        "width",
        "chirp",
        "carrier",
        "ridge",
        "interaction",
        "hill",
        "phase",
    ] = "identity"
    scale: tuple[float, ...]
    policy: Policy

    @model_validator(mode="after")
    def consistent(self):
        recovery = self.objective == "recovery"
        if recovery != bool(self.truth) or (self.objective == "fixed") != (
            self.fixed_loss is not None
        ):
            raise ValueError("reference does not match objective")
        if (
            not recovery
            and self.symmetry != "identity"
            or self.certified
            and self.fixed_loss is None
        ):
            raise ValueError("inapplicable reference metadata")
        if self.truth is not None:
            dims = {
                "width": (4, 5),
                "ridge": (6,),
                "hill": (4,),
                "chirp": (4,),
                "carrier": (4,),
                "interaction": (4,),
                "phase": (4,),
            }
            if self.symmetry in dims and len(self.truth) not in dims[self.symmetry]:
                raise ValueError("wrong parameter count for symmetry")
            if self.symmetry.endswith("_mixture") and len(self.truth) < 2:
                raise ValueError("mixture needs whole terms")
        if len(self.scale) != len(self.truth or (1,)) or min(self.scale) <= 0:
            raise ValueError("expected one positive scale per target coordinate")
        return self

    def effective(self):
        return {
            level: {"atol": (np.array(self.scale) * a).tolist(), "rtol": r}
            for level, a, r in zip(LEVELS, self.policy.absolute, self.policy.relative, strict=True)
        }
