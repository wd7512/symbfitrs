"""Turn an experiment config into a flat list of ``Problem``s."""

from __future__ import annotations

import numpy as np

from ..experiment import (
    EcoliGrowthDataset,
    ExperimentConfig,
    FitBenchmarkingDataset,
    ImpedanceDataset,
    MghDataset,
    NistDataset,
    NoiseAuditDataset,
    PstrDataset,
    SageFitDataset,
    ShapesDataset,
    SoilRetentionDataset,
    Stringer2019Dataset,
    SyntheticDataset,
    XpsDataset,
)
from ..problem import Problem
from . import (
    ecoli_growth,
    fitbenchmarking,
    impedance,
    mgh,
    nist,
    noise_audit,
    pstr_investment,
    sagefit,
    shapes,
    soil_retention,
    stringer2019,
    synthetic,
    xps_spectra,
)


def build_problems(cfg: ExperimentConfig, rng: np.random.Generator) -> list[Problem]:
    builders = {
        EcoliGrowthDataset: ecoli_growth.build,
        SyntheticDataset: synthetic.build,
        ShapesDataset: shapes.build,
        NoiseAuditDataset: noise_audit.build,
        NistDataset: nist.build,
        MghDataset: mgh.build,
        SageFitDataset: sagefit.build,
        FitBenchmarkingDataset: fitbenchmarking.build,
        Stringer2019Dataset: stringer2019.build,
        SoilRetentionDataset: soil_retention.build,
        PstrDataset: pstr_investment.build,
        XpsDataset: xps_spectra.build,
        ImpedanceDataset: impedance.build,
    }
    problems: list[Problem] = []
    for ds in cfg.datasets:
        problems += builders[type(ds)](ds, rng)
    if len({p.pid for p in problems}) != len(problems):
        raise ValueError("duplicate problem ids: give datasets unique names")
    return problems


__all__ = ["build_problems"]
