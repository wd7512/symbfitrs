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
    for i, ds in enumerate(cfg.datasets):
        if i in cfg.suite_seeds:
            rng = np.random.default_rng(cfg.suite_seeds[i])
        problems += builders[type(ds)](ds, rng)
    if len({p.pid for p in problems}) != len(problems):
        raise ValueError("duplicate problem ids: give datasets unique names")
    policies = {
        (d, obj): policy for d, entries in cfg.policies.items() for obj, policy in entries.items()
    }
    if unknown := policies.keys() - {(p.dataset, p.objective) for p in problems}:
        raise ValueError(f"unused policies: {unknown}")
    for pb in problems:
        pb.policy = policies.get((pb.dataset, pb.objective), pb.policy)
    return problems


__all__ = ["build_problems"]
