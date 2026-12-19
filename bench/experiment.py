"""Experiment configuration (TOML), validated with pydantic.

One experiment = baseline/budget settings + a list of suites. See ``bench/configs/``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import config as defaults
from .baselines import BASELINES, available_baselines
from .reference import Objective, Policy


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SyntheticDataset(_Strict):
    kind: Literal["synthetic"]
    name: str = "synthetic"
    families: list[str] = list(defaults.FAMILIES)
    param_counts: list[int] = list(defaults.PARAM_COUNTS)
    near_scale: float = defaults.NEAR_SCALE
    n_curves: int = 1  # independent curves (true parameters) per family x p
    loss_norm: Literal["mean_square", "variance", "sum_of_squares", "mse"] = "mean_square"


class ShapesDataset(_Strict):
    """Fixed-size equations with seeded parameter and start draws."""

    kind: Literal["shapes"]
    n_curves: int = Field(default=1, ge=1)


class NoiseAuditDataset(_Strict):
    """Synthetic noise-robustness audit: gate equation families x noise types x scales."""

    kind: Literal["noise_audit"]
    name: str = "noise_audit"
    families: list[str] = list(defaults.NOISE_AUDIT_FAMILIES)
    noise_types: list[str] = list(defaults.NOISE_AUDIT_TYPES)
    scales: list[float] = list(defaults.NOISE_AUDIT_SCALES)
    sizes: list[int] = list(defaults.NOISE_AUDIT_SIZES)
    n_curves: int = Field(default=1, ge=1)


class NistDataset(_Strict):
    """NIST StRD nonlinear regression (.dat files with certified values)."""

    kind: Literal["nist"]
    name: str = "nist"
    path: Path  # directory with the 27 .dat files (uv run -m bench.prepare)
    problems: list[str] | Literal["all"] = "all"
    loss_norm: Literal["mean_square", "variance", "sum_of_squares", "mse"] = "mean_square"


class MghDataset(_Strict):
    """More, Garbow & Hillstrom (1981) unconstrained least-squares test problems."""

    kind: Literal["mgh"]
    name: str = "mgh"
    problems: list[str] | Literal["all"] = "all"
    scales: list[float] = [1.0, 10.0, 100.0]  # starts: x0, 10 x0, 100 x0 (MGH convention)


class SageFitDataset(_Strict):
    """SAGE-Fit Structure-Progress Bank: 20 problems x 10 candidate equations."""

    kind: Literal["sagefit_spb"]
    name: str = "spb"
    path: Path  # root of the CAS-CLab/SAGE-Fit checkout
    split: Literal["train", "test", "ood_test"] = "train"
    max_problems: int | None = None
    random_starts: int = 0  # extra uniform starts in [-2, 2] besides the cold start (ones)
    loss_norm: Literal["mean_square", "variance", "sum_of_squares", "mse"] = "variance"


class FitBenchmarkingDataset(_Strict):
    """FitBenchmarking problem definition files whose Mantid functions are reimplemented here."""

    kind: Literal["fitbenchmarking"]
    name: str = "fitbenchmarking"
    path: Path  # fitbenchmarking/examples/benchmark_problems
    sets: list[str]  # sub-folders, e.g. ["Neutron", "Muon", "simple_tests"]
    use_errors: bool = True  # weighted least squares with the data's error column
    loss_norm: Literal["mean_square", "variance", "sum_of_squares", "mse"] = "mean_square"


class Stringer2019Dataset(_Strict):
    """Stringer et al. (2019) V1 gratings cells x candidate tuning equations (reference = best
    found)."""

    kind: Literal["stringer2019_gratings"]
    name: str = "stringer2019"
    path: Path  # gratings.npz from uv run -m bench.prepare
    max_cells: int | None = None  # None = all cells
    cell_sample: Literal["first", "random"] = "random"
    equations: list[str] | Literal["all"] = "all"
    n_perturbed: int = 1  # extra starts: estimate + perturb_scale * max(|theta|, 0.1) * N(0, 1)
    perturb_scale: float = 0.5
    loss_norm: Literal["mean_square", "variance", "sum_of_squares", "mse"] = "mse"


class SoilRetentionDataset(_Strict):
    """Hohenbrink et al. (2023), measured soil water retention curves."""

    kind: Literal["soil_retention"]
    name: str = "soil_retention"
    path: Path  # original RetMeas.csv, see bench/fixtures/README.md
    max_samples: int | None = Field(default=100, ge=1)
    # Term weight of WP4 (dewpoint) points in the squared loss; HyProp points weigh 1.
    # The paper weights dewpoint retention points 10x because they are ~1% of rows.
    wp4_weight: float = Field(default=10.0, gt=0)
    sha256: str | None = None  # optional digest of the downloaded source file
    loss_norm: Literal["mean_square", "variance", "sum_of_squares", "mse"] = "mse"


class XpsDataset(_Strict):
    """Measured XPS spectra with competing peak-decomposition models."""

    kind: Literal["xps_spectra"]
    name: str = "xps_spectra"
    path: Path
    peak_counts: list[int] = Field(default_factory=lambda: [1, 2, 3, 4, 6, 8])
    max_spectra: int = Field(default=7, ge=1)  # one per core region by default (stratified)
    loss_norm: Literal["mean_square", "variance", "sum_of_squares", "mse"] = "mean_square"

    @field_validator("peak_counts")
    @classmethod
    def _valid_counts(cls, v):
        if not v or len(set(v)) != len(v) or any(k < 1 or k > 12 for k in v):
            raise ValueError("peak_counts must be distinct integers in [1, 12]")
        return v


class EcoliGrowthDataset(_Strict):
    """Measured E. coli growth trajectories, grouped by experimental condition."""

    kind: Literal["ecoli_growth"]
    name: str = "ecoli_growth"
    path: Path
    max_conditions: int = Field(default=20, ge=1)
    loss_norm: Literal["mean_square", "variance", "sum_of_squares", "mse"] = "mse"


class PstrDataset(_Strict):
    """Hansen (1999) investment panel, PSTR specification (observational)."""

    kind: Literal["pstr_investment"]
    name: str = "pstr_investment"
    path: Path
    sha256: str | None = None  # optional digest of the prepared panel CSV
    n_folds: int = Field(default=8, ge=1)
    loss_norm: Literal["mean_square", "variance", "sum_of_squares", "mse"] = "mse"


class ImpedanceDataset(_Strict):
    """Measured impedance spectra: fixed and free relaxation times."""

    kind: Literal["impedance"]
    name: str = "impedance"
    path: Path
    relaxation_counts: list[int] = Field(default_factory=lambda: [1, 2, 4, 6, 8, 10])

    @field_validator("relaxation_counts")
    @classmethod
    def _valid_relaxations(cls, v):
        if not v or len(set(v)) != len(v) or any(k < 1 or k > 10 for k in v):
            raise ValueError("relaxation_counts must be distinct integers in [1, 10]")
        return v


Dataset = Annotated[
    SyntheticDataset
    | ShapesDataset
    | NoiseAuditDataset
    | NistDataset
    | MghDataset
    | SageFitDataset
    | FitBenchmarkingDataset
    | Stringer2019Dataset
    | SoilRetentionDataset
    | EcoliGrowthDataset
    | PstrDataset
    | XpsDataset
    | ImpedanceDataset,
    Field(discriminator="kind"),
]
PATH_DATASETS = (
    NistDataset,
    SageFitDataset,
    FitBenchmarkingDataset,
    Stringer2019Dataset,
    SoilRetentionDataset,
    EcoliGrowthDataset,
    PstrDataset,
    XpsDataset,
    ImpedanceDataset,
)


class ExperimentConfig(_Strict):
    scale_probe: bool = False
    name: str
    seed: int = defaults.SEED
    # registered baselines whose optional libraries are installed (name any to require it)
    solvers: list[str] = Field(default_factory=available_baselines)
    budgets_ms: list[float] = list(defaults.BUDGETS_MS)
    worker_deadline_s: float = defaults.WORKER_DEADLINE_S
    watchdog_s: float = defaults.WATCHDOG_S
    policies: dict[str, dict[Objective, Policy]] = {}
    # Index of the first dataset in each constituent suite -> original seed.
    suite_seeds: dict[int, int] = {}

    @field_validator("budgets_ms")
    @classmethod
    def _grid(cls, v):
        if not v or sorted(set(v)) != v or not all(0 < b < float("inf") for b in v):
            raise ValueError("require positive increasing checkpoints")
        return v

    full_history: bool = False  # save every finite trial instead of first + improvements
    datasets: list[Dataset]

    @field_validator("solvers")
    @classmethod
    def _known(cls, v):
        if not v or len(set(v)) != len(v):
            raise ValueError("require unique solvers")
        if bad := set(v) - set(BASELINES):
            raise ValueError(f"unknown baselines {sorted(bad)}; choose from {list(BASELINES)}")
        return v

    @property
    def run_deadline_ms(self) -> float:
        return float(max(self.budgets_ms))


def _resolve(path: Path, base: Path) -> Path:
    if path.is_absolute():
        return path
    for root in (Path.cwd(), base):
        if (root / path).exists():
            return (root / path).resolve()
    return (Path.cwd() / path).resolve()


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    if path.suffix == ".json":
        return ExperimentConfig.model_validate_json(path.read_bytes())
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    cfg = ExperimentConfig.model_validate(raw)
    datasets = [
        d.model_copy(update={"path": _resolve(d.path, path.parent)})
        if isinstance(d, PATH_DATASETS)
        else d
        for d in cfg.datasets
    ]
    return cfg.model_copy(update={"datasets": datasets})
