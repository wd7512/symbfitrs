"""Fixed experiment constants.

Nothing here is tuned on the test cases: values are chosen a priori and shared by
every problem. Change them only between experiments, never within one.
"""

from __future__ import annotations

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent / "configs"  # the suite TOML files
# The benchmark suites behind the README figures, in plotting order.
SUITES = [
    "nist_strd",
    "mgh",
    "fitbenchmarking",
    "sagefit_spb",
    "synthetic_scale",
    "noise_audit",
    "stringer2019_gratings",
    "soil_retention",
    "ecoli_growth",
    "xps_spectra",
    "pstr_investment",
    "impedance",
]
MAX_THETA_P = 128  # store parameters in records only for models up to this size

SEED = 42

# Benchmark grid
FAMILIES = ("exp_mixture", "sin_mixture", "coupled_tanh")
PARAM_COUNTS = (2, 8, 32, 96)

# Noise-robustness audit: the gate's equation families x noise type x relative scale
# (scale = sigma for Gaussian, gamma for Cauchy, relative to the clean signal's RMS).
NOISE_AUDIT_FAMILIES = (
    "linear",
    "exp",
    "gaussian",
    "rational",
    "damped",
    "sigmoid",
    "power",
    "multi",
    "logarithmic",
    "lorentzian",
    "biexponential",
    "periodic",
)
NOISE_AUDIT_TYPES = ("none", "gaussian", "cauchy", "uniform", "laplace", "multiplicative")
NOISE_AUDIT_SCALES = (1e-2, 1e-1)
NOISE_AUDIT_SIZES = (42, 128, 512)

# Time budget (milliseconds)
BUDGETS_MS = (1, 5, 10, 25)
RUN_DEADLINE_MS = 25.0

# Success targets on normalised MSE
TARGETS = (1e-6, 1e-10)

# Global limits (seconds). The worker stops launching jobs cooperatively at
# WORKER_DEADLINE_S; the parent kills it unconditionally at WATCHDOG_S.
WORKER_DEADLINE_S = 7.5
WATCHDOG_S = 9.0

# Near starts: theta_true + NEAR_SCALE * box_width * N(0, 1)
NEAR_SCALE = 0.05

# Mixtures with p >= this are reported as the "high-order mixture" (poorly
# identifiable) regime, separately from the well-posed cases.
HIGH_ORDER_MIXTURE_P = 32

# Threading environment applied to the worker before numpy is imported
SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def benchmark_config(suite: str) -> Path:
    """Public sweep defaults. The calibrated gate reads the original TOMLs directly."""
    compact = CONFIG_DIR / "compact" / f"{suite}.toml"
    return compact if compact.is_file() else CONFIG_DIR / f"{suite}.toml"
