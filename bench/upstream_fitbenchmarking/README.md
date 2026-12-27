# symbfitrs inside FitBenchmarking

[FitBenchmarking](https://github.com/fitbenchmarking/fitbenchmarking) `67bbc42` with
symbfitrs 0.5.0 from PyPI as one of its solvers. Run 2026-12-26/27.

Environment: conda `python=3.11 mantid=6.15 gsl`, FitBenchmarking installed editable with
`fitbenchmarking.patch`, its solver extras, `pygsl`, `pyceres`, `theseus-ai`, RALFit built from
source. Put `symbfitrs_controller.py` in `fitbenchmarking/controllers/`, set `PYTHONPATH` to this
repository's root and `OMP_NUM_THREADS=1`.

Run from a directory beside the FitBenchmarking clone (named `fb`):

1. Scores: `python isolate.py`, then `python analyse.py sets` (`results.txt`).
2. Timing: in `fitbenchmarking/core/fitting_benchmarking.py` add
   `setup=controller.prepare` to the `timeit.Timer` calls, then `python timing.py` and
   `python speed.py` (`speed.txt`). Without this, GSL, Ceres and others start each repeat from
   their previous answer.

Compile time is inside the timed fit. Set `COMPILE_LOG` to a file to record it separately.
