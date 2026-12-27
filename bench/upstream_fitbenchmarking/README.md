# symbfitrs inside FitBenchmarking

```bash
./run.sh ~/fitbench              # everything, about 5 hours
./run.sh ~/fitbench Misra1a      # only problem files whose name contains a filter
```

`run.sh` installs FitBenchmarking `67bbc42`, its solvers and symbfitrs from PyPI
(`SYMBFITRS=x.y.z` picks the version), runs both passes and prints the report. It can be stopped
and started again. Nothing else from this repository is used. A full run needs about 20 GB of disk.

| File | What it does |
|---|---|
| `symbfitrs_controller.py` | symbfitrs as a FitBenchmarking solver |
| `fitbenchmarking.patch` | registers it, and adds the `FRESH_START` timing switch |
| `run.py`, `report.py`, `opts.ini` | run and score |

- Compile time is inside the timed fit.
- The patch also passes the Mantid function string to the solver, and stops GoFit failing on a
  second run.
- Scores come from FitBenchmarking as shipped. GSL, Ceres, Minuit and others start repeats from
  their previous answer there, so the report also has a fresh-start pass.
- MATLAB solvers, levmar and Paramonte are not installed, and SIF sets are not loaded.
