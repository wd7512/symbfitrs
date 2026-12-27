"""Run every problem file on its own, twice: once for scores and once for timing.

Scores use FitBenchmarking as shipped. Timing covers the main solvers with FRESH_START, because
several otherwise start a repeat from their previous answer. Finished problems are skipped.
"""

import configparser
import os
import pathlib
import shutil
import subprocess
import sys

SOURCE = pathlib.Path("fb/examples/benchmark_problems").resolve()
SETS = ["NIST/low_difficulty", "NIST/average_difficulty", "NIST/high_difficulty", "CUTEst",
        "simple_tests", "Muon", "Poisson", "Neutron", "synthetic_data",
        "Mantid_System_Test_Data/osi97935"]  # fmt: skip
# These can loop in native code and ignore max_runtime, so each runs apart.
RISKY = ["aoclda", "nlopt", "ceres"]
TIMED = {
    "symbfitrs": "symbfitrs-default symbfitrs-converge", "gsl": "lmder lmsder",
    "ceres": "Levenberg_Marquardt Dogleg", "mantid": "Levenberg-Marquardt", "bumps": "lm-bumps",
    "lmfit": "leastsq", "scipy_ls": "trf lm-scipy", "scipy_leastsq": "lm-leastsq",
    "minuit": "migrad", "ralfit": "gn", "galahad": "nls", "aoclda": "gn",
}  # fmt: skip


def options(path, minimizers, runs):
    cp = configparser.ConfigParser()
    cp.optionxform = str
    cp.read("opts.ini")
    cp["FITTING"]["software"] = "\n".join(minimizers)
    cp["FITTING"]["num_runs"] = str(runs)
    cp["MINIMIZERS"] = {s: "\n".join(m) for s, m in minimizers.items()}
    with open(path, "w") as f:
        cp.write(f)
    return path


def groups():
    cp = configparser.ConfigParser()
    cp.optionxform = str
    cp.read("opts.ini")
    every = {s: cp["MINIMIZERS"][s].splitlines() for s in cp["FITTING"]["software"].split()}
    safe = {s: m for s, m in every.items() if s not in RISKY}
    yield "scores", "main", options("ini/main.ini", safe, 3), 600
    for s in RISKY:
        for m in every[s]:
            yield "scores", f"{s}_{m}", options(f"ini/{s}_{m}.ini", {s: [m]}, 3), 40
    timed = {s: m.split() for s, m in TIMED.items() if s != "ceres"}
    yield "timing", "main", options("ini/timing.ini", timed, 5), 200
    yield (
        "timing",
        "ceres",
        options("ini/timing_ceres.ini", {"ceres": TIMED["ceres"].split()}, 5),
        40,
    )


def problems(filters):
    for setname in SETS:
        for f in sorted((SOURCE / setname).glob("*")):
            if f.suffix not in (".txt", ".dat") or f.name == "META.txt":
                continue
            head = f.read_text(errors="replace")[:400]
            if "FitBenchmark Problem" not in head and "NIST/ITL" not in head:
                continue
            name = f"{setname.split('/')[0]}__{f.stem}_{f.suffix[1:]}"
            if filters and not any(x in name for x in filters):
                continue
            d = pathlib.Path("problems") / name
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, d)
            for sub in f.parent.iterdir():
                if sub.is_dir():
                    shutil.copytree(sub, d / sub.name, dirs_exist_ok=True)
                elif sub.name == "META.txt":
                    shutil.copy(sub, d)
            yield d


pathlib.Path("ini").mkdir(exist_ok=True)
all_groups = list(groups())
for d in problems(sys.argv[1:]):
    for kind, tag, ini, limit in all_groups:
        out = pathlib.Path(kind) / f"{d.name}@{tag}"
        done = pathlib.Path(f"{out}.done")
        if done.exists():
            continue
        out.parent.mkdir(exist_ok=True)
        cmd = ["timeout", "-k", "5", str(limit), "fitbenchmarking", "-o", ini, "-p", str(d),
               "-r", str(out), "--dont_make_plots", "--no_results_browser", "--dont_run_dash",
               "--no_pbar"]  # fmt: skip
        env = os.environ | ({"FRESH_START": "1"} if kind == "timing" else {})
        with open(f"{out}.log", "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=log, env=env).returncode
        if code == 1:  # FitBenchmarking itself failed; a hang exits with 124 or is killed
            sys.exit(f"FitBenchmarking failed, see {out}.log")
        done.touch()
        print(kind, d.name, tag, code, flush=True)
