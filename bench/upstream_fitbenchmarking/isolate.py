"""Run each problem file on its own, one at a time; minimizers that can hang in native code run alone."""

import configparser
import pathlib
import shutil
import subprocess
import sys

B = pathlib.Path("../fb/examples/benchmark_problems").resolve()
SETS = sys.argv[1:] or [
    "NIST/low_difficulty",
    "NIST/average_difficulty",
    "NIST/high_difficulty",
    "CUTEst",
    "simple_tests",
    "Muon",
    "Poisson",
    "Neutron",
    "synthetic_data",
    "Mantid_System_Test_Data/osi97935",
]
cp = configparser.ConfigParser()
cp.optionxform = str
cp.read("opts.ini")
SOFTWARE = cp["FITTING"]["software"].split()
RISKY = ["aoclda", "nlopt", "ceres"]  # each minimizer on its own, so a hang loses only itself
pathlib.Path("ini").mkdir(exist_ok=True)
GROUPS = [("main", "opts.ini", [s for s in SOFTWARE if s not in RISKY], 600)]
for s in RISKY:
    for m in cp["MINIMIZERS"][s].split():
        one_ini = configparser.ConfigParser()
        one_ini.optionxform = str
        one_ini.read("opts.ini")
        one_ini["MINIMIZERS"][s] = m
        path = f"ini/{s}_{m}.ini"
        with open(path, "w") as f:
            one_ini.write(f)
        GROUPS.append((f"{s}_{m}", path, [s], 40))


def run(problem_dir, out, ini, limit, packages):
    cmd = ["timeout", "-k", "5", str(limit), "fitbenchmarking", "-o", ini, "-p", str(problem_dir),
           "-r", str(out), "--dont_make_plots", "--no_results_browser", "--dont_run_dash",
           "--no_pbar", "-s", *packages]
    with open(f"{out}.log", "w") as log:
        return subprocess.run(cmd, stdout=log, stderr=log).returncode


jobs = []
for s in SETS:
    for f in sorted((B / s).glob("*")):
        if f.is_file() and f.name != "META.txt" and f.suffix in (".txt", ".dat"):
            head = f.read_text(errors="replace")[:400]
            if "FitBenchmark Problem" in head or "NIST/ITL" in head:
                jobs.append((s, f))
print(len(jobs), "jobs", flush=True)
for setname, f in jobs:
    top = setname.split("/")[0]
    name = f"{top}__{f.stem}_{f.suffix[1:]}" if top in ("CUTEst", "simple_tests", "NIST") else f"{top}__{f.stem}"
    d = pathlib.Path("problems") / name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, d)
    for sub in f.parent.iterdir():
        if sub.is_dir():
            shutil.copytree(sub, d / sub.name, dirs_exist_ok=True)
        elif sub.name == "META.txt":
            shutil.copy(sub, d)
    done = pathlib.Path("sets") / f"{name}.done"
    if done.exists():
        continue
    for tag, ini, packages, limit in GROUPS:
        code = run(d, pathlib.Path("sets") / f"{name}__{tag}", ini, limit, packages)
        if code in (124, 137, -9):
            print("HANG", name, tag, flush=True)
    done.touch()
    print(name, flush=True)
print("ALLDONE")
