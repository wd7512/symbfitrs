"""Run each problem file on its own, with packages that can hang in native code run separately."""

import configparser
import pathlib
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

B = pathlib.Path("../fb/examples/benchmark_problems").resolve()
SETS = sys.argv[1:] or [
    "CUTEst",
    "simple_tests",
    "Muon",
    "Poisson",
    "Neutron",
    "Mantid_System_Test_Data/osi97935",
]
cp = configparser.ConfigParser()
cp.read("opts.ini")
SOFTWARE = cp["FITTING"]["software"].split()


def run(problem_dir, out, limit, extra=()):
    cmd = [
        "timeout",
        "-k",
        "5",
        str(limit),
        "fitbenchmarking",
        "-o",
        "opts.ini",
        "-p",
        str(problem_dir),
        "-r",
        str(out),
        "--dont_make_plots",
        "--no_results_browser",
        "--dont_run_dash",
        "--no_pbar",
        *extra,
    ]
    with open(f"{out}.log", "w") as log:
        return subprocess.run(cmd, stdout=log, stderr=log).returncode


def one(job):
    setname, f = job
    name = (
        f"{setname.split('/')[0]}__{f.stem}_{f.suffix[1:]}"
        if setname in ("CUTEst", "simple_tests")
        else f"{setname.split('/')[0]}__{f.stem}"
    )
    d = pathlib.Path("problems") / name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, d)
    for sub in f.parent.iterdir():
        if sub.is_dir():
            shutil.copytree(sub, d / sub.name, dirs_exist_ok=True)
        elif sub.name == "META.txt":
            shutil.copy(sub, d)
    done = pathlib.Path("sets") / f"{name}.done"
    pathlib.Path("sets") / name / "checkpoint.json"
    if done.exists():
        return
    # aoclda, nlopt and ceres can loop in native code, so each runs on its own
    risky = ["aoclda", "nlopt", "ceres"]
    groups = [("main", [s for s in SOFTWARE if s not in risky], 120)] + [
        (s, [s], 40) for s in risky
    ]
    code = 0
    for tag, packages, limit in groups:
        c = run(d, pathlib.Path("sets") / f"{name}__{tag}", limit, ["-s", *packages])
        if c in (124, 137, -9):
            print("HANG", name, tag, flush=True)
            code = c
    done.touch()
    print(name, code, flush=True)


jobs = []
for s in SETS:
    for f in sorted((B / s).glob("*")):
        if f.is_file() and f.name != "META.txt" and f.suffix in (".txt", ".dat"):
            head = f.read_text(errors="replace")[:400]
            if "FitBenchmark Problem" in head or "NIST/ITL" in head:
                jobs.append((s, f))
print(len(jobs), "jobs", flush=True)
with ThreadPoolExecutor(3) as ex:
    list(ex.map(one, jobs))
print("ALLDONE")
