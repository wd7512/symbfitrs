import pathlib, subprocess
pathlib.Path("timing").mkdir(exist_ok=True)
for d in sorted(pathlib.Path("problems").iterdir()):
    for tag, limit in (("main", 200), ("ceres", 40)):
        out = pathlib.Path("timing") / f"{d.name}__{tag}"
        if (out / "done").exists():
            continue
        cmd = ["timeout", "-k", "5", str(limit), "fitbenchmarking", "-o", f"timing_{tag}.ini", "-p", str(d), "-r", str(out),
               "--dont_make_plots", "--no_results_browser", "--dont_run_dash", "--no_pbar"]
        with open(f"{out}.log", "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=log).returncode
        out.mkdir(exist_ok=True)
        (out / "done").touch()
        print(d.name, tag, code, flush=True)
print("ALLDONE")
