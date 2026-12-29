"""Non-deciding: time dev against itself, the sparse head, and the head with sparse never called.

python run.py ENVS CASES OUT  where ENVS holds base-env, same-env, idle-env and new-env.
"""

import json, math, subprocess, sys
from pathlib import Path

sys.path.insert(0, ".")
from bench.gate.run import timing_run  # noqa: E402

PASSES = 10
SPARSE = ("p200-", "p201-", "p203-", "p220-", "p240-")

def python(envs, name):
    return str(Path(envs) / f"{name}-env" / "bin" / "python")

def groups(passes):
    per = {}
    for p in passes:
        for case, ratio in p["cases"].items():
            per.setdefault(case, []).append(ratio)
    mean = {k: sum(v) / len(v) for k, v in per.items()}
    pick = {
        "all": list(mean),
        "pstr": [k for k in mean if k.startswith("pstr_investment/")],
        "sparse200": [k for k in mean if k.startswith("area/sparse/") and any(s in k for s in SPARSE)],
    }
    out = {g: round(math.exp(sum(mean[k] for k in ks) / len(ks)), 4) for g, ks in pick.items() if ks}
    each = {k: round(math.exp(mean[k]), 3) for k in pick["sparse200"]}
    return out, each

def main(envs, cases_file, out):
    timed = json.loads(Path(cases_file).read_text())["timed"]
    subset = [c for c in timed if c["id"].startswith("pstr_investment/")
              or (c["id"].startswith("area/sparse/") and any(s in c["id"] for s in SPARSE))]
    report = {"cpu": next(l for l in open("/proc/cpuinfo") if "model name" in l).split(": ")[1].strip()}
    for scope, cases in (("subset", subset), ("full", timed)):
        for name in ("same", "idle", "new"):
            run = timing_run(python(envs, "base"), python(envs, name), cases, PASSES)
            summary, each = groups(run["passes"])
            report[f"{scope}/{name}"] = {"n": len(cases), "M": summary, "sparse200": each}
            print("::notice::" + json.dumps({f"{scope}/{name}": report[f"{scope}/{name}"]}), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))

if __name__ == "__main__":
    main(*sys.argv[1:])
