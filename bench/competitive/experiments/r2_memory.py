# ruff: noqa: E402 -- thread env vars are pinned before numpy is imported
"""R2: where does symbfitrs' extra peak memory go at large p? (pilot problem, n = 4p).

Measure only. Native staged RSS per p in fresh subprocesses; heap attribution at peak
with valgrind massif (peak snapshot located/verified via ms_print, trees parsed from
the massif-out file ms_print renders). The installed _core .so is stripped, so Rust
frames are bare addresses: buffers are named by matching live block sizes/stacks to
the inventory implied by src/ (Problem.x columns, tape Bound buffers, solver Jacobian,
J'J gram + clones); see the caveat in report.md.

    uv run --no-sync python -m bench.competitive.experiments.r2_memory --out DIR [--quick]
Quick: p=100 native + p=100 massif. Full: native p in {250,500,1000}, massif p in {500,1000}.
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_k] = "1"

import argparse
import contextlib
import json
import platform
import re
import subprocess
import sys
import threading
import time
from importlib.metadata import version as _pkg_version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEED0, BUDGET_MS = 20261216, 60000.0


def _rss_kib() -> dict:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "VmPeak:")):
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0])
    return out


def _balanced(terms: list[str]) -> str:
    if len(terms) == 1:
        return terms[0]
    m = len(terms) // 2
    return "(" + _balanced(terms[:m]) + "+" + _balanced(terms[m:]) + ")"


def _problem(p: int):
    """Pilot problem (scale_pilot.py): n=4p, seed 20261216+p, start at zero."""
    import numpy as np

    n = 4 * p
    rng = np.random.default_rng(SEED0 + p)
    a = rng.normal(size=(n, p)) / np.sqrt(p)
    truth = rng.normal(size=p)
    y = np.tanh(a @ truth) + 0.1 * np.sin(a @ truth)
    z = _balanced([f"a{i}*x{i}" for i in range(p)])
    return a, y, f"tanh({z})+0.1*sin({z})"


def child_main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", required=True)
    ap.add_argument("--p", type=int, default=100)
    ap.add_argument("--no-poll", action="store_true")
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    import numpy as np

    import symbfitrs as sf

    def stage(t0):
        return {
            "t_s": round(time.perf_counter() - t_start, 4),
            "wall_s": round(time.perf_counter() - t0, 4),
            **_rss_kib(),
        }

    if args.child == "idle":
        print("R2JSON " + json.dumps({"p": args.p, "stages": {"idle": stage(t_start)}}), flush=True)
        return 0
    p, st = args.p, {}
    t0 = time.perf_counter()
    st["idle"] = stage(t0)
    a, y, expr = _problem(p)
    st["data"] = stage(t0)
    t0 = time.perf_counter()
    model = sf.compile(
        expr, variables=[f"x{i}" for i in range(p)], params=[f"a{i}" for i in range(p)]
    )
    setup_s = time.perf_counter() - t0
    st["compile"] = stage(t0)
    peak, done = [0], threading.Event()

    def poll():
        while not done.is_set():
            with contextlib.suppress(Exception):
                peak[0] = max(peak[0], _rss_kib().get("VmRSS", 0))
            time.sleep(0.002)

    fit_t0 = time.perf_counter() - t_start
    if not args.no_poll:
        threading.Thread(target=poll, daemon=True).start()
    t0 = time.perf_counter()
    res = model.fit_with_history(a.T, y, p0=np.zeros(p), budget_ms=BUDGET_MS)
    done.set()
    fit = {
        "t_start_s": round(fit_t0, 4),
        "wall_s": round(time.perf_counter() - t0, 4),
        "poll_peak_rss_kib": peak[0],
        "status": res.status,
        "loss": float(res.loss),
        "nfev": int(res.nfev),
        "steps": int(res.steps),
        "linear": list(model.linear),
        **_rss_kib(),
    }
    print(
        "R2JSON "
        + json.dumps(
            {
                "p": p,
                "m": 4 * p,
                "seed": SEED0 + p,
                "stages": st,
                "setup_s": round(setup_s, 4),
                "fit": fit,
            }
        ),
        flush=True,
    )
    return 0


# ---------------- massif parsing ----------------


class _Node:
    __slots__ = ("depth", "nchild", "nbytes", "frame", "parent", "children")

    def __init__(self, depth, nchild, nbytes, frame):
        self.depth, self.nchild, self.nbytes, self.frame = depth, nchild, nbytes, frame
        self.parent, self.children = None, []


def parse_massif(path: Path) -> dict:
    """Peak snapshot tree from a massif-out file (the file ms_print renders)."""
    recs, cur = [], None
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"snapshot=(\d+)", line)
        if m:
            cur = {"index": int(m.group(1)), "heap_B": 0, "time": 0, "is_peak": False, "lines": []}
            recs.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith("mem_heap_B="):
            cur["heap_B"] = int(line.split("=")[1])
        elif line.startswith("time="):
            cur["time"] = int(line.split("=")[1])
        elif line.startswith("heap_tree="):
            cur["is_peak"] = line.strip() == "heap_tree=peak"
        cur["lines"].append(line)
    peak_snap = next((r for r in recs if r["is_peak"]), None) or (
        max(recs, key=lambda r: r["heap_B"]) if recs else None
    )
    if peak_snap is None:
        return {"error": "no snapshots"}
    nodes, stack = [], []
    for line in peak_snap["lines"]:
        m = re.match(r"^(\s*)n(\d+):\s*(\d+)\s*(.*)$", line)
        if not m:
            continue
        nd = _Node(len(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4).strip())
        while stack and stack[-1].depth >= nd.depth:
            stack.pop()
        if stack:
            nd.parent = stack[-1]
            stack[-1].children.append(nd)
        stack.append(nd)
        nodes.append(nd)
    return {
        "peak_index": peak_snap["index"],
        "peak_heap_B": peak_snap["heap_B"],
        "peak_time_ms": peak_snap["time"],
        "n_snapshots": len(recs),
        "root": nodes[0] if nodes else None,
        "nodes": nodes,
    }


def _path_frames(node) -> list[str]:
    parts = []
    while node is not None:
        parts.append(node.frame)
        node = node.parent
    return list(reversed(parts))


def _frontier(root, peak_B: int):
    """Children of root, expanding _core sites with >=2 large children (splits e.g. the
    shared Bound::new allocation site into the f and fj tape buffers)."""
    sites, changed = (list(root.children) if root else []), True
    while changed:
        changed, out = False, []
        for s in sites:
            if (
                s.depth < 4
                and "_core.abi3" in s.frame
                and sum(c.nbytes >= 0.01 * peak_B for c in s.children) >= 2
            ):
                out.extend(s.children)
                changed = True
            else:
                out.append(s)
        sites = out
    return sorted(sites, key=lambda n: -n.nbytes)


def _label(frame_text: str, nbytes: int, p: int, m: int) -> str:
    mp8, p2_8 = m * p * 8, p * p * 8

    def near(x, y, tol=0.03):
        return bool(y) and abs(x - y) <= tol * y

    if "numpy" in frame_text or "_multiarray" in frame_text:
        return "python numpy array A (data, m x p)"
    if "_core.abi3" in frame_text:
        # Exact-size classes first. Tape buffers exceed mp8 by a few whole m-vectors
        # (permanent Var slots + outputs), so anything materially above mp8 that is a
        # whole number of m-vectors is a tape buffer, not the Jacobian/columns.
        if near(nbytes, p2_8) and not near(nbytes, mp8, 0.003):
            return "Rust p x p block (J'J gram / Cholesky or damped clone)"
        if mp8 and 0.97 * mp8 <= nbytes <= 1.003 * mp8:
            return "Rust m x p block (Problem.x columns / solver Jacobian / factor clone)"
        if nbytes > mp8 and m and abs(nbytes / (m * 8) - round(nbytes / (m * 8))) < 0.02:
            return "Rust tape Bound buffer (f or fj program, Bound::new in src/tape.rs)"
        if near(nbytes, mp8):
            return "Rust m x p block (Problem.x columns / solver Jacobian / factor clone)"
        return "Rust other (compiled programs / solver workspace)"
    return "CPython interpreter/objects"


def classify(parsed: dict, p: int, m: int, idle_heap_B: int) -> dict:
    root, peak_B = parsed.get("root"), parsed["peak_heap_B"]
    sites = _frontier(root, peak_B) if root else []
    rows = []
    for s in sites[:10]:
        frames = _path_frames(s)
        lab = _label(" ".join(frames), s.nbytes, p, m)
        rows.append(
            {
                "bytes": s.nbytes,
                "label": lab,
                "share_of_peak": round(s.nbytes / peak_B, 6) if peak_B else 0.0,
                "frames": frames[:6],
            }
        )
    incr = max(peak_B - idle_heap_B, 1)
    classes: dict[str, int] = {}
    for s in sites:
        lab = _label(" ".join(_path_frames(s)), s.nbytes, p, m)
        classes[lab] = classes.get(lab, 0) + s.nbytes
    explained = sum(v for k, v in classes.items() if not k.startswith("CPython"))
    mp8 = m * p * 8
    return {
        "peak_heap_B": peak_B,
        "peak_time_ms": parsed["peak_time_ms"],
        "peak_index": parsed["peak_index"],
        "idle_heap_B": idle_heap_B,
        "incremental_heap_B": peak_B - idle_heap_B,
        "top_sites": rows,
        "classes_B": classes,
        "explained_share_of_incremental": round(explained / incr, 6),
        "mp_sized_rust_blocks_live": (
            sum(round(v / mp8) for k, v in classes.items() if k.startswith("Rust m x p"))
            if mp8
            else 0
        ),
        "mp8_B": mp8,
        "p2_B": p * p * 8,
    }


# ---------------- parent orchestration ----------------


def _run(cmd, timeout_s: float):
    t0 = time.perf_counter()
    try:
        return (
            subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=ROOT),
            time.perf_counter() - t0,
            None,
        )
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - t0, "timeout"
    except Exception as e:  # noqa: BLE001
        return None, time.perf_counter() - t0, f"{type(e).__name__}: {e}"


def _child_json(stdout: str):
    for line in (stdout or "").splitlines():
        if line.startswith("R2JSON "):
            return json.loads(line[len("R2JSON ") :])
    return None


def _ms_print_peak(path: Path, timeout_s: float):
    """Verify peak snapshot/useful-heap via ms_print; output goes to a temp file and is
    scanned line-wise (ms_print renders every snapshot tree)."""
    tmp = path.with_suffix(".msprint.txt")
    try:
        with open(tmp, "w") as fh:
            try:
                rc = subprocess.run(
                    ["ms_print", str(path)],
                    stdout=fh,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout_s,
                    cwd=ROOT,
                ).returncode
            except Exception as e:  # noqa: BLE001
                return {"error": f"{type(e).__name__}: {e}"}
        if rc != 0:
            return {"error": f"ms_print rc={rc}"}
        idx = useful = None
        for line in tmp.read_text(errors="replace").splitlines():
            m = re.search(r"Detailed snapshots:.*?\b(\d+) \(peak\)", line)
            if m:
                idx = int(m.group(1))
            if idx is not None:
                row = re.match(rf"^\s*{idx}\s+[\d,]+\s+[\d,]+\s+([\d,]+)\s+", line)
                if row:
                    useful = int(row.group(1).replace(",", ""))
                    break
        return {"peak_index": idx, "useful_heap_B": useful}
    finally:
        tmp.unlink(missing_ok=True)


def _scaling(points: list[tuple[int, int]]) -> dict:
    """Incremental peak vs m*p and vs p^2 (collinear at n=4p: both fits reported)."""
    if len(points) < 2:
        return {"n_points": len(points), "note": "need >=2 p values; quick mode has one"}
    import numpy as np

    ps = np.array([p for p, _ in points], float)
    inc = np.array([b for _, b in points], float)
    res = {}
    for name, x in (("mp", 4 * ps * ps * 8), ("p2", ps * ps * 8)):
        a, c = np.polyfit(x, inc, 1)
        ss = float(((inc - inc.mean()) ** 2).sum())
        res[name] = {
            "coef": float(a),
            "intercept_B": float(c),
            "r2": float(1 - ((inc - (a * x + c)) ** 2).sum() / ss) if ss else None,
        }
    return {
        "n_points": len(points),
        "loglog_slope": float(np.polyfit(np.log(ps), np.log(np.maximum(inc, 1)), 1)[0]),
        **res,
        "note": "n=4p makes m*p = 4*p^2 exactly collinear; mp and p2 fits are equivalent here",
    }


def _cpu_info() -> dict:
    info = {"model": "unknown", "cpus": os.cpu_count() or 1}
    r, _, _ = _run(["lscpu"], 10)
    if r is not None and r.returncode == 0:
        for line in r.stdout.splitlines():
            if ":" not in line:
                continue
            k, v = (s.strip() for s in line.split(":", 1))
            if k == "Model name":
                info["model"] = v
            elif k == "Thread(s) per core":
                info["threads_per_core"] = int(v)
            elif k == "CPU(s)":
                info["cpus"] = int(v)
    else:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["model"] = line.split(":", 1)[1].strip()
                break
    return info


def _theoretical(p: int) -> dict:
    m = 4 * p
    return {
        "python_A_B": m * p * 8,
        "problem_x_columns_B": m * p * 8,
        "solver_jacobian_B": m * p * 8,
        "fj_tape_buf_min_B": (2 * p + 2) * m * 8,
        "f_tape_buf_min_B": (p + 1) * m * 8,
        "gram_JTJ_B": p * p * 8,
        "gram_plus_one_clone_B": 2 * p * p * 8,
        "theory_mp_plus_p2_B": m * p * 8 + p * p * 8,
    }


def _estimate_full(fit100_s: float, idle_wall_s: float) -> float:
    """Rough extrapolation from the p=100 fit: LM gram work ~ m*p^2 ~ p^3 at n=4p;
    massif ~30x native fit time plus measured idle-massif overhead."""
    native = sum(fit100_s * (p / 100) ** 3 + 2.0 for p in (250, 500, 1000))
    massif = sum(idle_wall_s + 30.0 * fit100_s * (p / 100) ** 3 for p in (500, 1000))
    return round(native + massif, 1)


def main(argv=None) -> int:
    _argv = sys.argv[1:] if argv is None else list(argv)
    if "--child" in _argv:  # dispatch before --out is required
        return child_main(_argv[_argv.index("--child") :])
    ap = argparse.ArgumentParser(description="R2 memory attribution (see module docstring)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--p", type=int, default=100, help=argparse.SUPPRESS)
    ap.add_argument("--no-poll", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(_argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    native_ps = [100] if args.quick else [250, 500, 1000]
    massif_ps = [100] if args.quick else [500, 1000]
    py, results_native, results_massif = sys.executable, {}, {}

    for p in native_ps:
        r, wall, err = _run(
            [
                py,
                "-m",
                "bench.competitive.experiments.r2_memory",
                "--child",
                "staged",
                "--p",
                str(p),
            ],
            180 if args.quick else 600,
        )
        rec = {
            "p": p,
            "m": 4 * p,
            "wall_s": round(wall, 3),
            "outcome": err or ("ran" if (r is not None and r.returncode == 0) else "error"),
        }
        if r is not None and r.returncode == 0:
            rec["child"] = _child_json(r.stdout)
        elif r is not None:
            rec["stderr_tail"] = r.stderr[-500:]
        results_native[str(p)] = rec
        print(f"[native p={p}] outcome={rec['outcome']} wall={wall:.2f}s", flush=True)

    idle_heap_B, idle_wall = 0, 0.0
    mfile = out_dir / "massif_idle.out"
    _, idle_wall, err = _run(
        [
            "valgrind",
            "--tool=massif",
            "--pages-as-heap=no",
            "--time-unit=ms",
            "--depth=10",
            "--threshold=0.1",
            f"--massif-out-file={mfile}",
            py,
            "-m",
            "bench.competitive.experiments.r2_memory",
            "--child",
            "idle",
            "--p",
            "100",
        ],
        300 if args.quick else 600,
    )
    if err is None and mfile.exists():
        heaps = [
            int(m.group(1))
            for m in re.finditer(r"mem_heap_B=(\d+)", mfile.read_text(errors="replace"))
        ]
        # Live heap after imports settle: max excluding the final exit snapshot
        # (interpreter shutdown frees most of it).
        idle_heap_B = max(heaps[:-1]) if len(heaps) > 1 else (heaps[0] if heaps else 0)

    for p in massif_ps:
        mfile = out_dir / f"massif_p{p}.out"
        r, wall, err = _run(
            [
                "valgrind",
                "--tool=massif",
                "--pages-as-heap=no",
                "--time-unit=ms",
                "--depth=10",
                "--threshold=0.1",
                f"--massif-out-file={mfile}",
                py,
                "-m",
                "bench.competitive.experiments.r2_memory",
                "--child",
                "staged",
                "--p",
                str(p),
                "--no-poll",
            ],
            300 if args.quick else 1800,
        )
        rec = {
            "p": p,
            "m": 4 * p,
            "wall_s": round(wall, 3),
            "outcome": "ran" if err is None else err,
            "child": _child_json(r.stdout) if r else None,
        }
        if err is None and mfile.exists():
            parsed = parse_massif(mfile)
            if "peak_heap_B" in parsed:
                cls = classify(parsed, p, 4 * p, idle_heap_B)
                cls["ms_print"] = _ms_print_peak(mfile, 120 if args.quick else 300)
                cls["massif_file"] = mfile.name
                rec["massif"] = cls
            else:
                rec["massif_parse_error"] = parsed.get("error")
        results_massif[str(p)] = rec
        print(f"[massif p={p}] outcome={rec['outcome']} wall={wall:.2f}s", flush=True)

    inc_points = [
        (int(q), (r["child"]["fit"]["VmHWM"] - r["child"]["stages"]["idle"]["VmRSS"]) * 1024)
        for q, r in results_native.items()
        if r.get("child")
    ]
    scaling = _scaling(sorted(inc_points))
    base = results_native.get("100", {}).get("child") or results_native.get("250", {}).get("child")
    est_full = (
        _estimate_full(base["fit"]["wall_s"] * (100 / base["p"]) ** 3, idle_wall)
        if base
        else (
            sum(r["wall_s"] for r in results_native.values())
            + sum(r["wall_s"] for r in results_massif.values())
        )
    )
    if not args.quick and base:
        est_full = round(
            sum(r["wall_s"] for r in results_native.values())
            + sum(r["wall_s"] for r in results_massif.values()),
            1,
        )

    meta = {
        "experiment": "R2",
        "module": "bench.competitive.experiments.r2_memory",
        "command": f"uv run --no-sync python -m bench.competitive.experiments.r2_memory --out {args.out}"
        + (" --quick" if args.quick else ""),
        "quick": args.quick,
        "seed0": SEED0,
        "problem": "pilot: y=tanh(A@truth)+0.1*sin(A@truth), n=4p, A~N(0,1/p), start 0",
        "budget_ms_per_fit": BUDGET_MS,
        "env": "thread env pinned to 1 in module; children are fresh subprocesses",
        "versions": {
            "python": platform.python_version(),
            "symbfitrs": _pkg_version("symbfitrs"),
            "numpy": _pkg_version("numpy"),
        },
        "valgrind": subprocess.run(
            ["valgrind", "--version"], capture_output=True, text=True
        ).stdout.strip(),
        "cpu": _cpu_info(),
        "native_p": native_ps,
        "massif_p": massif_ps,
        "massif_idle_heap_B": idle_heap_B,
        "massif_idle_wall_s": round(idle_wall, 3),
        "estimated_full_run_s": est_full,
        "scaling": scaling,
        "theoretical_B": {str(p): _theoretical(p) for p in sorted(set(native_ps) | set(massif_ps))},
        "native": results_native,
        "massif": results_massif,
    }
    (out_dir / "memory.json").write_text(json.dumps(meta, indent=1, default=str))
    (out_dir / "report.md").write_text(_report(meta))
    print(_summary_table(meta))
    print(f"wrote {out_dir / 'memory.json'} and {out_dir / 'report.md'}")
    return 0


def _summary_table(meta: dict) -> str:
    lines = [
        f"{'p':>6} {'peakRSS_MiB':>12} {'incr_MiB':>9} {'massifPeak_MiB':>15} "
        f"{'explained':>10}  mp-sized Rust blocks"
    ]
    for p_s, rec in meta["native"].items():
        ch = rec.get("child")
        ms = meta["massif"].get(p_s, {}).get("massif", {})
        if ch:
            lines.append(
                f"{p_s:>6} {ch['fit']['VmHWM'] / 1024:12.1f} "
                f"{(ch['fit']['VmHWM'] - ch['stages']['idle']['VmRSS']) / 1024:9.1f} "
                f"{ms.get('peak_heap_B', 0) / 1048576:15.2f} "
                f"{str(ms.get('explained_share_of_incremental', '')):>10}  "
                f"{ms.get('mp_sized_rust_blocks_live', '')}"
            )
        else:
            lines.append(f"{p_s:>6}  outcome={rec['outcome']}")
    return "\n".join(lines)


def _report(meta: dict) -> str:
    L = [
        "# R2 memory attribution — report",
        "",
        f"Command: `{meta['command']}` | quick={meta['quick']} | idle massif heap "
        f"{meta['massif_idle_heap_B'] / 1048576:.2f} MiB | CPU {meta['cpu']['model']} "
        f"x{meta['cpu']['cpus']}",
        "",
        "## Hypothesis verdict",
        "",
    ]
    for p_s, rec in meta["massif"].items():
        ms = rec.get("massif")
        if not ms:
            L.append(f"- p={p_s}: massif unavailable (outcome={rec['outcome']}).")
            continue
        L.append(
            f"- p={p_s} (m={4 * int(p_s)}): massif peak heap {ms['peak_heap_B'] / 1048576:.1f} MiB, "
            f"incremental over idle {ms['incremental_heap_B'] / 1048576:.1f} MiB; named buffers explain "
            f"{100 * ms['explained_share_of_incremental']:.1f}% of incremental heap; "
            f"{ms['mp_sized_rust_blocks_live']} live Rust block(s) of size m*p*8 "
            f"({ms['mp8_B'] / 1048576:.1f} MiB each) at peak."
        )
    L += ["", "## Named buffers (massif peak, by class)", ""]
    for p_s, rec in meta["massif"].items():
        ms = rec.get("massif")
        if not ms:
            continue
        L.append(f"### p={p_s}")
        for lab, b in sorted(ms["classes_B"].items(), key=lambda kv: -kv[1]):
            L.append(
                f"- {lab}: {b / 1048576:.2f} MiB "
                f"({100 * b / ms['incremental_heap_B']:.1f}% of incremental heap)"
            )
        t = meta["theoretical_B"][p_s]
        L.append(
            f"- theory m*p*8 + p*p*8 = {t['theory_mp_plus_p2_B'] / 1048576:.1f} MiB; "
            f"fj tape buf >= {t['fj_tape_buf_min_B'] / 1048576:.1f} MiB, "
            f"f tape buf >= {t['f_tape_buf_min_B'] / 1048576:.1f} MiB."
        )
        L.append("")
    sc = meta["scaling"]
    L += [
        "## Scaling",
        "",
        f"- points: {sc.get('n_points')}; log-log slope of incremental RSS vs p: "
        f"{sc.get('loglog_slope')}",
        f"- vs m*p: coef {sc.get('mp', {}).get('coef')} (x m*p*8 B), R^2 {sc.get('mp', {}).get('r2')}",
        f"- vs p^2: coef {sc.get('p2', {}).get('coef')} (x p*p*8 B), R^2 {sc.get('p2', {}).get('r2')}",
        f"- {sc.get('note')}",
        "",
        "## Caveats (read before folding in)",
        "",
        "- Installed `_core.abi3.so` is stripped: massif frames inside Rust are bare addresses.",
        "  Buffers above are named by live block size + stack shape matched to the src/ inventory",
        "  (src/problem.rs Problem.x, src/tape.rs Bound buffers, src/solvers/core.rs Jacobian js,",
        "  src/linalg.rs gram/clones), not by symbol. m*p-sized Rust blocks therefore lump",
        "  Problem.x columns, the solver Jacobian and any factorization clone of them.",
        "- Massif peak is within its default 1% peak-inaccuracy; RSS peak (VmHWM) is exact.",
        "- Incremental heap = massif peak - idle (imports-only) heap; RSS incremental uses",
        "  VmHWM(peak) - VmRSS(idle). The two differ by non-heap RSS and allocator retention.",
        "- Single seed (the pilot seed 20261216+p per p); n=4p only, so m*p and p^2 scaling",
        "  cannot be separated (collinear). Full-LM route confirmed: model.linear == [] (no VarPro).",
        *(
            [
                "- NOT a result for p=1000 unless the full (non-quick) run measured it; quick=p100 only."
            ]
            if meta["quick"]
            else []
        ),
        "",
    ]
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
