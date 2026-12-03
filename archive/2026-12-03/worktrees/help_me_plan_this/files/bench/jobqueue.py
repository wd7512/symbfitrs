"""A small local queue for benchmark jobs.

Subagents (or people) submit a code tree, a suite and a config; one worker claims jobs in
priority order and runs them **one at a time**, so timings from different ideas never overlap
and cannot confound each other. Results are files next to the SQLite database.

    # once, from any shell
    python -m bench.jobqueue run                       # worker loop (single instance)
    python -m bench.jobqueue run --once                # one job, then exit

    # from a candidate worktree
    python -m bench.jobqueue submit --label idea-a --suite quick-micro --reps 21
    python -m bench.jobqueue wait 12
    python -m bench.jobqueue compare 11 12             # baseline, candidate
    python -m bench.jobqueue status

The default database is ``$SYMBFITRS_QUEUE_DB`` or ``~/.cache/symbfitrs-bench/queue.db``;
``--db`` overrides it. Suites are ``quick-micro`` (cargo example, ~seconds), ``quick-package``
(the public API on a fixed problems file), and ``cmd`` (any argv, used by the tests).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import platform
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}

# A claimed job has no child PID until `execute` spawns it. `cancel --force`
# waits at most this long for that PID before reporting that it could not cancel.
CANCEL_PID_WAIT_S = 5.0
CANCEL_PID_POLL_S = 0.05

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    label       TEXT NOT NULL,
    code        TEXT NOT NULL,
    tree        TEXT NOT NULL,
    suite       TEXT NOT NULL,
    config      TEXT NOT NULL,
    state       TEXT NOT NULL DEFAULT 'queued',
    priority    INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL,
    started_at  REAL,
    finished_at REAL,
    heartbeat_at REAL,
    pid         INTEGER,
    attempts    INTEGER NOT NULL DEFAULT 0,
    exit_code   INTEGER,
    summary     TEXT,
    error       TEXT
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state, priority DESC, id);
"""


def default_db() -> Path:
    return Path(
        os.environ.get(
            "SYMBFITRS_QUEUE_DB", Path.home() / ".cache" / "symbfitrs-bench" / "queue.db"
        )
    )


def connect(db: Path) -> sqlite3.Connection:
    db = Path(db).expanduser()
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _git_bytes(code: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(code), *args], capture_output=True, check=True).stdout


def tree_hash(code: Path) -> str:
    """Hash HEAD, tracked modifications and untracked (non-ignored) files.

    Two submissions of the same tree get the same hash, so a queued result can be reused
    deliberately (``--dedup``) and every record states exactly what code produced it.
    """
    code = Path(code).expanduser().resolve()
    try:
        head = _git_bytes(code, "rev-parse", "HEAD")
        diff = _git_bytes(code, "diff", "HEAD", "--binary")
        untracked = _git_bytes(code, "ls-files", "--others", "--exclude-standard", "-z")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"{code} is not a git repository: {exc}") from exc
    h = hashlib.sha256()
    h.update(b"head\0" + head)
    h.update(b"diff\0" + diff)
    for rel in sorted(x for x in untracked.decode(errors="replace").split("\0") if x):
        path = code / rel
        h.update(b"file\0" + rel.encode() + b"\0")
        try:
            h.update(path.read_bytes())
        except OSError:
            h.update(b"<unreadable>")
    return h.hexdigest()


def _machine() -> dict:
    try:
        load = os.getloadavg()
    except OSError:
        load = (math.nan, math.nan, math.nan)
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "loadavg": list(load),
    }


def job_dir(db: Path, job_id: int) -> Path:
    return Path(db).expanduser().parent / "results" / str(job_id)


def submit(
    conn: sqlite3.Connection,
    label: str,
    code: Path,
    suite: str,
    config: dict,
    priority: int = 0,
    dedup: bool = False,
) -> int:
    code = Path(code).expanduser().resolve()
    tree = tree_hash(code)
    cfg = json.dumps(config, sort_keys=True)
    if dedup:
        old = conn.execute(
            "SELECT id FROM jobs WHERE tree=? AND suite=? AND config=? AND state IN ('queued','running','done') "
            "ORDER BY id DESC LIMIT 1",
            (tree, suite, cfg),
        ).fetchone()
        if old:
            return int(old["id"])
    cur = conn.execute(
        "INSERT INTO jobs(label, code, tree, suite, config, priority, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (label, str(code), tree, suite, cfg, priority, time.time()),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_job(conn: sqlite3.Connection, ref: str) -> sqlite3.Row | None:
    """Resolve an id, ``@label`` or a bare label (latest matching job)."""
    ref = str(ref)
    if ref.startswith("@"):
        ref = ref[1:]
    if ref.isdigit():
        return conn.execute("SELECT * FROM jobs WHERE id=?", (int(ref),)).fetchone()
    return conn.execute(
        "SELECT * FROM jobs WHERE label=? ORDER BY id DESC LIMIT 1", (ref,)
    ).fetchone()


def claim(conn: sqlite3.Connection) -> sqlite3.Row | None:
    """Atomically take the highest-priority queued job, or return None.

    ``jobs.pid`` stays NULL until ``execute`` has actually spawned the child and
    recorded its session-leader PID. Storing the worker's PID here would leave a
    window in which ``cancel --force`` could signal the worker's own process group
    instead of the job.
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute(
            "SELECT * FROM jobs WHERE state='queued' ORDER BY priority DESC, id ASC LIMIT 1"
        ).fetchone()
        if row is None:
            conn.rollback()
            return None
        now = time.time()
        cur = conn.execute(
            "UPDATE jobs SET state='running', started_at=?, heartbeat_at=?, pid=NULL, attempts=attempts+1 "
            "WHERE id=? AND state='queued'",
            (now, now, row["id"]),
        )
        if cur.rowcount != 1:
            conn.rollback()
            return None
        conn.commit()
        return conn.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()
    except Exception:
        conn.rollback()
        raise


def finish(
    conn: sqlite3.Connection,
    job_id: int,
    state: str,
    exit_code: int | None,
    summary: dict | None,
    error: str | None,
) -> None:
    conn.execute(
        "UPDATE jobs SET state=?, finished_at=?, heartbeat_at=?, exit_code=?, summary=?, error=? WHERE id=?",
        (
            state,
            time.time(),
            time.time(),
            exit_code,
            None if summary is None else json.dumps(summary, sort_keys=True),
            error,
            job_id,
        ),
    )
    conn.commit()


def _heartbeat(db: Path, job_id: int, stop: threading.Event, every: float = 5.0) -> None:
    conn = connect(db)
    try:
        while not stop.wait(every):
            conn.execute(
                "UPDATE jobs SET heartbeat_at=? WHERE id=? AND state='running'",
                (time.time(), job_id),
            )
            conn.commit()
    finally:
        conn.close()


def _command(job: sqlite3.Row, summary: Path) -> list[str]:
    cfg = json.loads(job["config"])
    code = Path(job["code"])
    if job["suite"] == "cmd":
        return list(cfg["argv"])
    base = [sys.executable]
    harness = cfg.get("package_harness")
    if job["suite"] == "quick-package" and harness:
        base = [
            "uv",
            "run",
            "--project",
            harness,
            "--isolated",
            "--only-group",
            "bench",
            "--with",
            str(code),
            "python",
        ]
    elif job["suite"] == "quick-package":
        # Use the candidate tree's own environment and its freshly built extension.
        base = [
            "uv",
            "run",
            "--project",
            str(code),
            "--no-default-groups",
            "--group",
            "bench",
            "python",
        ]
    cmd = base + [
        "-m",
        "bench.queue_quick",
        "--suite",
        job["suite"],
        "--out",
        str(summary),
        "--reps",
        str(cfg.get("reps", 21)),
        "--seed",
        str(cfg.get("seed", 42)),
    ]
    if job["suite"] == "quick-micro":
        cmd += [
            "--profile",
            str(cfg.get("profile", "quick")),
            "--budget-ms",
            str(cfg.get("budget_ms", 10000.0)),
        ]
        if cfg.get("case"):
            cmd += ["--case", str(cfg["case"])]
        if cfg.get("binding"):
            cmd.append("--binding")
    else:
        cmd += [
            "--problems",
            str(cfg["problems"]),
            "--budgets",
            ",".join(f"{b:g}" for b in cfg.get("budgets", [1, 5, 10, 25])),
            "--targets",
            ",".join(f"{t:g}" for t in cfg.get("targets", [1e-6, 1e-10])),
        ]
    if harness:
        cmd += ["--installed-code", str(code)]
    return cmd


def execute(conn: sqlite3.Connection, db: Path, job: sqlite3.Row) -> None:
    job_id = int(job["id"])
    cfg = json.loads(job["config"])
    outdir = job_dir(db, job_id)
    outdir.mkdir(parents=True, exist_ok=True)
    summary_path = outdir / "summary.json"
    (outdir / "meta.json").write_text(
        json.dumps({**dict(job), "config": cfg, "machine": _machine()}, indent=2) + "\n"
    )
    cmd = _command(job, summary_path)
    env = os.environ.copy()
    env.update(SINGLE_THREAD_ENV)
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "JOB_ID": str(job_id),
            "JOB_DIR": str(outdir),
            "OUT": str(summary_path),
        }
    )
    timeout = float(cfg.get("timeout_s", 1800))
    print(f"[{job_id}] {job['label']} ({job['suite']}) in {job['code']}", flush=True)
    t0 = time.time()
    with open(outdir / "stdout.log", "w") as out, open(outdir / "stderr.log", "w") as err:
        proc = subprocess.Popen(cmd, cwd=cfg.get("package_harness", job["code"]), env=env, stdout=out, stderr=err,
                                start_new_session=True)  # fmt: skip
        # Record the job's own process (a session leader), so `cancel --force` stops the
        # benchmark and its children rather than the worker.
        conn.execute("UPDATE jobs SET pid=? WHERE id=?", (proc.pid, job_id))
        conn.commit()
        stop = threading.Event()
        beat = threading.Thread(target=_heartbeat, args=(db, job_id, stop), daemon=True)
        beat.start()
        timed_out = False
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            code = proc.wait()
        finally:
            stop.set()
            beat.join(timeout=2)
    elapsed = time.time() - t0
    summary = None
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
        except json.JSONDecodeError:
            summary = None
    stderr = (outdir / "stderr.log").read_text(errors="replace")[-3000:]
    state = "done" if code == 0 and summary is not None and not timed_out else "failed"
    error = None
    if state != "done":
        error = ("timeout" if timed_out else f"exit {code}") + (
            ": " + stderr.strip()[-1000:] if stderr.strip() else ""
        )
    finish(conn, job_id, state, code, summary, error)
    print(f"[{job_id}] {state} in {elapsed:.1f}s", flush=True)


def run_worker(
    db: Path, once: bool = False, poll: float = 0.5, idle_timeout: float | None = None
) -> None:
    db = Path(db).expanduser()
    db.parent.mkdir(parents=True, exist_ok=True)
    lock_path = db.with_suffix(db.suffix + ".worker.lock")
    with open(lock_path, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f"another worker already holds {lock_path}") from exc
        conn = connect(db)
        reap(conn, 300.0)  # clean up a previous worker that died mid-job
        idle_since = time.time()
        try:
            while True:
                job = claim(conn)
                if job is None:
                    if once:
                        return
                    if idle_timeout is not None and time.time() - idle_since >= idle_timeout:
                        return
                    time.sleep(poll)
                    continue
                idle_since = time.time()
                try:
                    execute(conn, db, job)
                except Exception as exc:  # one broken job must not stop the worker
                    finish(conn, int(job["id"]), "failed", None, None, f"worker error: {exc}")
                    if once:
                        return
        finally:
            conn.close()


def reap(conn: sqlite3.Connection, older_than: float = 300.0) -> int:
    cutoff = time.time() - older_than
    cur = conn.execute(
        "UPDATE jobs SET state='failed', finished_at=?, error='worker lost (stale heartbeat)' "
        "WHERE state='running' AND (heartbeat_at IS NULL OR heartbeat_at < ?)",
        (time.time(), cutoff),
    )
    conn.commit()
    return cur.rowcount


def _summary_for(job: sqlite3.Row) -> dict | None:
    if job["summary"]:
        try:
            return json.loads(job["summary"])
        except json.JSONDecodeError:
            return None
    return None


def _build_submit_config(args) -> dict:
    cfg: dict = json.loads(args.config_json) if getattr(args, "config_json", None) else {}
    if args.suite == "quick-micro":
        cfg.update(reps=args.reps, profile=args.profile, budget_ms=args.budget_ms)
        if args.case:
            cfg["case"] = args.case
        if args.binding:
            cfg["binding"] = True
    elif args.suite == "quick-package":
        if not args.problems:
            raise SystemExit("--problems is required for quick-package")
        cfg.update(
            reps=args.reps,
            problems=str(Path(args.problems).expanduser().resolve()),
            budgets=args.budgets,
            targets=args.targets,
            seed=args.seed,
        )
    elif args.suite == "cmd":
        if not args.argv:
            raise SystemExit("--argv is required for the cmd suite")
        cfg["argv"] = args.argv
    if getattr(args, "timeout_s", None) is not None:
        cfg["timeout_s"] = args.timeout_s
    return cfg


def cmd_submit(args, conn) -> None:
    code = Path(args.code).expanduser().resolve()
    cfg = _build_submit_config(args)
    jid = submit(conn, args.label, code, args.suite, cfg, args.priority, args.dedup)
    job = get_job(conn, str(jid))
    print(json.dumps({"id": jid, "tree": job["tree"], "state": job["state"], "code": job["code"]}))


def cmd_status(args, conn) -> None:
    where, params = "", []
    if args.state:
        where, params = "WHERE state=?", [args.state]
    rows = conn.execute(
        f"SELECT * FROM jobs {where} ORDER BY id DESC LIMIT ?", (*params, args.limit)
    ).fetchall()
    print(f"{'id':>5}  {'state':8}  {'suite':13}  {'tree':10}  {'age':>7}  label")
    for r in rows:
        age = time.time() - (r["finished_at"] or r["started_at"] or r["created_at"])
        print(
            f"{r['id']:>5}  {r['state']:8}  {r['suite']:13}  {r['tree'][:10]:10}  {age:7.0f}s  {r['label']}"
        )
        if r["error"]:
            print(f"       error: {r['error'][:160]}")


def cmd_show(args, conn) -> None:
    job = get_job(conn, args.job)
    if job is None:
        raise SystemExit(f"no job {args.job!r}")
    doc = dict(job)
    doc["config"] = json.loads(doc["config"])
    doc["summary"] = _summary_for(job)
    print(json.dumps(doc, indent=2))


def _state(conn, ref: str) -> sqlite3.Row:
    job = get_job(conn, ref)
    if job is None:
        raise SystemExit(f"no job {ref!r}")
    return job


def cmd_wait(args, conn) -> None:
    deadline = time.time() + args.timeout
    while True:
        job = _state(conn, args.job)
        if job["state"] in ("done", "failed", "cancelled"):
            if args.json:
                doc = dict(job)
                doc["config"] = json.loads(doc["config"])
                doc["summary"] = _summary_for(job)
                print(json.dumps(doc, indent=2))
            else:
                took = (
                    f" in {job['finished_at'] - job['started_at']:.1f}s"
                    if job["started_at"] is not None and job["finished_at"] is not None
                    else ""
                )
                print(f"job {job['id']} {job['state']}{took}")
                if job["error"]:
                    print(f"error: {job['error']}")
                print(f"summary: {job_dir(args.db, job['id']) / 'summary.json'}")
            raise SystemExit(0 if job["state"] == "done" else 1)
        if time.time() >= deadline:
            raise SystemExit(f"timed out waiting for job {job['id']} (state {job['state']})")
        time.sleep(0.25)


def _load_summary(conn, ref: str, db: Path) -> tuple[sqlite3.Row, dict]:
    job = _state(conn, ref)
    summary = _summary_for(job)
    if summary is None:
        path = job_dir(db, job["id"]) / "summary.json"
        if path.exists():
            summary = json.loads(path.read_text())
    if summary is None:
        raise SystemExit(f"job {job['id']} has no summary (state {job['state']})")
    return job, summary


def _geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def cmd_compare(args, conn) -> None:
    base_job, base = _load_summary(conn, args.base, args.db)
    cand_job, cand = _load_summary(conn, args.candidate, args.db)
    if base.get("suite") != cand.get("suite"):
        raise SystemExit(f"different suites: {base.get('suite')} vs {cand.get('suite')}")
    suite = base["suite"]
    out: dict = {"base": base_job["id"], "candidate": cand_job["id"], "suite": suite}
    failures = []
    if suite == "quick-micro":
        b = {c["name"]: c for c in base["cases"]}
        c = {c["name"]: c for c in cand["cases"]}
        if set(b) != set(c):
            raise SystemExit(f"different cases: {sorted(set(b) ^ set(c))}")
        rows = []
        for name in sorted(b):
            speedup = (
                b[name]["median_ms"] / c[name]["median_ms"]
                if c[name]["median_ms"]
                else float("nan")
            )
            loss_ok = abs(c[name]["loss"] - b[name]["loss"]) <= 1e-9 * max(
                1.0, abs(b[name]["loss"])
            )
            status_ok = c[name]["status"] == b[name]["status"]
            nfev_ok = c[name]["nfev"] == b[name]["nfev"]
            rows.append((name, b[name]["median_ms"], c[name]["median_ms"], speedup,
                         "yes" if loss_ok else "NO", "yes" if status_ok else "NO",
                         "yes" if nfev_ok else "NO"))  # fmt: skip
            if not loss_ok:
                failures.append(f"{name}: loss {b[name]['loss']:.3e} -> {c[name]['loss']:.3e}")
            # Tiny cases have high relative timing noise; the total time is the reliable
            # aggregate. Still flag a real slowdown on cases that carry measurable time.
            if b[name]["median_ms"] >= args.min_case_ms and speedup < 1.0 - args.max_slowdown:
                failures.append(f"{name}: {100 * (speedup - 1):.1f}% slower")
        geo = _geomean([r[3] for r in rows])
        base_total = sum(r[1] for r in rows)
        cand_total = sum(r[2] for r in rows)
        total = base_total / cand_total if cand_total else float("nan")
        base_nfev = sum(b[name]["nfev"] for name in b)
        cand_nfev = sum(c[name]["nfev"] for name in c)
        per_eval = (
            (base_total / base_nfev) / (cand_total / cand_nfev)
            if base_nfev and cand_nfev
            else float("nan")
        )
        base_short = sum(r[1] for r in rows if r[1] < 1.0)
        cand_short = sum(r[2] for r in rows if r[1] < 1.0)
        short = base_short / cand_short if cand_short else float("nan")
        out.update(cases=[{"name": r[0], "base_ms": r[1], "cand_ms": r[2], "speedup": r[3],
                            "loss_ok": r[4], "status_ok": r[5]} for r in rows],
                   geomean_speedup=geo, total_speedup=total,
                   short_total_speedup=short,
                   base_total_ms=base_total, cand_total_ms=cand_total,
                   base_nfev=base_nfev, cand_nfev=cand_nfev,
                   per_eval_speedup=per_eval,
                   worst_speedup=min(r[3] for r in rows))  # fmt: skip
        print(f"quick-micro: base #{base_job['id']} -> candidate #{cand_job['id']}")
        print(f"{'case':8} {'base ms':>9} {'cand ms':>9} {'speedup':>8}  loss  status  nfev")
        for name, bm, cm, sp, lo, st, nf in rows:
            print(f"{name:8} {bm:9.4f} {cm:9.4f} {sp:8.3f}x  {lo:4}  {st:6}  {nf:4}")
        print(
            f"total {base_total:.3f} -> {cand_total:.3f} ms: {total:.3f}x "
            f"(geomean {geo:.3f}x, worst case {min(r[3] for r in rows):.3f}x)"
        )
        print(f"evaluations {base_nfev} -> {cand_nfev}: {per_eval:.3f}x per evaluation")
        print(f"short cases (<1 ms): {base_short:.3f} -> {cand_short:.3f} ms: {short:.3f}x")  # fmt: skip
        if args.min_speedup is not None and total < args.min_speedup:
            failures.append(f"total {total:.3f}x < required {args.min_speedup:.3f}x")
    else:
        b = base["per_budget"]
        c = cand["per_budget"]
        if set(b) != set(c):
            raise SystemExit(f"different budgets: {sorted(set(b) ^ set(c), key=float)}")
        b_targets, c_targets = base.get("targets"), cand.get("targets")
        if b_targets != c_targets:
            raise SystemExit(f"different targets: {b_targets} vs {c_targets}")
        rows = []
        for key in sorted(b, key=float):
            delta = 100 * (
                c[key].get("success_loose_median", c[key].get("success_1e-06", 0.0))
                - b[key].get("success_loose_median", b[key].get("success_1e-06", 0.0))
            )
            b_total = b[key].get("total_ms_median", b[key].get("total_ms"))
            c_total = c[key].get("total_ms_median", c[key].get("total_ms"))
            b_med = b[key].get("median_ms_median", b[key].get("median_ms"))
            c_med = c[key].get("median_ms_median", c[key].get("median_ms"))
            total_ratio = c_total / b_total if b_total and c_total else float("nan")
            med_ratio = c_med / b_med if b_med and c_med else float("nan")
            rows.append((key, delta, total_ratio, med_ratio))
            if delta < -args.max_success_drop * 100:
                failures.append(f"{key} ms: success {delta:+.1f} pp")
            if args.min_speedup is not None:
                if not b_total or not c_total:
                    failures.append(f"{key} ms: missing total time for speed check")
                else:
                    speedup = b_total / c_total
                    if speedup < args.min_speedup:
                        failures.append(
                            f"{key} ms: total {speedup:.3f}x < required {args.min_speedup:.3f}x"
                        )
        out.update(budgets=[{"ms": float(k), "success_delta_pp": d, "total_ratio": t,
                              "median_ratio": m} for k, d, t, m in rows])  # fmt: skip
        print(f"quick-package: base #{base_job['id']} -> candidate #{cand_job['id']}")
        print(f"{'budget':>7} {'success delta':>14} {'total ratio':>12} {'median ratio':>13}")
        for k, d, t, m in rows:
            print(f"{k:>7} {d:+13.1f}pp {t:12.3f}x {m:13.3f}x")
    if args.sprt:
        from .sprt import DualGateConfig, evaluate_round_pairs

        sprt_cfg = DualGateConfig(
            quality_min_samples=1,
            speed_min_samples=1,
            require_speedup=args.min_speedup is not None,
            target_speedup=args.min_speedup if args.min_speedup is not None else 1.05,
        )
        try:
            res = evaluate_round_pairs([(base, cand)], sprt_cfg, discard_first=False)
        except ValueError as exc:
            raise SystemExit(f"cannot compare jobs: {exc}") from exc
        out["sprt"] = res.to_dict()
        print("\n" + res.to_markdown(f"Paired compare ({suite})"))
        if args.strict and res.decision != "pass":
            reason = res.reason
            if res.speed.status == "continue" and sprt_cfg.require_speedup:
                reason += "; run jobqueue sprt for sufficient paired timing rounds"
            failures.append(reason)
    if args.json:
        print(json.dumps(out, indent=2))
    if failures and args.strict:
        print("\nregressions:\n  " + "\n  ".join(failures))
        raise SystemExit(1)


def _wait_for_job(conn: sqlite3.Connection, job_id: int, timeout: float) -> sqlite3.Row:
    deadline = time.time() + timeout
    while True:
        job = _state(conn, str(job_id))
        if job["state"] in ("done", "failed", "cancelled"):
            if job["state"] != "done":
                raise SystemExit(f"job {job_id} {job['state']}: {job['error'] or ''}")
            return job
        if time.time() >= deadline:
            raise SystemExit(f"timed out waiting for job {job_id} (state {job['state']})")
        time.sleep(0.2)


def cmd_sprt(args, conn) -> None:
    """Run alternating (base, candidate) pairs on the serialized queue with SPRT stopping."""
    from .sprt import DualGateConfig, evaluate_round_pairs

    if args.min_rounds < 1 or args.max_rounds - int(args.discard_first) < args.min_rounds:
        raise SystemExit("max rounds must cover minimum measured rounds plus warmup")
    base_code = Path(args.base_code).expanduser().resolve()
    cand_code = Path(args.cand_code).expanduser().resolve()
    cfg = _build_submit_config(args)
    if args.suite == "quick-package":
        cfg["package_harness"] = str(Path(__file__).resolve().parents[1])
    sprt_cfg = DualGateConfig(
        alpha=args.alpha,
        beta=args.beta,
        speed_min_samples=args.min_rounds,
        speed_max_looks=args.max_rounds - int(args.discard_first) - args.min_rounds + 1,
        require_speedup=not args.no_require_speedup,
        target_speedup=args.min_speedup,
    )

    round_pairs: list[tuple[dict, dict]] = []
    job_ids: list[tuple[int, int]] = []
    res = None
    for rnd in range(args.max_rounds):
        order = [("base", base_code), ("cand", cand_code)]
        if rnd % 2 == 1:
            order.reverse()
        submitted = {}
        for role, tree in order:
            jid = submit(
                conn,
                f"sprt-r{rnd}-{role}",
                tree,
                args.suite,
                cfg,
                priority=args.priority,
                dedup=False,
            )
            submitted[role] = jid
        for _ in order:
            if args.local_worker:
                run_worker(args.db, once=True)
        _wait_for_job(conn, submitted["base"], args.timeout)
        _wait_for_job(conn, submitted["cand"], args.timeout)
        _, b_sum = _load_summary(conn, str(submitted["base"]), args.db)
        _, c_sum = _load_summary(conn, str(submitted["cand"]), args.db)
        round_pairs.append((b_sum, c_sum))
        job_ids.append((submitted["base"], submitted["cand"]))

        discard = args.discard_first and len(round_pairs) > 1
        res = evaluate_round_pairs(round_pairs, sprt_cfg, discard_first=discard)
        eff = len(round_pairs) - int(args.discard_first)
        tag = "warmup" if (args.discard_first and rnd == 0) else f"round {rnd}"
        print(
            f"[{tag}] jobs={submitted['base']}/{submitted['cand']} "
            f"eff_rounds={eff} decision={res.decision} "
            f"WDL={res.wdl[0]}/{res.wdl[1]}/{res.wdl[2]} "
            f"speedup={res.speedup_geo:.3f}x "
            f"speed={res.speed.status}",
            flush=True,
        )
        # Never stop on the cold warmup round unless a hard invariant/error occurred.
        if res.hard_failures:
            break
        if eff >= args.min_rounds and res.decision in ("pass", "fail"):
            break

    assert res is not None
    if eff < args.min_rounds and res.decision == "pass":
        res.decision = "continue"
        res.reason = "insufficient measured rounds"
    print("\n" + res.to_markdown(f"jobqueue sprt ({args.suite})"))
    if args.json:
        print(json.dumps({"rounds": job_ids, "sprt": res.to_dict()}, indent=2))
    if args.strict and res.decision != "pass":
        raise SystemExit(1)


def cmd_wait_idle(args, conn) -> None:
    """Block until the queue has no queued or running job.

    Subagents use this before a build/test so their compiler work does not overlap a timed job.
    """
    deadline = time.time() + args.timeout
    while True:
        busy = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE state IN ('queued','running')"
        ).fetchone()[0]
        if not busy:
            print("queue idle")
            return
        if time.time() >= deadline:
            raise SystemExit(f"queue still busy after {args.timeout:.0f}s ({busy} job(s))")
        time.sleep(0.25)


def cmd_reap(args, conn) -> None:
    n = reap(conn, args.older_than)
    print(f"reaped {n} stale job(s)")


def _wait_for_child_pid(conn: sqlite3.Connection, job_id: int) -> int | None:
    """Wait briefly for `execute` to publish the job's child/session-leader PID.

    A running job can have ``pid=NULL`` in the window between ``claim`` and the
    child's spawn. Polling that PID here is what keeps `cancel --force` from ever
    signalling a stale worker PID instead of the job's own process group.
    """
    deadline = time.monotonic() + CANCEL_PID_WAIT_S
    while True:
        row = conn.execute("SELECT pid, state FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            return None
        if row["pid"]:
            return int(row["pid"])
        if row["state"] != "running":
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(CANCEL_PID_POLL_S)


def cmd_cancel(args, conn) -> None:
    job = _state(conn, args.job)
    if job["state"] == "queued":
        conn.execute(
            "UPDATE jobs SET state='cancelled', finished_at=? WHERE id=?", (time.time(), job["id"])
        )
        conn.commit()
        print(f"cancelled {job['id']}")
    elif job["state"] == "running" and args.force:
        # pid is the job's own session leader, recorded by `execute` only after
        # the child exists. While it is NULL there is nothing safe to signal, so
        # wait for the child rather than risking the worker's process group.
        pid = job["pid"] or _wait_for_child_pid(conn, int(job["id"]))
        if not pid:
            print(
                f"job {job['id']} is starting and has no child PID yet; "
                "retry `cancel --force` shortly"
            )
            raise SystemExit(1)
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            print(f"job {job['id']} process {pid} already exited")
            return
        print(f"sent SIGTERM to job {job['id']} (process group {pid})")
    else:
        print(f"job {job['id']} is {job['state']}; use --force to stop a running job")


def cmd_fixture(args, conn) -> None:
    from .queue_quick import make_fixture

    info = make_fixture(args.config, args.out)
    print(json.dumps(info, indent=2))


def build_parser() -> argparse.ArgumentParser:
    db_parent = argparse.ArgumentParser(add_help=False)
    db_parent.add_argument("--db", type=Path, default=default_db(), help="queue database")
    ap = argparse.ArgumentParser(prog="python -m bench.jobqueue", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("submit", parents=[db_parent])
    sp.add_argument("--label", required=True)
    sp.add_argument("--code", type=Path, default=Path.cwd())
    sp.add_argument("--suite", required=True, choices=["quick-micro", "quick-package", "cmd"])
    sp.add_argument("--reps", type=int, default=21)
    sp.add_argument("--profile", default="quick")
    sp.add_argument("--budget-ms", type=float, default=10000.0)
    sp.add_argument("--case", default=None)
    sp.add_argument("--binding", action="store_true")
    sp.add_argument("--problems", type=Path, default=None)
    sp.add_argument(
        "--budgets", type=lambda s: [float(x) for x in s.split(",")], default=[1, 5, 10, 25]
    )
    sp.add_argument(
        "--targets", type=lambda s: [float(x) for x in s.split(",")], default=[1e-6, 1e-10]
    )
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--argv", nargs="+", default=None, help="argv for the cmd suite")
    sp.add_argument("--config-json", default=None)
    sp.add_argument("--timeout-s", type=float, default=None)
    sp.add_argument("--priority", type=int, default=0)
    sp.add_argument("--dedup", action="store_true")
    sp.set_defaults(func=cmd_submit)

    sp = sub.add_parser("run", parents=[db_parent])
    sp.add_argument("--once", action="store_true")
    sp.add_argument("--poll", type=float, default=0.5)
    sp.add_argument("--idle-timeout", type=float, default=None)

    def _run(args):
        run_worker(args.db, args.once, args.poll, args.idle_timeout)

    sp.set_defaults(func=_run)

    sp = sub.add_parser("status", parents=[db_parent])
    sp.add_argument("--limit", type=int, default=20)
    sp.add_argument("--state", default=None)
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("show", parents=[db_parent])
    sp.add_argument("job")
    sp.set_defaults(func=cmd_show)

    sp = sub.add_parser("wait", parents=[db_parent])
    sp.add_argument("job")
    sp.add_argument("--timeout", type=float, default=3600)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_wait)

    sp = sub.add_parser("compare", parents=[db_parent])
    sp.add_argument("base")
    sp.add_argument("candidate")
    sp.add_argument("--max-slowdown", type=float, default=0.05, help="allowed per-case slowdown")
    sp.add_argument(
        "--min-case-ms", type=float, default=0.5, help="ignore noise on cases below this"
    )
    sp.add_argument("--max-success-drop", type=float, default=0.005, help="allowed success drop")
    sp.add_argument("--min-speedup", type=float, default=None)
    sp.add_argument("--sprt", action="store_true", help="include paired dual-gate SPRT summary")
    sp.add_argument("--strict", action="store_true", help="exit 1 on a regression")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("sprt", parents=[db_parent])
    sp.add_argument("base_code", type=Path, help="baseline git tree/worktree")
    sp.add_argument("cand_code", type=Path, help="candidate git tree/worktree")
    sp.add_argument("--suite", required=True, choices=["quick-micro", "quick-package", "cmd"])
    sp.add_argument("--reps", type=int, default=21)
    sp.add_argument("--profile", default="quick")
    sp.add_argument("--budget-ms", type=float, default=10000.0)
    sp.add_argument("--case", default=None)
    sp.add_argument("--binding", action="store_true")
    sp.add_argument("--problems", type=Path, default=None)
    sp.add_argument(
        "--budgets", type=lambda s: [float(x) for x in s.split(",")], default=[1, 5, 10, 25]
    )
    sp.add_argument(
        "--targets", type=lambda s: [float(x) for x in s.split(",")], default=[1e-6, 1e-10]
    )
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--argv", nargs="+", default=None, help="argv for the cmd suite")
    sp.add_argument("--min-rounds", type=int, default=3)
    sp.add_argument("--max-rounds", type=int, default=10)
    sp.add_argument("--min-speedup", type=float, default=1.05)
    sp.add_argument("--no-require-speedup", action="store_true")
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--beta", type=float, default=0.05)
    sp.add_argument("--no-discard-first", dest="discard_first", action="store_false")
    sp.add_argument("--local-worker", action="store_true", help="run each queued job in-process")
    sp.add_argument("--priority", type=int, default=0)
    sp.add_argument("--timeout", type=float, default=3600)
    sp.add_argument("--strict", action="store_true", help="exit 1 unless dual gate passes")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_sprt)

    sp = sub.add_parser("wait-idle", parents=[db_parent])
    sp.add_argument("--timeout", type=float, default=3600)
    sp.set_defaults(func=cmd_wait_idle)

    sp = sub.add_parser("reap", parents=[db_parent])
    sp.add_argument("--older-than", type=float, default=300.0)
    sp.set_defaults(func=cmd_reap)

    sp = sub.add_parser("cancel", parents=[db_parent])
    sp.add_argument("job")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_cancel)

    sp = sub.add_parser("fixture", parents=[db_parent])
    sp.add_argument(
        "--config", default=str(Path(__file__).resolve().parent / "configs" / "quick.toml")
    )
    sp.add_argument("--out", type=Path, default=Path("data") / "quick.json")
    sp.set_defaults(func=cmd_fixture)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        args.func(args)
        return
    conn = connect(args.db)
    try:
        args.func(args, conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
