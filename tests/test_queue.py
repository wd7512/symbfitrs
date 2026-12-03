"""Tests for the local benchmark job queue.

The queue's contract: one worker claims jobs atomically, runs exactly one timing job at a
time, records a summary, and can compare two summaries without touching the benchmark code.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from bench import jobqueue as jq

SUMMARY = {
    "suite": "quick-micro",
    "cases": [
        {
            "name": "exp2",
            "median_ms": 1.0,
            "min_ms": 0.9,
            "nfev": 3,
            "steps": 2,
            "loss": 0.0,
            "status": "Converged",
        },
    ],
}


def make_repo(path: Path) -> Path:
    repo = path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "a.txt").write_text("a\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"],
        cwd=repo,
        check=True,
    )
    return repo


def write_summary_argv(median: float) -> list[str]:
    doc = json.loads(json.dumps(SUMMARY))
    doc["cases"][0]["median_ms"] = median
    return [
        sys.executable,
        "-c",
        "import json, os, pathlib; "
        f"pathlib.Path(os.environ['OUT']).write_text(json.dumps({doc!r}))",
    ]


def submit_cmd(conn, repo: Path, label: str, argv: list[str], dedup: bool = False, **cfg) -> int:
    return jq.submit(conn, label, repo, "cmd", {"argv": argv, **cfg}, dedup=dedup)


def test_tree_hash_tracks_worktree_changes(tmp_path):
    repo = make_repo(tmp_path)
    a = jq.tree_hash(repo)
    assert a == jq.tree_hash(repo)
    (repo / "a.txt").write_text("changed\n")
    b = jq.tree_hash(repo)
    assert a != b
    (repo / "a.txt").write_text("a\n")
    (repo / "new.txt").write_text("new\n")
    assert jq.tree_hash(repo) != a


def test_claim_is_atomic_and_finish_records_summary(tmp_path):
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        jid = submit_cmd(conn, repo, "one", write_summary_argv(1.0))
        # two connections race for the same single job
        other = jq.connect(db)
        try:
            first = jq.claim(conn)
            assert first is not None and first["id"] == jid
            assert jq.claim(other) is None
        finally:
            other.close()
        jq.finish(conn, jid, "done", 0, SUMMARY, None)
        job = jq.get_job(conn, str(jid))
        assert job["state"] == "done"
        assert json.loads(job["summary"])["cases"][0]["name"] == "exp2"
    finally:
        conn.close()


def test_worker_runs_cmd_and_writes_artifacts(tmp_path):
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        jid = submit_cmd(conn, repo, "e2e", write_summary_argv(0.5))
    finally:
        conn.close()
    jq.run_worker(db, once=True)
    conn = jq.connect(db)
    try:
        job = jq.get_job(conn, str(jid))
        assert job["state"] == "done", job["error"]
        assert job["exit_code"] == 0
        out = jq.job_dir(db, jid)
        assert (out / "summary.json").exists()
        assert (out / "meta.json").exists()
        assert (out / "stdout.log").exists()
        assert (out / "stderr.log").exists()
    finally:
        conn.close()


def test_worker_timeout_marks_failed(tmp_path):
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        jid = submit_cmd(
            conn, repo, "slow", [sys.executable, "-c", "import time; time.sleep(10)"], timeout_s=0.2
        )
    finally:
        conn.close()
    t0 = time.time()
    jq.run_worker(db, once=True)
    assert time.time() - t0 < 5
    conn = jq.connect(db)
    try:
        job = jq.get_job(conn, str(jid))
        assert job["state"] == "failed"
        assert "timeout" in (job["error"] or "")
    finally:
        conn.close()


def _summary(median: float) -> dict:
    doc = json.loads(json.dumps(SUMMARY))
    doc["cases"][0]["median_ms"] = median
    return doc


def test_submit_dedup_and_compare(tmp_path, capsys):
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        a = submit_cmd(conn, repo, "base", write_summary_argv(1.0))
        b = submit_cmd(conn, repo, "cand", write_summary_argv(0.5))
        assert submit_cmd(conn, repo, "base", write_summary_argv(1.0), dedup=True) == a
        for median in (1.0, 0.5):
            job = jq.claim(conn)
            assert job is not None
            jq.finish(conn, int(job["id"]), "done", 0, _summary(median), None)
    finally:
        conn.close()
    # compare through the CLI entry point, including the strict regression check
    jq.main(["compare", str(a), str(b), "--db", str(db), "--strict", "--min-speedup", "1.5"])
    text = capsys.readouterr().out
    assert "geomean 2.000x" in text
    assert "1.000 -> 0.500 ms: 2.000x" in text


def test_wait_idle_returns_when_queue_is_empty(tmp_path, capsys):
    db = tmp_path / "q.db"
    jq.main(["wait-idle", "--db", str(db), "--timeout", "1"])
    assert "queue idle" in capsys.readouterr().out


def test_compare_flags_slowdown(tmp_path):
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        a = submit_cmd(conn, repo, "base", write_summary_argv(0.5))
        b = submit_cmd(conn, repo, "cand", write_summary_argv(1.0))
        for jid in (a, b):
            job = jq.claim(conn)
            doc = json.loads(json.dumps(SUMMARY))
            doc["cases"][0]["median_ms"] = 0.5 if jid == a else 1.0
            jq.finish(conn, int(job["id"]), "done", 0, doc, None)
    finally:
        conn.close()
    with pytest.raises(SystemExit) as exc:
        jq.main(["compare", str(a), str(b), "--db", str(db), "--strict"])
    assert exc.value.code == 1


def test_force_cancel_stops_the_job_not_the_worker(tmp_path):
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        jid = submit_cmd(conn, repo, "long", [sys.executable, "-c", "import time; time.sleep(30)"])
    finally:
        conn.close()
    import threading

    worker = threading.Thread(target=jq.run_worker, args=(db,), kwargs={"once": True})
    t0 = time.time()
    worker.start()
    conn = jq.connect(db)
    try:
        while True:  # wait until the worker has recorded the job's own pid
            job = jq.get_job(conn, str(jid))
            if (
                job["state"] == "running"
                and job["pid"]
                and (jq.job_dir(db, jid) / "stdout.log").exists()
            ):
                break
            assert time.time() - t0 < 10
            time.sleep(0.05)
        import os

        assert job["pid"] != os.getpid()  # the worker runs in this process
        jq.main(["cancel", str(jid), "--force", "--db", str(db)])
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert time.time() - t0 < 10
        job = jq.get_job(conn, str(jid))
        assert job["state"] == "failed"
    finally:
        conn.close()


def test_claim_leaves_pid_null_until_child_is_spawned(tmp_path):
    """A claimed job must not publish the worker's PID as the job's PID."""
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        jid = submit_cmd(conn, repo, "starting", write_summary_argv(1.0))
        job = jq.claim(conn)
        assert job is not None
        assert job["id"] == jid
        assert job["state"] == "running"
        assert job["pid"] is None
    finally:
        conn.close()


def test_force_cancel_waits_for_child_pid_in_start_window(tmp_path, monkeypatch):
    """`--force` must wait for the child PID, never signal the worker's group."""
    import os
    import signal
    import threading

    monkeypatch.setattr(jq, "CANCEL_PID_WAIT_S", 1.0)
    monkeypatch.setattr(jq, "CANCEL_PID_POLL_S", 0.01)
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    child = None
    publisher = None
    try:
        jid = submit_cmd(
            conn, repo, "starting", [sys.executable, "-c", "import time; time.sleep(3)"]
        )
        # Exact race window: claimed/running, but no child PID has been recorded.
        job = jq.claim(conn)
        assert job["pid"] is None

        # Stand in for `execute`: publish a real session leader after a short delay.
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(3)"], start_new_session=True
        )

        def publish_child_pid():
            time.sleep(0.1)
            c = jq.connect(db)
            try:
                c.execute("UPDATE jobs SET pid=? WHERE id=?", (child.pid, jid))
                c.commit()
            finally:
                c.close()

        publisher = threading.Thread(target=publish_child_pid, daemon=True)
        publisher.start()
        jq.main(["cancel", str(jid), "--force", "--db", str(db)])
        # The child (not the worker/test process) received the signal.
        assert child.wait(timeout=2) == -signal.SIGTERM
    finally:
        if child is not None and child.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=2)
        if publisher is not None:
            publisher.join(timeout=2)
        conn.close()


def test_force_cancel_reports_when_child_pid_never_appears(tmp_path, monkeypatch, capsys):
    """With no child PID to signal, `--force` reports the problem and fails fast."""
    monkeypatch.setattr(jq, "CANCEL_PID_WAIT_S", 0.1)
    monkeypatch.setattr(jq, "CANCEL_PID_POLL_S", 0.01)
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        jid = submit_cmd(conn, repo, "starting", [sys.executable, "-c", "pass"])
        job = jq.claim(conn)
        assert job["pid"] is None
        with pytest.raises(SystemExit) as exc:
            jq.main(["cancel", str(jid), "--force", "--db", str(db)])
        assert exc.value.code == 1
        assert "no child PID" in capsys.readouterr().out
        assert jq.get_job(conn, str(jid))["state"] == "running"
        assert jq.get_job(conn, str(jid))["pid"] is None
    finally:
        conn.close()


def test_force_cancel_during_worker_start_window_is_bounded(tmp_path, monkeypatch):
    """Stress the real worker's start window with a short-lived, bounded job."""
    import threading

    monkeypatch.setattr(jq, "CANCEL_PID_WAIT_S", 1.0)
    monkeypatch.setattr(jq, "CANCEL_PID_POLL_S", 0.01)
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        jid = submit_cmd(
            conn, repo, "start-window", [sys.executable, "-c", "import time; time.sleep(3)"]
        )
    finally:
        conn.close()

    worker = threading.Thread(target=jq.run_worker, args=(db,), kwargs={"once": True}, daemon=True)
    t0 = time.monotonic()
    worker.start()
    try:
        conn = jq.connect(db)
        try:
            deadline = t0 + 2.0
            while jq.get_job(conn, str(jid))["state"] != "running":
                assert time.monotonic() < deadline
                time.sleep(0.01)
        finally:
            conn.close()
        # Cancel as soon as the job is running: the child PID may not exist yet.
        jq.main(["cancel", str(jid), "--force", "--db", str(db)])
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert time.monotonic() - t0 < 8
        conn = jq.connect(db)
        try:
            assert jq.get_job(conn, str(jid))["state"] == "failed"
        finally:
            conn.close()
    finally:
        worker.join(timeout=5)


def test_wait_on_cancelled_job_reports_without_timing(tmp_path, capsys):
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        jid = submit_cmd(conn, repo, "never", [sys.executable, "-c", "pass"])
    finally:
        conn.close()
    jq.main(["cancel", str(jid), "--db", str(db)])
    with pytest.raises(SystemExit) as exc:
        jq.main(["wait", str(jid), "--db", str(db)])
    assert exc.value.code == 1
    assert "cancelled" in capsys.readouterr().out


def test_compare_with_sprt_flag(tmp_path, capsys):
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        a = submit_cmd(conn, repo, "base", write_summary_argv(1.0))
        b = submit_cmd(conn, repo, "cand", write_summary_argv(0.7))
        for median in (1.0, 0.7):
            job = jq.claim(conn)
            jq.finish(conn, int(job["id"]), "done", 0, _summary(median), None)
    finally:
        conn.close()
    jq.main(["compare", str(a), str(b), "--db", str(db), "--sprt", "--min-speedup", "1.1"])
    out = capsys.readouterr().out
    assert "Paired compare (quick-micro)" in out
    assert "1.4286x" in out


def test_strict_saved_pair_requires_speed_evidence(tmp_path, capsys):
    repo = make_repo(tmp_path)
    db = tmp_path / "q.db"
    conn = jq.connect(db)
    try:
        a = submit_cmd(conn, repo, "base", write_summary_argv(1.0))
        b = submit_cmd(conn, repo, "cand", write_summary_argv(2.0))
        for median in (1.0, 2.0):
            job = jq.claim(conn)
            jq.finish(conn, int(job["id"]), "done", 0, _summary(median), None)
    finally:
        conn.close()
    with pytest.raises(SystemExit) as exc:
        jq.main(
            [
                "compare",
                str(a),
                str(b),
                "--db",
                str(db),
                "--sprt",
                "--strict",
                "--min-speedup",
                "1.05",
            ]
        )
    assert exc.value.code == 1
    assert "run jobqueue sprt for sufficient paired timing rounds" in capsys.readouterr().out


def test_sprt_alternates_order_and_stops_early(tmp_path, capsys):
    (tmp_path / "base").mkdir()
    (tmp_path / "cand").mkdir()
    base = make_repo(tmp_path / "base")
    cand = make_repo(tmp_path / "cand")
    cases_b = [
        {
            "name": f"c{i}",
            "median_ms": 1.0,
            "min_ms": 0.9,
            "nfev": 3,
            "steps": 2,
            "loss": 0.0,
            "status": "Converged",
        }
        for i in range(9)
    ]
    cases_c = [
        {
            "name": f"c{i}",
            "median_ms": 0.8,
            "min_ms": 0.7,
            "nfev": 3,
            "steps": 2,
            "loss": 0.0,
            "status": "Converged",
        }
        for i in range(9)
    ]
    (base / "payload.json").write_text(json.dumps({"suite": "quick-micro", "cases": cases_b}))
    (cand / "payload.json").write_text(json.dumps({"suite": "quick-micro", "cases": cases_c}))
    script = "import os, shutil; shutil.copyfile('payload.json', os.environ['OUT'])\n"
    (base / "emit.py").write_text(script)
    (cand / "emit.py").write_text(script)
    argv = [sys.executable, "emit.py"]
    db = tmp_path / "q.db"
    jq.main(
        [
            "sprt",
            str(base),
            str(cand),
            "--db",
            str(db),
            "--suite",
            "cmd",
            "--argv",
            *argv,
            "--min-rounds",
            "3",
            "--max-rounds",
            "10",
            "--min-speedup",
            "1.05",
            "--local-worker",
            "--strict",
        ]
    )
    out = capsys.readouterr().out
    assert "jobqueue sprt (cmd): **PASS**" in out
    # Early stopped well before max_rounds=10 (1 warmup + 3 effective rounds = 8 jobs)
    conn = jq.connect(db)
    try:
        rows = conn.execute("SELECT label FROM jobs ORDER BY id").fetchall()
    finally:
        conn.close()
    assert len(rows) < 20
    assert rows[0]["label"].endswith("base") and rows[2]["label"].endswith("cand")  # alternating


@pytest.fixture
def package_summary(tmp_path, monkeypatch):
    from argparse import Namespace

    from bench import queue_quick

    repo = make_repo(tmp_path)
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps({"problems": [{"pid": "p", "starts": [["s", []]]}]}))
    monkeypatch.setattr("bench.fitter.run.bench_package", lambda *args, **kwargs: None)

    def build(label, statuses, budget=5, elapsed=1.0):
        repeats = iter(statuses)

        def metrics(_path, budgets, targets):
            status = next(repeats)
            case = {
                "key": "p::s",
                "status": status,
                "best_loss": 1.0 if status == "failure" else 0.0,
                "elapsed_ms": elapsed,
                "n_nonfinite": 0,
                "ok": [status == "converged"],
            }
            return {
                "budgets": list(budgets),
                "targets": list(targets),
                "cases": [case],
                "per_budget": {
                    f"{budget:g}": {
                        "success_1e-06": float(case["ok"][0]),
                        "median_ms": elapsed,
                        "total_ms": elapsed,
                    }
                },
            }

        monkeypatch.setattr(queue_quick, "_package_metrics", metrics)
        args = Namespace(
            problems=fixture,
            installed_code=None,
            budgets=[budget],
            targets=[1e-6],
            records=None,
            reps=len(statuses),
            warmup=0,
            seed=42,
        )
        return queue_quick.run_package(args, repo, tmp_path / f"{label}.json")

    return build


@pytest.mark.parametrize("failed_rep", range(3))
def test_quick_package_rejects_failure_in_any_repeat(package_summary, failed_rep):
    from bench.sprt import evaluate_round_pairs

    baseline = package_summary("base", ["converged"] * 3)
    statuses = ["converged"] * 3
    statuses[failed_rep] = "failure"
    candidate = package_summary("cand", statuses, elapsed=0.5)

    result = evaluate_round_pairs([(baseline, candidate)] * 3, discard_first=False)
    assert result.decision == "fail"
    assert len(result.hard_failures) == 3
    assert f"rep{failed_rep + 1}/p::s" in result.hard_failures[0]


def test_quick_package_saved_checkpoints_are_recovered_and_checked(package_summary):
    from bench.sprt import DualGateConfig, evaluate_round_pairs

    baseline = package_summary("base", ["converged"] * 3, budget=5)
    candidate = package_summary("cand", ["converged"] * 3, budget=25)
    assert baseline["budgets"] == [5]
    assert baseline["targets"] == [1e-6]

    # Older jobs only stored the ordered checkpoint metadata on each run.
    for summary in (baseline, candidate):
        del summary["budgets"]
        del summary["targets"]

    cfg = DualGateConfig(require_speedup=False)
    assert evaluate_round_pairs([(baseline, baseline)], cfg).decision == "pass"
    with pytest.raises(ValueError, match="mismatched quick-package budgets or targets"):
        evaluate_round_pairs([(baseline, candidate)], cfg)

    baseline["runs"][-1]["targets"] = [1e-8]
    with pytest.raises(ValueError, match="inconsistent targets across repetitions"):
        evaluate_round_pairs([(baseline, baseline)], cfg)


def _package_summary(total_ms, budget=5):
    return {
        "suite": "quick-package",
        "per_budget": {
            f"{budget}": {
                "success_loose_median": 1.0,
                "total_ms_median": total_ms,
                "median_ms_median": total_ms,
            }
        },
    }


def test_compare_package_enforces_min_speedup(monkeypatch, capsys):
    from argparse import Namespace

    summaries = {"b": _package_summary(10.0), "c": _package_summary(1000.0)}
    monkeypatch.setattr(jq, "_load_summary", lambda conn, ref, db: ({"id": 1}, summaries[ref]))
    args = Namespace(
        base="b",
        candidate="c",
        db=None,
        sprt=False,
        json=False,
        strict=True,
        min_speedup=1.05,
        max_slowdown=0.05,
        min_case_ms=0.5,
        max_success_drop=0.005,
    )
    with pytest.raises(SystemExit) as exc:
        jq.cmd_compare(args, None)
    assert exc.value.code == 1
    assert "total 0.010x < required 1.050x" in capsys.readouterr().out


def test_compare_package_rejects_mismatched_budgets(monkeypatch):
    from argparse import Namespace

    summaries = {"b": _package_summary(10.0, budget=5), "c": _package_summary(10.0, budget=25)}
    monkeypatch.setattr(jq, "_load_summary", lambda conn, ref, db: ({"id": 1}, summaries[ref]))
    args = Namespace(
        base="b",
        candidate="c",
        db=None,
        sprt=False,
        json=False,
        strict=True,
        min_speedup=None,
        max_slowdown=0.05,
        min_case_ms=0.5,
        max_success_drop=0.005,
    )
    with pytest.raises(SystemExit) as exc:
        jq.cmd_compare(args, None)
    assert "different budgets" in str(exc.value)
