"""Gate v2 wiring: PR options, Bench lines, auto-merge rules and the pre-release sign test."""

from pathlib import Path

import pytest

from bench.gate import automerge, pr
from bench.gate.prerelease import sign_test


def test_pr_options():
    assert pr.options("Fixes #1\n\nGate: speed\nPerf: yes\n") == ("speed", True)
    assert pr.options("Gate: speed rust_ms\n") == ("speed", False)  # old metric suffix
    assert pr.options("nothing declared") == ("feature", False)
    assert pr.options(None) == ("feature", False)
    assert pr.options("Gate: Speed\n") == ("speed", False)
    assert pr.options("Gate: feature.\n") == ("feature", False)
    for typo in ("Gate: speeed\n", "Gate:\n", "gate: fast\n"):
        with pytest.raises(ValueError, match="unknown gate mode"):
            pr.options(typo)


@pytest.mark.parametrize(
    "files,skip",
    [
        (["docs/a.md", "bench/competitive/x.py", ".github/changes/1.md", "README.md"], True),
        (["docs/a.md", "src/fit.rs"], False),
        (["uv.lock"], False),
        (["python/symbfitrs/README.md"], False),
        ([], False),
    ],
)
def test_speed_test_is_skipped_only_when_nothing_reaches_the_build(files, skip):
    assert pr.cannot_affect_speed(files) is skip


def _file(name, status="modified", previous=None):
    entry = {"filename": name, "status": status}
    if previous:
        entry["previous_filename"] = previous
    return entry


def test_auto_merge_paths():
    ok = [
        _file("src/fit.rs"),
        _file("tests/unit/test_new.py", "added"),
        _file("CHANGELOG.md"),
        _file(".github/changes/x.md", "added"),
        _file("src/old.rs", "removed"),
    ]
    assert automerge.path_reasons(ok) == []
    owner = [
        _file("bench/gate/policy.toml"),
        _file(".github/workflows/ci.yml"),
        _file("Cargo.toml"),
        _file("tests/unit/test_architecture.py"),  # a budget change edits an existing test
        _file("tests/unit/test_x.py", "removed"),
        _file("src/new.rs", "renamed", previous="bench/old.rs"),
        _file("python/symbfitrs/__init__.py"),  # runs at import, outside the gate's scan
    ]
    assert len(automerge.path_reasons(owner)) == len(owner)


def _patch(name, *lines, status="modified"):
    return {
        "filename": name,
        "status": status,
        "patch": "@@ -1 +1 @@\n" + "".join(f"+{x}\n" for line in lines for x in line.split("\n")),
    }


def test_content_scan_passes_plain_code():
    files = [
        _patch(
            "src/fit.rs",
            "use std::collections::{HashMap, HashSet};",
            "use std::{",
            "    sync::Arc,",
            "    time::Instant,",
            "};",
            "use crate::solvers::core::{solve, Opts};",
            "/// Aborts in the LM core; see core.rs.",
            "fn run_all(e: &Expr, x: f64) -> f64 { e.eval(x).mul_add(2.0, 1.0) }",
        ),
        _patch(
            "tests/unit/test_new.py",
            "import numpy as np, math",
            "from bench.gate import pr",
            "import re",
            "def test_x(monkeypatch):",
            "    assert re.compile('a').match('a')",
            status="added",
        ),
        _patch("tests/fit_cases.rs", "#[test]", "fn fits() {}", status="added"),
        {"filename": "src/old.rs", "status": "removed", "patch": None},
        {"filename": "CHANGELOG.md", "status": "modified", "patch": None},
    ]
    assert automerge.content_reasons(files) == []


@pytest.mark.parametrize(
    "name,line",
    [
        ("src/a.rs", "unsafe { *p = 1 }"),
        ("src/a.rs", 'extern "C" { fn system(c: *const u8) -> i32; }'),
        ("src/a.rs", "use std::fs::write;"),
        ("src/a.rs", "use std::{fs, io};"),
        ("src/a.rs", 'let _ = std :: process :: Command::new("sh");'),
        ("src/a.rs", "use core::ptr;"),
        ("src/a.rs", 'let k = env!("TOKEN");'),
        ("src/a.rs", 'const B: &[u8] = include_bytes!("/etc/passwd");'),
        ("src/a.rs", '#[path = "../../bench/x.rs"] mod x;'),
        ("src/a.rs", "#[no_mangle] pub fn f() {}"),
        ("src/a.rs", 'py.import("os")?;'),
        ("src/a.rs", 'py.run(c"print(1)", None, None)?;'),
        ("src/a.rs", 'core::arch::asm!("nop");'),
        ("src/a.rs", "use ::std::fs;"),
        ("src/a.rs", "use std as s;"),
        ("src/a.rs", "use core as c;"),
        ("src/a.rs", "pub use alloc;"),
        ("src/a.rs", "use {core, std::f64};"),
        ("src/a.rs", "use std::{collections::{HashMap}, fs};"),
        ("src/a.rs", "use std::{\n    collections::HashMap,\n    process,\n};"),
        ("src/a.rs", 'let s = "//"; unsafe { f() }'),
        ("src/a.rs", "fn f(py: Python<'_>) {}"),
        ("src/a.rs", "use pyo3::types::PyModule;"),
        ("src/python.rs", "// a harmless comment"),
        ("tests/unit/test_new.py", "import os"),
        ("tests/unit/test_new.py", "import json, subprocess"),
        ("tests/unit/test_new.py", "from socket import socket"),
        ("tests/unit/test_new.py", "__import__('os')"),
        ("tests/unit/test_new.py", "x = getattr(np, 'lib')"),
        ("tests/unit/test_new.py", "Path('~/.bashrc').write_text('x')"),
        ("tests/conftest.py", "import os"),
        ("tests/unit/test_new.py", "def pytest_sessionstart(session): pass"),
        ("tests/unit/helper.py", "x = 1"),
    ],
)
def test_content_scan_sends_risky_code_to_owner(name, line):
    assert automerge.content_reasons([_patch(name, line, status="added")])


def test_content_scan_needs_the_patch():
    # GitHub omits the patch for large or binary diffs; then nothing was read, so the owner reads it.
    assert automerge.content_reasons([{"filename": "src/big.rs", "status": "modified"}])


def test_changes_to_the_solvers_own_tests_go_to_the_owner():
    base = "fn a() {}\n\n#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n"

    def reasons(patch):
        entry = {"filename": "src/a.rs", "status": "modified", "patch": patch}
        return automerge.inline_test_reasons([entry], lambda name: base)

    assert not reasons("@@ -1,2 +1,2 @@\n-fn a() {}\n+fn a() { b() }\n ")
    assert reasons("@@ -4,3 +4,3 @@\n mod tests {\n-    fn t() {}\n+    fn t() { return; }\n }")
    assert reasons("@@ -5,2 +5,3 @@\n     fn t() {}\n+    fn u() {}\n }")
    assert reasons(None)
    assert reasons("@@ -1,2 +1,3 @@\n+#[cfg(any())]\n fn a() {}\n ")


def test_three_failed_builds_go_to_the_owner():
    fails = [{"pr": 7, "runtime": str(i), "result": "fail"} for i in range(3)]
    assert automerge.history_reasons(fails, "7")
    assert not automerge.history_reasons(fails[:2] * 2, "7")
    assert not automerge.history_reasons(fails, "8")


def test_auto_merge_waits_for_every_other_check():
    runs = [
        {"name": "static", "status": "completed", "conclusion": "success"},
        {"name": "release", "status": "completed", "conclusion": "skipped"},
        {"name": "gate-v2-automerge", "status": "in_progress", "conclusion": None},
    ]
    assert automerge.check_reasons(runs, ("gate-v2-automerge",)) == []
    runs.append({"name": "Paired tier2", "status": "completed", "conclusion": "failure"})
    assert automerge.check_reasons(runs, ("gate-v2-automerge",)) == ["check Paired tier2: failure"]


@pytest.mark.parametrize(
    ("lost", "gained", "p"),
    [(0, 0, 1.0), (2, 1, 0.5), (5, 0, 1 / 32), (10, 10, 0.5880985260009766)],
)
def test_sign_test(lost, gained, p):
    assert sign_test(lost, gained) == pytest.approx(p)


@pytest.mark.parametrize("mode", ["speed", "accuracy", "simplify"])
def test_modes_that_prove_a_gain_may_merge(mode):
    assert automerge.mode_reasons(mode) == []


@pytest.mark.parametrize("mode", ["feature", "memory", "", "Speed", "speed ", "unknown"])
def test_other_modes_go_to_the_owner(mode):
    # An allowlist: feature, a missing mode and anything not spelled exactly go to the owner.
    assert automerge.mode_reasons(mode)


def test_automerge_judges_the_mode_the_gate_ran_in():
    ci = Path(".github/workflows/ci.yml").read_text()
    gate = Path(".github/workflows/gate-v2.yml").read_text()
    script = Path(".github/gate-automerge.py").read_text()
    assert "GATE_MODE: ${{ needs.gate-v2-ltc.outputs.mode }}" in ci
    assert "value: ${{ jobs.plan.outputs.mode }}" in gate
    assert "mode_reasons(MODE)" in script


def test_gate_runs_are_never_cancelled_and_take_turns_per_build():
    ci = Path(".github/workflows/ci.yml").read_text()
    # Only the static job cancels: a cancelled gate run would leave no ledger entry.
    assert ci.count("cancel-in-progress: true") == 1
    assert "group: static-" in ci
    for stage in ("stc", "ltc"):
        assert f"group: gate-{stage}-${{{{ needs.build-key.outputs.key }}}}" in ci
    assert ci.count("cancel-in-progress: false") == 2


def test_prerelease_reuses_native_workload_and_isolates_quality(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from bench.gate import prerelease as pre

    args = SimpleNamespace(base_python="a", cand_python="b", base_sha="base", cand_sha="cand")
    native = [{"id": "native"}]
    portable = {"timed": [{"id": "portable"}], "frontier": []}
    calls = {
        "portable_stage_cases": Mock(return_value=portable),
        "quality_run": Mock(return_value=({"lost": []}, {})),
        "build_compact_v6_workload": Mock(return_value=native),
        "stage_cases": Mock(return_value={"timed": native}),
        "timing_run": Mock(return_value={"m": {"high": 1.0}}),
        "batch": Mock(return_value={}),
        "full_workload": Mock(return_value={"p_value": 1.0}),
    }
    for name, mock in calls.items():
        monkeypatch.setattr(pre, name, mock)
    assert pre.evidence(args)["passed"]
    calls["portable_stage_cases"].assert_called_once_with("ltc")
    calls["quality_run"].assert_called_once_with(
        "a", "b", portable["timed"], [], pre.stc_ids(), pre.PORTABLE_ENV
    )
    calls["build_compact_v6_workload"].assert_called_once_with()
    calls["stage_cases"].assert_called_once_with("ltc", native)
    for name in ("timing_run", "batch", "full_workload"):
        assert calls[name].call_args.args[2] is native
