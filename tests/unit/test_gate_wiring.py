"""Gate v2 wiring: PR options, Bench lines, auto-merge rules and the pre-release sign test."""

import pytest

from bench.gate import automerge, pr
from bench.gate.prerelease import sign_test


def test_pr_options():
    assert pr.options("Fixes #1\n\nGate: speed\nPerf: yes\n") == ("speed", True)
    assert pr.options("Gate: speed rust_ms\n") == ("speed", False)  # old metric suffix
    assert pr.options("nothing declared") == ("feature", False)
    assert pr.options(None) == ("feature", False)


def test_bench_line_takes_the_last_trailer():
    assert pr.bench_line("Subject\n\nBody\n\nBench: 0123456789ab\n") == "0123456789ab"
    assert pr.bench_line("Bench: 0123456789ab\nBench: ba9876543210") == "ba9876543210"
    assert pr.bench_line("Bench: 0123") is None
    assert pr.bench_line("no trailer") is None


def _file(name, status="modified", previous=None):
    entry = {"filename": name, "status": status}
    if previous:
        entry["previous_filename"] = previous
    return entry


def test_auto_merge_paths():
    ok = [
        _file("src/fit.rs"),
        _file("python/symbfitrs/__init__.py"),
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
    ]
    assert len(automerge.path_reasons(owner)) == len(owner)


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
