"""Exercise the runner's offline inputs and its artifact retry boundary."""

import hashlib
import os
import shutil
import socket
import subprocess
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest

from bench import fetch_sagefit, prepare


def test_offline_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "OUT", tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *_: pytest.fail("unexpected clone"))
    monkeypatch.setattr(socket, "socket", lambda *_: pytest.fail("unexpected network"))
    prepare.main([])
    with np.load(tmp_path / "stringer2019/gratings.npz") as data:
        assert data["x"].shape == data["y"].shape
        assert len(data["cell_ids"]) == len(data["x"]) >= 300
        np.testing.assert_allclose(np.linalg.norm(data["y"], axis=1), 100)
    assert len(list((tmp_path / "nist").glob("*.dat"))) == 27
    problems = tmp_path / "fitbenchmarking/examples/benchmark_problems"
    assert {p.name for p in problems.iterdir()} == {
        "Neutron",
        "Muon",
        "simple_tests",
        "Mantid_System_Test_Data",
    }


@pytest.mark.parametrize("key", ["nist", "fitbenchmarking", "stringer2019"])
def test_corrupt_fixture_is_never_published(key, tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "OUT", tmp_path)
    monkeypatch.setitem(prepare.DIGESTS, key, "wrong")
    with pytest.raises(SystemExit, match="checksum"):
        prepare.main([key])
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(
    not shutil.which("jq") or not shutil.which("bash"), reason="requires runner shell"
)
@pytest.mark.parametrize(
    ("labels", "failure", "success"),
    [
        ('["1","2"]', "once", True),
        ('["pooled"]', "none", True),
        ('["1","2"]', "missing", False),
        ('["1"]', "empty", False),
        ("[]", "none", False),
        ('["1"]', "no-upload", False),
        ('["pooled"]', "no-upload", False),
    ],
)
def test_gate_download(tmp_path, labels, failure, success):
    workflow = Path(".github/workflows/gate-v2.yml").read_text()
    script = dedent(workflow.split("run: &summaries |\n")[1].split("      - name:")[0])
    # Execute the deployed shell with a local stand-in for the hosted runner CLI.
    fake = """
    sleep() { :; }
    gh() {
        [[ "$*" == "run download 123 --name gate-v2-ltc-"*" --dir "* ]] || return 1
        echo "$5" >> attempts
        if [[ "$FAIL" == no-upload ]]; then return 1; fi
        if [[ "$FAIL" == once && ! -f attempted ]]; then touch attempted; return 1; fi
        if [[ "$FAIL" == missing && "$5" == gate-v2-ltc-2 ]]; then return 1; fi
        if [[ "$FAIL" == empty ]]; then return 0; fi
        echo '{}' > "$7/summary.json"
    }
    """
    result = subprocess.run(
        ["bash", "-c", fake + script],
        cwd=tmp_path,
        env=dict(
            os.environ,
            STAGE="ltc",
            LABELS=labels,
            GITHUB_RUN_ID="123",
            FAIL=failure,
            RETRY="false" if failure == "no-upload" else "true",
            TMPDIR=str(tmp_path),
        ),
    )
    assert (result.returncode == 0) == success
    if failure == "no-upload":
        assert len((tmp_path / "attempts").read_text().splitlines()) == 1
    elif failure == "missing":
        assert (tmp_path / "attempts").read_text().count("gate-v2-ltc-2") == 4


def test_sagefit_rejects_unrelated_directory(tmp_path):
    with pytest.raises(SystemExit, match="not a SAGE-Fit clone"):
        fetch_sagefit.checkout(tmp_path)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    with pytest.raises(SystemExit, match="must have origin"):
        fetch_sagefit.checkout(tmp_path)


def test_sagefit_reuses_expected_clone(tmp_path, monkeypatch):
    source = tmp_path / "source"
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "--allow-empty",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True)
    monkeypatch.setattr(fetch_sagefit, "URL", str(source))
    monkeypatch.setattr(fetch_sagefit, "COMMIT", commit.strip())
    dest = tmp_path / "sagefit"
    fetch_sagefit.checkout(dest)
    fetch_sagefit.checkout(dest)


@pytest.mark.skipif(not shutil.which("bash"), reason="requires runner shell")
@pytest.mark.parametrize(
    ("base", "built", "wheel"),
    [
        ("abc", "abc", "base/b.whl"),  # the base's own wheel, from its build job
        ("old", "abc", "anchor/a.whl"),  # `Gate: fix`: the anchor is built on the runner
        ("pypi:1.2.3", "pypi:1.2.3", "pypi:1.2.3"),
    ],
)
def test_gate_installs_the_base_it_reports(tmp_path, base, built, wheel):
    workflow = Path(".github/workflows/gate-v2.yml").read_text()
    step = workflow.split("name: Install paired builds")[1].split("run: |\n")[1]
    script = dedent(step.split("      - if:")[0])
    fake = """
    bash() {
        if [[ $2 == build ]]; then mkdir "$6" && touch "$6/a.whl"; else echo "${@:2}" > installed; fi
    }
    """
    for name in ("base/b.whl", "candidate/c.whl", "cases/cases.json"):
        (tmp_path / name).parent.mkdir()
        (tmp_path / name).write_text(name)
    digest = lambda name: hashlib.sha256(name.encode()).hexdigest()  # noqa: E731
    subprocess.run(
        ["bash", "-ec", fake + script],
        cwd=tmp_path,
        check=True,
        env=dict(
            os.environ,
            RUNNER_TEMP=str(tmp_path),
            GITHUB_ENV=str(tmp_path / "env"),
            BASE_SHA=base,
            BUILT_SHA=built,
            BASE_HASH=digest("base/b.whl"),
            CAND_HASH=digest("candidate/c.whl"),
            CASES_HASH=digest("cases/cases.json"),
        ),
    )
    installed = (tmp_path / "installed").read_text().split()
    assert installed[2] == (wheel if wheel.startswith("pypi:") else f"{tmp_path}/{wheel}")
