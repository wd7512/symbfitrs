"""Exercise the runner's offline inputs and its artifact retry boundary."""

import os
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

from bench import fetch


def test_offline_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "OUT", tmp_path)
    monkeypatch.setattr(fetch, "fetch_repo", lambda *_: pytest.fail("unexpected clone"))
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *_: pytest.fail("unexpected URL"))
    fetch.main(["nist-pinned", "fitbenchmarking"])
    assert len(list((tmp_path / "nist").glob("*.dat"))) == 27
    problems = tmp_path / "fitbenchmarking/examples/benchmark_problems"
    assert {p.name for p in problems.iterdir()} == {
        "Neutron",
        "Muon",
        "simple_tests",
        "Mantid_System_Test_Data",
    }
    monkeypatch.setitem(fetch.DIGESTS, "nist", "wrong")
    with pytest.raises(SystemExit, match="checksum"):
        fetch.main(["nist"])


def test_corrupt_recording_is_never_published(tmp_path, monkeypatch):
    monkeypatch.setattr(
        fetch.urllib.request, "urlretrieve", lambda _, path: path.write_bytes(b"partial")
    )
    with pytest.raises(SystemExit, match="checksum"):
        fetch.fetch_stringer2019(tmp_path)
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
            TMPDIR=str(tmp_path),
        ),
    )
    assert (result.returncode == 0) == success
