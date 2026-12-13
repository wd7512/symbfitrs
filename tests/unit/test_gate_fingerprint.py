from pathlib import Path

import pytest

import symbfitrs
from bench.gate import fingerprint, worker


def _venv(root: Path, extension: bytes = b"\x7fELF") -> Path:
    site = root / "lib" / "python3.12" / "site-packages"
    package = site / "symbfitrs"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from ._core import *\n")
    (package / "_core.so").write_bytes(extension)
    (root / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (root / "bin").mkdir()
    return root / "bin" / "python"


def test_the_harness_hashes_the_package_as_the_worker_does():
    package = Path(symbfitrs.__file__).parent
    assert fingerprint.package_sha256(package) == worker.runtime_sha256()


def test_two_installs_of_one_build_match(tmp_path):
    a, b = _venv(tmp_path / "base-env"), _venv(tmp_path / "candidate-env")
    # Install metadata differs between installs and never runs: it does not count.
    info = a.parent.parent / "lib/python3.12/site-packages/symbfitrs-0.3.1.dist-info"
    info.mkdir()
    (info / "direct_url.json").write_text('{"url": "file:///base"}')
    assert fingerprint.build(a) == fingerprint.build(b)


def test_bytecode_beside_the_package_changes_only_the_environment_hash(tmp_path):
    # .pyc files are executable code, so unlike dist-info they count.
    a = fingerprint.build(_venv(tmp_path / "a"))
    python = _venv(tmp_path / "b")
    cache = python.parent.parent / "lib/python3.12/site-packages/symbfitrs/__pycache__"
    cache.mkdir()
    (cache / "__init__.cpython-312.pyc").write_bytes(b"\x00")
    b = fingerprint.build(python)
    assert a["runtime"] == b["runtime"]
    assert a["env"] != b["env"]


def test_a_symlink_counts_its_targets_contents(tmp_path):
    python = _venv(tmp_path / "a")
    site = python.parent.parent / "lib/python3.12/site-packages"
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n")
    (site / "linked.py").symlink_to(outside)
    before = fingerprint.build(python)
    outside.write_text("x = 2\n")  # same link, same target path, new contents
    after = fingerprint.build(python)
    assert before["runtime"] == after["runtime"]
    assert before["env"] != after["env"]


def test_a_symlinked_directory_counts_its_contents(tmp_path):
    python = _venv(tmp_path / "a")
    site = python.parent.parent / "lib/python3.12/site-packages"
    outside = tmp_path / "plug"
    outside.mkdir()
    (outside / "mod.py").write_text("x = 1\n")
    (site / "plug").symlink_to(outside, target_is_directory=True)
    before = fingerprint.build(python)
    (outside / "mod.py").write_text("x = 2\n")
    after = fingerprint.build(python)
    assert before["runtime"] == after["runtime"]
    assert before["env"] != after["env"]


def test_a_changed_extension_changes_both_hashes(tmp_path):
    a = fingerprint.build(_venv(tmp_path / "a"))
    b = fingerprint.build(_venv(tmp_path / "b", extension=b"\x7fELF+"))
    assert a["runtime"] != b["runtime"]
    assert a["env"] != b["env"]


@pytest.mark.parametrize("name", ["evil.pth", "sitecustomize.py", "other/__init__.py"])
def test_code_beside_the_package_changes_only_the_environment_hash(tmp_path, name):
    a = fingerprint.build(_venv(tmp_path / "a"))
    python = _venv(tmp_path / "b")
    extra = python.parent.parent / "lib/python3.12/site-packages" / name
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_text("import os\n")
    b = fingerprint.build(python)
    assert a["runtime"] == b["runtime"]
    assert a["env"] != b["env"]


def test_only_a_venv_with_the_package_is_accepted(tmp_path):
    with pytest.raises(RuntimeError, match="not a venv"):
        fingerprint.build(tmp_path / "bin" / "python")
    python = _venv(tmp_path / "env")
    for path in sorted((python.parent.parent / "lib").rglob("*"), reverse=True):
        if "symbfitrs" in path.parts:
            path.unlink() if path.is_file() else path.rmdir()
    with pytest.raises(RuntimeError, match="expected one installed symbfitrs"):
        fingerprint.build(python)
