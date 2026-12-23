"""Exercise the Rust checks and both packages from clean consumers."""

import os
import platform
import re
import subprocess
import sys
import tarfile
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

# A benchmark smoke test shares this worker so it cannot time out during package builds.
pytestmark = pytest.mark.xdist_group("cargo-and-benchmark")

ROOT = Path(__file__).resolve().parents[2]
CARGO_ENV = {"CLIPPY_CONF_DIR": str(ROOT / ".github")}
PYTHON_FIT = """
import numpy as np
import symbfitrs

x = np.linspace(0, 5, 60)
r = symbfitrs.compile("a*exp(-b*x) + c").fit(x, 2*np.exp(-0.7*x) + 0.3, budget_ms=100)
assert r.status == "converged" and r.loss < 1e-20, r
np.testing.assert_allclose(r.params, [2.0, 0.7, 0.3], rtol=1e-8)
"""
RUST_FIT = """
use symbfitrs::{compile, Data, FitOptions};

fn main() -> Result<(), String> {
    let model = compile("a*x + b", &["x".into()], None)?;
    let data = Data {
        x: vec![vec![0.0, 1.0, 2.0]],
        y: vec![1.0, 3.0, 5.0],
        ..Default::default()
    };
    let result = model.fit(data, &FitOptions::default())?;
    assert!(result.loss < 1e-20, "{result:?}");
    Ok(())
}
"""


def run(*command: str, cwd: Path = ROOT, env=None):
    result = subprocess.run(
        command,
        cwd=cwd,
        env=os.environ | (env or {}),
        capture_output=True,
        text=True,
        timeout=480,
    )
    assert result.returncode == 0, f"{command}\n{result.stdout}\n{result.stderr}"


@pytest.mark.parametrize(
    "args",
    [
        ("fmt", "--check"),
        (
            "clippy",
            "--all-targets",
            "--all-features",
            "--",
            "-D",
            "warnings",
            "-D",
            "clippy::too_many_arguments",
            "-D",
            "clippy::cognitive_complexity",
            "-D",
            "clippy::too_many_lines",
        ),
        ("test", "--release", "--no-default-features"),
        ("test", "--release", "--features", "python"),
        ("package", "--list", "--allow-dirty"),
    ],
)
def test_rust_checks(args):
    run("cargo", *args, env=CARGO_ENV)


@pytest.mark.skipif(
    (sys.platform, platform.machine()) != ("linux", "x86_64"), reason="build.rs acts on this only"
)
def test_fitting_functions_are_pinned():
    """The release library before its names are stripped has every build.rs entry in its place."""
    args = ("--lib", "--crate-type", "cdylib", "--no-default-features", "--features", "python")
    run("cargo", "rustc", "--release", "--locked", "--target-dir", "target", *args)
    library = "target/release/libsymbfitrs.so"
    names = subprocess.check_output(["nm", library], cwd=ROOT, text=True)
    functions = re.findall(r"^(\w+) [tT] (.+)$", names, re.MULTILINE)
    build = (ROOT / "build.rs").read_text()
    pins = re.findall(r'\((\d+), "(.+)"\)', build)
    assert pins
    wrong = []
    for want, name in pins:
        found = [int(at, 16) % 64 for at, symbol in functions if fnmatchcase(symbol, f"*{name}*")]
        if found != [int(want)]:
            wrong.append(f"{name}: expected one function at {want}, found {found}")
    assert not wrong, "Update FIT in build.rs:\n" + "\n".join(wrong)
    sections = subprocess.check_output(["readelf", "-SW", library], cwd=ROOT, text=True)
    holds = re.findall(r'\("([.\w]+)", (0x\w+)\)', build)
    assert holds
    for name, want in holds:
        at = re.search(rf" {re.escape(name)} +PROGBITS +(\w+)", sections)[1]
        assert int(at, 16) % 0x10000 == int(want, 0), f"{name} moved: build.rs did not hold it"


def install_wheel(wheel_dir: Path, venv: Path):
    (wheel,) = wheel_dir.glob("*.whl")
    run("uv", "venv", "--python", sys.executable, str(venv))
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    run("uv", "pip", "install", "--python", str(python), str(wheel))
    run(str(python), "-I", "-c", PYTHON_FIT, cwd=venv.parent)


def test_python_clean_installs(tmp_path):
    direct = tmp_path / "direct"
    run("maturin", "build", "--release", "--interpreter", sys.executable, "--out", str(direct))
    install_wheel(direct, tmp_path / "wheel-venv")

    sdist = tmp_path / "sdist"
    run("maturin", "sdist", "--out", str(sdist))
    (archive,) = sdist.glob("*.tar.gz")
    from_sdist = tmp_path / "from-sdist"
    # Rebuild using the sdist as the sole project input, with build isolation.
    run(
        "uv",
        "build",
        "--wheel",
        "--out-dir",
        str(from_sdist),
        str(archive),
        cwd=tmp_path,
        env={"CARGO_TARGET_DIR": str(tmp_path / "sdist-target")},
    )
    install_wheel(from_sdist, tmp_path / "sdist-venv")


def test_external_rust_consumer(tmp_path):
    target = tmp_path / "cargo-target"
    env = {"CARGO_TARGET_DIR": str(target)}
    run("cargo", "package", "--locked", "--allow-dirty", "--no-verify", env=env)
    (crate,) = (target / "package").glob("symbfitrs-*.crate")
    with tarfile.open(crate) as source:
        source.extractall(tmp_path, filter="data")
    project = tmp_path / "consumer"
    (project / "src").mkdir(parents=True)
    (project / "src" / "main.rs").write_text(RUST_FIT, encoding="utf-8")
    (project / "Cargo.toml").write_text(
        f"""
[package]
name = "symbfitrs-consumer-smoke"
version = "0.0.0"
edition = "2021"
[dependencies]
symbfitrs = {{ path = "../{crate.stem}" }}
""",
        encoding="utf-8",
    )
    run("cargo", "run", "--release", cwd=project, env=env)
