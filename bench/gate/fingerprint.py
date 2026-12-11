"""Fingerprint a build from outside its worker (GATE_HOSTILE_AGENTS.md, phase 2 item 1).

The worker runs the build under test in-process, so its own ``runtime_sha256`` is only as
honest as that build. The harness therefore hashes the installed files itself, before any
worker starts, and never imports the build:

* ``package_sha256``: the worker's algorithm, over the package directory in the venv's
  site directory, found from the venv's layout without running its interpreter. It must
  equal what the worker reports, or the gate stops.
* ``env_sha256``: every file in the venv's site directories. Two builds are identical only
  if this matches too, so a ``.pth`` file, a ``sitecustomize`` or a second copy of the package
  can't hide a change behind an unchanged package hash.

Left out of ``env_sha256``, because they differ between two installs of the same source and
Python never runs them: ``__pycache__`` (bytecode written at run time) and every
``*.dist-info`` directory (install metadata: source path, SBOM timestamps, uv's cache notes).
"""

import hashlib
from pathlib import Path

PACKAGE = "symbfitrs"
PACKAGE_SUFFIXES = (".py", ".so", ".pyd")

SITE_GLOBS = ("lib/python*/site-packages", "Lib/site-packages")


def site_dirs(python) -> list[Path]:
    """The site directories of the venv whose interpreter is ``python`` (``<venv>/bin/python``).

    Read from the layout, not asked of the interpreter: without ``site`` it doesn't know it
    is in a venv, and with ``site`` the build's ``.pth`` files would run.
    """
    venv = Path(python).absolute().parent.parent
    if not (venv / "pyvenv.cfg").is_file():
        raise RuntimeError(f"{python} is not a venv interpreter: no {venv / 'pyvenv.cfg'}")
    dirs = {d.resolve() for pattern in SITE_GLOBS for d in venv.glob(pattern) if d.is_dir()}
    if not dirs:
        raise RuntimeError(f"no site-packages directory in {venv}")
    return sorted(dirs)


def package_sha256(package: Path) -> str:
    """The worker's ``runtime_sha256``, computed on a directory instead of an import."""
    digest = hashlib.sha256()
    for path in sorted(package.iterdir()):
        if path.suffix in PACKAGE_SUFFIXES:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _volatile(rel: Path) -> bool:
    return "__pycache__" in rel.parts or rel.parts[0].endswith(".dist-info")


def env_sha256(dirs: list[Path]) -> str:
    digest = hashlib.sha256()
    for root in dirs:
        for path in sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink()):
            rel = path.relative_to(root)
            if _volatile(rel):
                continue
            digest.update(str(rel).encode() + b"\0")
            digest.update(
                b"link:" + str(path.readlink()).encode() if path.is_symlink() else path.read_bytes()
            )
    return digest.hexdigest()


def build(python) -> dict:
    """``runtime``: the package hash; ``env``: the whole site hash. Raises if not installed."""
    dirs = site_dirs(python)
    found = [d / PACKAGE for d in dirs if (d / PACKAGE).is_dir()]
    if len(found) != 1:
        raise RuntimeError(f"expected one installed {PACKAGE} package under {dirs}, found {found}")
    return {"runtime": package_sha256(found[0]), "env": env_sha256(dirs)}
