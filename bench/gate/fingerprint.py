"""Fingerprint a build from outside its worker (GATE_HOSTILE_AGENTS.md, phase 2 item 1).

The worker runs the build under test in-process, so its own ``runtime_sha256`` is only as
honest as that build. The harness therefore hashes the installed files itself, before any
worker starts, and never imports the build:

* ``package_sha256``: the worker's algorithm, over the package directory in the venv's
  site directory, found from the venv's layout without running its interpreter. It must
  equal what the worker reports, or the gate stops.
* ``env_sha256``: every file in the venv's site directories. Two builds are identical only
  if this matches too, so a ``.pth`` file, a ``sitecustomize`` or a second copy of the package
  can't hide a change behind an unchanged package hash. Symlinks contribute their target
  path *and* the target's contents (a symlinked directory is walked under the link's own
  path), so repointing or editing what a link reaches changes the hash; absolute targets
  that differ between two installs also differ here, which errs towards timing.

Left out of ``env_sha256``: every ``*.dist-info`` directory (install metadata: source path,
SBOM timestamps, uv's cache notes). It differs between two installs of the same source and
the import system never executes code from it. ``__pycache__`` is *not* left out: bytecode
is executable code, so a poisoned ``.pyc`` beside an unchanged source counts as a change
(fresh paired installs have no ``__pycache__`` or identical ``__pycache__``).

Not covered here (phase 2 items 2+ in GATE_HOSTILE_AGENTS.md): losses and parameters the
worker reports, and anything outside the site directories. Missing env hashes never count
as identical (``run.decide`` requires both present and equal), so absent metadata is timed.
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


def _excluded(rel: str) -> bool:
    """``dist-info`` metadata only; ``__pycache__`` bytecode is executable and counts."""
    return rel.split("/", 1)[0].endswith(".dist-info")


def _site_files(root: Path) -> list[tuple[str, Path]]:
    """Every file or link under ``root`` as ``(relative path, path)``, sorted.

    Symlinked directories are walked once, under the link's own path, so their contents
    are hashed; a directory already reached is recorded but not descended into again.
    """
    found: list[tuple[str, Path]] = []
    seen = {root.resolve()}
    stack = [(root, "")]
    while stack:
        directory, prefix = stack.pop()
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            rel = f"{prefix}/{entry.name}" if prefix else entry.name
            if entry.is_symlink():
                found.append((rel, entry))
                target = entry.resolve()
                if target.is_dir() and target not in seen:
                    seen.add(target)
                    stack.append((target, rel))
            elif entry.is_dir():
                resolved = entry.resolve()
                if resolved in seen:
                    found.append((rel, entry))
                else:
                    seen.add(resolved)
                    stack.append((entry, rel))
            elif entry.is_file():
                found.append((rel, entry))
    return sorted(found)


def env_sha256(dirs: list[Path]) -> str:
    digest = hashlib.sha256()
    for root in dirs:
        for rel, path in _site_files(root):
            if _excluded(rel):
                continue
            digest.update(rel.encode() + b"\0")
            if path.is_symlink():
                digest.update(b"link:" + str(path.readlink()).encode() + b"\0")
                target = path.resolve()
                if target.is_file():
                    digest.update(b"file:" + target.read_bytes())
                elif target.is_dir():
                    digest.update(b"dir:")  # its contents follow under this link's path
                else:
                    digest.update(b"broken")
            elif path.is_dir():
                digest.update(b"dir-seen")
            else:
                digest.update(path.read_bytes())
    return digest.hexdigest()


def build(python) -> dict:
    """``runtime``: the package hash; ``env``: the whole site hash. Raises if not installed."""
    dirs = site_dirs(python)
    found = [d / PACKAGE for d in dirs if (d / PACKAGE).is_dir()]
    if len(found) != 1:
        raise RuntimeError(f"expected one installed {PACKAGE} package under {dirs}, found {found}")
    return {"runtime": package_sha256(found[0]), "env": env_sha256(dirs)}
