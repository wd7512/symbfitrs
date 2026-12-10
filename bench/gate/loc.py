"""Production lines of code at a commit: Rust under src/ and the Python package, without
comments, blank lines or Rust test modules. Reported in the gate summary."""

import re
import subprocess


def _git(*args):
    return subprocess.check_output(["git", *args], text=True)


def loc_at(sha):
    rust_roots = ("src/", "rust/src/")
    old_native = {
        "main.rs",
        "ceres_native.rs",
        "gsl_native.rs",
        "minpack_crate.rs",
        "varpro_crate.rs",
    }
    loc = 0
    for path in _git("ls-tree", "-r", "--name-only", sha).splitlines():
        rust = path.startswith(rust_roots) and path.endswith(".rs")
        python = path.startswith("python/symbfitrs/") and path.endswith(".py")
        if not (rust or python) or path.rsplit("/", 1)[-1] in old_native:
            continue
        code = _git("show", f"{sha}:{path}")
        if rust:
            code = re.split(r"(?m)^#\[cfg\(test\)\]\s*$", code, maxsplit=1)[0]
        comment = "//" if rust else "#"
        loc += sum(
            bool(line.strip()) and not line.lstrip().startswith(comment)
            for line in code.splitlines()
        )
    return loc
