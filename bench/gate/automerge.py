"""Which passing PRs may merge without the owner (PLAN_0_3_0.md §6.8, DECISIONS §3.11).

A PR that passed LTC merges automatically only if its gate mode is in ``MODES`` (a mode in
which the gate proved a gain), every changed path is in ``ALLOWED``, no
existing test is edited or removed (the solver's own ``mod tests`` in src/ included), fewer
than ``MAX_FAILED_BUILDS`` of its builds failed the gate, and every other check on the head
commit passed. The
owner's Q5 decision allows edits and routes only deleted or loosened assertions; a loosened
assertion can't be told apart from a tightened one by path alone, so any change to an
existing test routes to the owner.
Anything else gets the ``needs-owner`` label. While ``[automerge] enabled`` is false in
``policy.toml`` the workflow only labels: ``gate-v2-would-merge`` instead of merging.

The gate measures speed and solved counts, not intent: a hostile change that fits well and
runs fast passes it. So before merging without the owner, ``content_reasons`` reads the
added lines (comments included) and routes to the owner anything a numerical fitting library
has no use for. In Rust that is any capability beyond plain computation: I/O, network,
processes, environment, ``unsafe``, foreign code, code pulled in from other files, std
modules outside ``STD_ALLOWED``, and pyo3 anywhere but ``src/python.rs``. Any change to
``src/python.rs`` or to the Python wrapper also goes to the owner, since both run at import.
New test modules may import only ``PY_TEST_ALLOWED`` and may not run code dynamically,
write files or add pytest hooks. A patch GitHub doesn't show (binary or too large) also
goes to the owner.

This is a tripwire, not a proof: it raises the cost of hiding something, and anything it
can't read plainly goes to the owner. It holds only while agents can't merge or bypass
rules themselves (see docs/plans/GATE_HOSTILE_AGENTS.md).
"""

import re
from pathlib import Path

# An allowlist, not a blocklist (owner, 2026-12-12): only modes in which the gate proves a
# gain merge without the owner. speed: >=1% faster across runners; accuracy: more cases
# solved; simplify: fewer production lines; memory: less peak memory (DECISIONS §6.12); each
# with no panel case lost. feature proves only that nothing got worse, so it, and anything not
# listed, goes to the owner. (#214 changed what a result reports as a feature PR and merged
# without review.)
MODES = ("speed", "accuracy", "simplify", "memory")
ALLOWED = ("src/", "tests/", ".github/changes/")
ALLOWED_FILES = ("CHANGELOG.md",)
MAX_FAILED_BUILDS = 3


def mode_reasons(mode: str) -> list[str]:
    """Reasons the gate mode the PR was judged in needs the owner (empty: it may merge)."""
    if mode in MODES:
        return []
    return [f"gate mode {mode or '(unknown)'!r}: only {', '.join(MODES)} merge without the owner"]


def path_reasons(files: list[dict]) -> list[str]:
    """Reasons a PR's changed files need the owner (``pulls/N/files`` entries)."""
    reasons = []
    for entry in files:
        name, status = entry["filename"], entry["status"]
        names = [name] + ([entry["previous_filename"]] if entry.get("previous_filename") else [])
        if not all(n.startswith(ALLOWED) or n in ALLOWED_FILES for n in names):
            reasons.append(f"{name}: outside the auto-merge paths")
        elif name.startswith("tests/") and status != "added":
            reasons.append(f"{name}: changes an existing test ({status})")
    return reasons


def history_reasons(entries: list[dict], number: str) -> list[str]:
    """A PR that has tried many builds may have got through on luck (ledger entries)."""
    builds = {e["runtime"] for e in entries if str(e.get("pr")) == number and e["result"] == "fail"}
    if len(builds) < MAX_FAILED_BUILDS:
        return []
    return [f"{len(builds)} builds of this PR failed the gate"]


def inline_test_reasons(files: list[dict], read) -> list[str]:
    """Changes inside a src/ file's ``mod tests``; ``read`` gives the base commit's text."""
    reasons = []
    for entry in files:
        name = entry.get("previous_filename") or entry["filename"]
        if not name.startswith("src/") or entry["status"] == "added":
            continue
        head, marker, _ = read(name).partition("\n#[cfg(test)]\nmod ")
        if not marker:
            continue
        patch = entry.get("patch")
        # A conditional attribute added anywhere above can switch the tests off.
        if _touches(patch, head.count("\n") + 2) or any(map(GATED.search, _added(entry))):
            reasons.append(f"{name}: changes the solver's own tests")
    return reasons


def _touches(patch: str | None, first: int) -> bool:
    """Whether a patch changes anything at or after line ``first`` of the old file."""
    if patch is None:
        return True
    line = 0
    for text in patch.splitlines():
        if hunk := HUNK.match(text):
            line = int(hunk.group(1))
        elif text.startswith("-"):
            if line >= first:
                return True
            line += 1
        elif text.startswith("+"):
            if line > first:
                return True
        elif not text.startswith("\\"):
            line += 1
    return False


HUNK = re.compile(r"@@ -(\d+)")
GATED = re.compile(r"#!?\[\s*(?:cfg|cfg_attr|ignore)\b")


def check_reasons(check_runs: list[dict], own_names: tuple[str, ...]) -> list[str]:
    """Reasons from the head commit's other check runs (all must have succeeded or skipped)."""
    reasons = []
    for run in check_runs:
        if run["name"] in own_names:
            continue
        if run["status"] != "completed":
            reasons.append(f"check {run['name']} has not completed")
        elif run["conclusion"] not in ("success", "skipped", "neutral"):
            reasons.append(f"check {run['name']}: {run['conclusion']}")
    return reasons


# std/core modules plain numerical code uses. Anything else (fs, net, process, env, os, io,
# ffi, arch, ...) is a capability the owner reviews.
BINDINGS = "src/python.rs"  # the only pyo3 code; the rest of src/ may not name pyo3
STD_ALLOWED = {
    "alloc",
    "any",
    "array",
    "borrow",
    "boxed",
    "cell",
    "cmp",
    "collections",
    "convert",
    "default",
    "error",
    "f32",
    "f64",
    "fmt",
    "hash",
    "hint",
    "iter",
    "marker",
    "mem",
    "num",
    "ops",
    "option",
    "panic",
    "rc",
    "result",
    "slice",
    "str",
    "string",
    "sync",
    "thread",
    "time",
    "vec",
}
STD_ROOT = re.compile(r"(?<![\w:])(?:::\s*)?\b(std|core|alloc)\b")
SEGMENT = re.compile(r"\w\s*::\s*$")
USE_TREE = re.compile(r"(?:\buse\s+(?:::\s*)?|[{,]\s*)$")
RUST_DENY = re.compile(
    r"\bunsafe\b|\bextern\b|\b(?:global_)?asm!|\binclude(?:_bytes|_str)?!|\b(?:option_)?env!"
    r"|#!?\[\s*(?:path|link|link_section|no_mangle|export_name|used|link_name)\b"
    r"|\bpyo3\b|\bPython\b|\bPy[A-Z]\w*|#\[\s*py|\bpy_run!|\bimport\w*|\bfrom_code\w*|\bbuiltins\b|\.run(?:_bound)?\s*\("
    r"|\"__|\blibc\b|\bwinapi\b|\bCommand\b|\bTcp\w*|\bUdp\w*|\bFile\b"
)
PYTEST_HOOK = re.compile(r"\bdef\s+pytest_\w+|\bpytest_plugins\b")


PY_TEST_ALLOWED = {
    "pytest",
    "numpy",
    "scipy",
    "sympy",
    "pandas",
    "math",
    "cmath",
    "random",
    "itertools",
    "functools",
    "fractions",
    "statistics",
    "dataclasses",
    "typing",
    "re",
    "json",
    "collections",
    "symbfitrs",
    "bench",
    "__future__",
    "pathlib",
}
PY_IMPORT = re.compile(r"^[ \t]*(?:from[ \t]+([\w.]+)[ \t]+import|import[ \t]+([\w., \t]+))", re.M)
PY_DENY = re.compile(
    r"(?<![\w.])(?:eval|exec|compile|open|getattr|setattr|delattr|globals|locals|vars|breakpoint)\s*\("
    r"|\b__(?:import|builtins|subclasses|globals|code|class|bases|mro|dict|getattribute|loader|spec)__\b"
    r"|\.(?:write_text|write_bytes|unlink|rmdir|chmod|symlink_to|hardlink_to|open)\s*\("
)


def _added(entry: dict) -> list[str]:
    return [
        line[1:]
        for line in entry["patch"].splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]


def _std_reasons(name: str, text: str) -> list[str]:
    """Every std/core/alloc path must start with an allowed module: no aliases, no nesting."""
    reasons = []
    for match in STD_ROOT.finditer(text):
        if SEGMENT.search(text[: match.start()]):
            continue  # a segment of another path, e.g. crate::solvers::core
        rest = text[match.end() :].lstrip()
        if not rest.startswith("::"):
            # An alias or re-export (`use core as c`, `pub use std;`) would let a later path
            # (`c::fs`, `crate::std::fs`) slip past; prose such as "the LM core;" is fine.
            if USE_TREE.search(text[: match.start()]) or re.match(r"as\b", rest):
                reasons.append(f"{name}: names {match.group(1)} outside a path")
            continue
        rest = rest[2:].lstrip()
        if rest.startswith("{"):
            group = rest[1 : rest.find("}")] if "}" in rest else rest
            if "{" in group or "}" not in rest:
                reasons.append(f"{name}: nested or unclosed {match.group(1)}::{{...}} group")
                continue
            modules = [item.split("::")[0].strip() for item in group.split(",")]
        else:
            modules = re.findall(r"^\w+", rest)[:1] or ["?"]
        for module in modules:
            if module and module not in STD_ALLOWED and module != "self":
                reasons.append(f"{name}: uses {match.group(1)}::{module}")
    return reasons


def _test_module(name: str) -> bool:
    """A pytest module, or a Rust integration test (compiled into a test binary only)."""
    path = Path(name)
    if path.suffix == ".rs":
        return path.parent == Path("tests")
    return path.suffix == ".py" and path.name.startswith("test_")


def _python_test_reasons(name: str, text: str) -> list[str]:
    """New test modules import only numerical and project code, and never run code dynamically."""
    reasons = []
    for match in PY_IMPORT.finditer(text):
        names = [match.group(1)] if match.group(1) else match.group(2).split(",")
        for module in (n.split()[0].split(".")[0] for n in names if n.strip()):
            if module not in PY_TEST_ALLOWED:
                reasons.append(f"{name}: imports {module}")
    reasons += [f"{name}: adds {hit.group(0)!r}" for hit in PY_DENY.finditer(text)]
    return reasons


def content_reasons(files: list[dict]) -> list[str]:
    """Reasons an otherwise qualifying PR's added lines need the owner."""
    reasons = []
    for entry in files:
        name = entry["filename"]
        if entry["status"] == "removed" or not name.startswith(("src/", "tests/")):
            continue
        if name == BINDINGS:
            reasons.append(
                f"{name}: the Python binding layer (code that runs at import) needs the owner"
            )
            continue
        if entry.get("patch") is None:
            reasons.append(f"{name}: no patch to review (binary or too large)")
            continue
        text = "\n".join(_added(entry))  # comments are scanned too: stripping them can hide code
        if name.startswith("src/"):
            reasons += [
                f"{name}: adds {hit.group(0).strip()!r}" for hit in RUST_DENY.finditer(text)
            ]
            reasons += _std_reasons(name, text)
        elif not _test_module(name):
            reasons.append(f"{name}: tests may only add test_*.py modules or tests/*.rs")
        elif PYTEST_HOOK.search(text):
            reasons.append(f"{name}: adds a pytest hook")
        elif name.endswith(".py"):
            reasons += _python_test_reasons(name, text)
    return sorted(set(reasons))
