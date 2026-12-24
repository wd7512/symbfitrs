"""``Gate: fix``: a correctness fix may be slower, within a fixed budget (DECISIONS §6.11).

It must make a bug case (``bugs.py``, on dev before the PR) count as solved, lose none, and
keep "converged" on every fit dev solves with it.
It is timed against ``anchor``, not dev, so fixes cannot add up beyond the budget. It ends
by itself once dev's version reaches ``until``.

``python3 -m bench.gate.allowance anchor MODE`` prints the commit to time against, if any.
"""

import sys
import tomllib
from pathlib import Path

from .policy import POLICY

MODE = "fix"
ROOT = Path(__file__).resolve().parents[2]


def dev_version() -> str:
    """The base commit's version: the gate runs from its checkout, so a PR cannot change it."""
    return tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]


def _parts(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def failures(q: dict) -> list[str]:
    """Why a PR may not use the allowance (lost panel cases and a fallen S fail every mode)."""
    until = POLICY["allowance"]["until"]
    if _parts(dev_version()) >= _parts(until):
        return [f"the {MODE} allowance ended with {until}: use another gate mode"]
    out = [f"bug case lost: {c}" for c in q.get("lost_frontier", ()) if c.startswith("bug/")]
    # Calling right answers "stalled" must not pass as a fix for wrong "converged" labels.
    out += [f"right answer no longer converged: {c}" for c in q.get("unconverged", ())]
    if not any(c.startswith("bug/") for c in q.get("gained", ())):
        out.append(f"{MODE} mode needs a bug case that dev leaves unsolved to pass")
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["anchor", MODE]:
        print(POLICY["allowance"]["anchor"])


if __name__ == "__main__":
    main()
