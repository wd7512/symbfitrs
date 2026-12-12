"""Check that every benchmark solver ran in the smoke sweep (``bench/configs/smoke``).

  uv run python -m bench.smoke_check            # after the smoke suites ran

Fails when a solver needed by the README charts is missing from the records, or when every
one of its fits errored. Prints a solver x outcome table either way.
"""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .baselines import BASELINES, missing

NATIVE = ["symbfitrs", "ceres_rs", "gslrs_lm"]


def main() -> int:
    expected = [n for n in BASELINES if n != "sagefit"] + NATIVE
    absent = {n: missing(n) for n in expected if n in BASELINES and missing(n)}
    for name, libs in absent.items():
        print(f"::error::{name} cannot run here: missing {', '.join(libs)}")
    seen: dict[str, Counter] = defaultdict(Counter)
    for path in sorted(Path("results").glob("smoke_*/records*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if "solver" not in r:  # header or summary lines carry no fit
                continue
            c = seen[r["solver"]]
            c["fits"] += 1
            if r.get("error") or r.get("status") == "error":
                c["errors"] += 1
                c.setdefault("first_error", r.get("error"))  # type: ignore[arg-type]
            elif r.get("best_loss") is not None and math.isfinite(r["best_loss"]):
                c["finite"] += 1
    print(f"{'solver':24} {'fits':>6} {'finite':>7} {'errors':>7}  first error")
    for name in sorted(set(expected) | set(seen)):
        c = seen.get(name, Counter())
        err = str(c.get("first_error") or "")[:70]
        print(f"{name:24} {c['fits']:6} {c['finite']:7} {c['errors']:7}  {err}")
    bad = [n for n in expected if seen[n]["finite"] == 0]
    for name in bad:
        print(f"::error::{name}: no fit produced a finite loss")
    return 1 if bad or absent else 0


if __name__ == "__main__":
    sys.exit(main())
