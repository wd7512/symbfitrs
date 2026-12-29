"""Fit the pstr cases many times with the given build, for perf to count. python counters.py PYTHON CASES"""

import subprocess, sys

LOOP = """
import json, sys; sys.path.insert(0, ".")
from bench.gate.worker import Cases
rows = [c for c in json.load(open(sys.argv[1]))["timed"] if c["id"].startswith("pstr_investment/")]
cases = Cases(rows)
runs = [cases.call(i, c["budget_ms"]) for i, c in enumerate(rows)]
for _ in range(2000):
    for run in runs:
        run()
"""

sys.exit(subprocess.run([sys.argv[1], "-c", LOOP, sys.argv[2]]).returncode)
