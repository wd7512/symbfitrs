"""Shared by the isolated experiment workers: the evidence columns and resource measurement.

Kept free of heavy imports, because measured child processes import this module.
"""

CASE_COLS = ["suite", "dataset", "model", "problem", "start", "p", "m", "solver", "outcome",
             "ttt_loose", "ttt_strict"]  # fmt: skip
# Experiments also record resources per case.
EXPERIMENT_COLS = [*CASE_COLS, "rss_mib", "setup_ms"]


def peak_rss_kib():
    # ru_maxrss may include the pandas parent before exec. VmHWM starts at exec.
    import resource
    import sys
    from pathlib import Path

    if sys.platform == "linux":
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak // 1024 if sys.platform == "darwin" else peak
