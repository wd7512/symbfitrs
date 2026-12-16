"""CPU topology as exposed to the benchmark process, not inferred host hardware."""

from __future__ import annotations

import os
import platform
import subprocess
from collections import Counter
from pathlib import Path

Topology = dict[str, int | None]


def topology_from(root: Path, logical: int, cpu_ids: list[int] | None = None) -> Topology:
    """Count visible Linux core IDs; missing data means unknown, not no SMT."""
    ids = list(range(logical)) if cpu_ids is None else cpu_ids
    unknown = {"logical_cpus": len(ids), "physical_cores": None, "threads_per_core": None}
    cores: Counter[tuple[str, str]] = Counter()
    for i in ids:
        topo = root / f"cpu{i}" / "topology"
        try:
            package = (topo / "physical_package_id").read_text().strip()
            core = (topo / "core_id").read_text().strip()
            if int(package) < 0 or int(core) < 0:
                return unknown
            cores[package, core] += 1
        except (OSError, ValueError):
            return unknown
    if not cores:
        return unknown
    counts = set(cores.values())
    return {
        "logical_cpus": len(ids),
        "physical_cores": len(cores),
        "threads_per_core": counts.pop() if len(counts) == 1 else None,
    }


def cpu_topology() -> Topology:
    """Report process-visible topology; a VM may expose virtual core IDs."""
    logical = os.cpu_count() or 1
    if platform.system() == "Darwin":
        try:
            physical = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True))
            if 0 < physical <= logical:
                return {
                    "logical_cpus": logical,
                    "physical_cores": physical,
                    "threads_per_core": logical // physical if logical % physical == 0 else None,
                }
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    try:
        ids = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        ids = list(range(logical))
    return topology_from(Path("/sys/devices/system/cpu"), logical, ids)
