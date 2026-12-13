"""CPU topology for chart labels and the benchmark manifest.

A four-vCPU VM can be two physical cores with two threads each. Calling all four
"CPUs" makes SMT contention look like a solver scaling limit, so the charts and
manifest record the physical core count alongside the logical one.
"""

from __future__ import annotations

import os
from pathlib import Path

Topology = dict[str, int]  # logical_cpus, physical_cores, threads_per_core


def topology_from(root: Path, logical: int) -> Topology:
    """Count physical cores below a Linux sysfs ``cpu`` tree.

    Without the tree (e.g. macOS) assume one thread per logical CPU, which is right
    for Apple silicon; on Linux, a missing topology file also means no SMT data.
    """
    cores = set()
    for i in range(logical):
        topo = root / f"cpu{i}" / "topology"
        try:
            cores.add(
                (
                    (topo / "physical_package_id").read_text().strip(),
                    (topo / "core_id").read_text().strip(),
                )
            )
        except OSError:
            return {"logical_cpus": logical, "physical_cores": logical, "threads_per_core": 1}
    physical = len(cores) or logical
    return {
        "logical_cpus": logical,
        "physical_cores": physical,
        "threads_per_core": logical // physical,
    }


def cpu_topology() -> Topology:
    """Topology of the CPUs this process can use."""
    return topology_from(Path("/sys/devices/system/cpu"), os.cpu_count() or 1)
