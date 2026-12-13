"""The throughput chart's topology must separate logical CPUs from physical cores."""

from __future__ import annotations

from bench.topology import topology_from


def test_two_cores_with_two_threads_each(tmp_path):
    for i, core in enumerate((0, 0, 1, 1)):
        topo = tmp_path / f"cpu{i}" / "topology"
        topo.mkdir(parents=True)
        (topo / "physical_package_id").write_text("0\n")
        (topo / "core_id").write_text(f"{core}\n")
    assert topology_from(tmp_path, 4) == {
        "logical_cpus": 4,
        "physical_cores": 2,
        "threads_per_core": 2,
    }


def test_no_sysfs_means_one_thread_per_core(tmp_path):
    assert topology_from(tmp_path, 5) == {
        "logical_cpus": 5,
        "physical_cores": 5,
        "threads_per_core": 1,
    }
