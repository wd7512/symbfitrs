"""R2 experiment helpers: massif parsing/classification and scaling fit (no valgrind)."""

from pathlib import Path

from bench.competitive.experiments.r2_memory import _label, _scaling, classify, parse_massif

# p=100, m=400: m*p*8 = 320_000, p*p*8 = 80_000. Peak snapshot 1.
SYNTHETIC = """\
desc: --pages-as-heap=no
cmd: python child.py 100
time_unit: ms
#-----------
snapshot=0
#-----------
time=0
mem_heap_B=1000
mem_heap_extra_B=0
mem_stacks_B=0
heap_tree=empty
#-----------
snapshot=1
#-----------
time=2905
mem_heap_B=900000
mem_heap_extra_B=1000
mem_stacks_B=0
heap_tree=peak
n3: 900000 (heap allocation functions) malloc/new/new[], --alloc-fns, etc.
 n1: 500000 0x111: PyObject_Malloc (in /usr/bin/python3.12)
  n0: 500000 0x222: Py_BytesMain (in /usr/bin/python3.12)
 n1: 320000 0x333: ??? (in /path/_core.abi3.so)
  n0: 320000 0x444: ??? (in /path/_core.abi3.so)
 n1: 80000 0x555: ??? (in /path/_core.abi3.so)
  n0: 80000 0x666: ??? (in /path/_core.abi3.so)
"""


def test_parse_and_classify_peak(tmp_path: Path):
    f = tmp_path / "massif.out"
    f.write_text(SYNTHETIC)
    parsed = parse_massif(f)
    assert parsed["peak_index"] == 1 and parsed["peak_heap_B"] == 900000
    assert parsed["peak_time_ms"] == 2905 and parsed["n_snapshots"] == 2
    cls = classify(parsed, p=100, m=400, idle_heap_B=400000)
    assert cls["incremental_heap_B"] == 500000
    assert cls["mp_sized_rust_blocks_live"] == 1
    assert (
        cls["classes_B"]["Rust m x p block (Problem.x columns / solver Jacobian / factor clone)"]
        == 320000
    )
    assert cls["classes_B"]["Rust p x p block (J'J gram / Cholesky or damped clone)"] == 80000
    # CPython excluded from explained: (320000 + 80000) / 500000
    assert cls["explained_share_of_incremental"] == 0.8
    assert cls["top_sites"][0]["label"] == "CPython interpreter/objects"


def test_label_tape_buffer_above_mp_at_large_p():
    # f tape buffer at p=1000 exceeds m*p*8 by ~9 whole m-vectors: must not be
    # swallowed by the exact m*p class (3% band would catch it naively).
    m = 4000
    f_buf = (1000 + 9) * m * 8
    assert _label("x (in /path/_core.abi3.so)", f_buf, 1000, m).startswith("Rust tape")
    assert _label("x (in /path/_core.abi3.so)", m * 1000 * 8, 1000, m).startswith("Rust m x p")


def test_scaling_collinear_and_single_point():
    one = _scaling([(100, 10_000_000)])
    assert one["n_points"] == 1 and "loglog_slope" not in one
    three = _scaling([(250, 60), (500, 240), (1000, 960)])  # inc ~ p^2
    assert three["n_points"] == 3
    assert abs(three["loglog_slope"] - 2.0) < 1e-9
    assert three["mp"]["r2"] == 1.0 and three["p2"]["r2"] == 1.0  # collinear at n=4p
