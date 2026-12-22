# Competitive map methodology and evidence

[Where symbfitrs shines](../competitive-advantage.md) gives the short guide and application results.
Use the [register](register.csv) for individual comparisons and the [taxonomy](taxonomy.toml)
for problem definitions, thresholds and evidence sources.

[Runtime](#runtime-and-success-map) · [Memory](#memory-map) · [Status rules](#what-the-statuses-mean) ·
[Experiments](#experiments-and-findings) · [Refresh instructions](#updating-the-map)

## Runtime and success map

Each cell compares symbfitrs with every fixed competitor measured there. The verdict is the
least favourable **decisive** comparison: every strong competitor the row declares in
`taxonomy.toml` (the state of the art for that workload, run with exact derivatives), plus any
other competitor that beats symbfitrs or trades off against it. So ▲ means "ahead of every
strong alternative tested, and beaten by none". A weak competitor's loss cannot make a ▲: a
cell with no decisive comparison shows ◌ no strong rival.

The map has one panel per objective of [#236](https://github.com/wd7512/symbfitrs/pull/236):
**parameter recovery** (every generating coordinate within tolerance, modulo the model's
symmetries), **fixed reference loss** (certified, published or a known zero) and **best found**
(the lowest loss any solver returned in the same experiment, which is uncertified). Each
problem has exactly one objective, so a box never mixes them. A fourth panel holds the
experiments run before the split (R1, R3, R4, R6 and the pilot), scored to a loss target only;
it shrinks as they are rerun.

The main view uses each suite's strict target and excludes setup. Both solvers get the same
time limit per fit within each source. The release sweep calls every solver afresh at 1 and
10 ms and scores the 10 ms call: a case passes if that call passes, and its time is that
call's elapsed time. R6 uses 100 ms, R3 uses 30 s, and R1 and R4 use 60 s, timed to the
first hit within one run. R1 gives competitors their own NumPy derivatives.

Under the verdict the box names the deciding competitor by its role: **Next best** for
an advantage (the strong competitor that came closest), **Beaten by** for a disadvantage,
**Parity with** and **Trade-off with** (mixed). ◌ **no strong rival** means only weaker
solvers were run there. The [chart](runtime-map.svg) outlines the
strong competitors and lists decisive comparisons first. Within each group it orders by
verdict, from disadvantage through mixed and parity to advantage, then by success gap,
time or memory ratio, and solver ID for exact ties. Unsupported solvers appear last and
cannot decide a cell.

Reading a cell: **— n/a** means the row does not apply at that size (small dense stops at 32
parameters, where large dense starts; sparse problems start at 33; large-n and batched rows cover
the small models they are about). **? unverified** means the available evidence is missing or too
thin to decide. An arrow points to the associated experiment. The register retains individual
unverified comparisons, which the map excludes from solver counts and verdicts.

<!-- generated:runtime-strict -->
**Parameter recovery (known generating parameters)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ◆ mixed<br>Trade-off with: GSL (native)<br>5◆ 8▲ | ? unverified<br>→ R1 | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ▲ advantage<br>Next best: varpro crate<br>13▲ | ▲ advantage<br>Next best: our VarPro<br>3▲ | ● parity<br>Parity with: our VarPro<br>1● 2▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>1▼ 2▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>1▼ 2▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>1▼ 2▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>1▼ 2▲ | ● parity<br>Parity with: MINPACK<br>3● |
| Structured equations / specialised starts | ▲ advantage<br>Next best: Ceres C++<br>13▲ | ▲ advantage<br>Next best: GSL (native)<br>11▲ 2✕ | ▲ advantage<br>Next best: MINPACK<br>11▲ 2✕ | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified |

**Fixed reference loss (certified, published or known zero)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ▲ advantage<br>Next best: Ceres C++<br>13▲ | ● parity<br>Parity with: MINPACK<br>2● 9▲ 2✕ | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ▲ advantage<br>Next best: MINPACK<br>13▲ | ▲ advantage<br>Next best: varpro crate<br>13▲ | ▲ advantage<br>Next best: Ceres C++<br>13▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 1▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 1▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 1▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 1▲ | ▼ disadvantage<br>Beaten by: varpro crate<br>2▼ 1● |
| Structured equations / specialised starts | ▲ advantage<br>Next best: MINPACK<br>11▲ 2✕ | ◌ no strong rival<br>Only weaker solvers run<br>3▲ 2✕ | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified |

**Best found in the same experiment (uncertified)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ▲ advantage<br>Next best: MINPACK<br>13▲ | ? unverified<br>→ R1 | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Structured equations / specialised starts | ▲ advantage<br>Next best: MINPACK<br>13▲ | ▲ advantage<br>Next best: MINPACK<br>13▲ | ● parity<br>Parity with: Ceres C++<br>13● | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified |

**Loss target only (evidence from before the objective split)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run dense_small 1-8") `dense_small 1-8` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run dense_small 9-32") `dense_small 9-32` | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ◌ no strong rival<br>Only weaker solvers run<br>1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 1-8") `separable 1-8` | ◌ no strong rival<br>Only weaker solvers run<br>1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 9-32") `separable 9-32` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 33-100") `separable 33-100` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 101-250") `separable 101-250` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 251-500") `separable 251-500` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 501-1000") `separable 501-1000` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 1001-5000") `separable 1001-5000` | ◌ no strong rival<br>Only weaker solvers run<br>5●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable over-5000") `separable over-5000` |
| Structured equations / specialised starts | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 33-100") `structured 33-100` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 101-250") `structured 101-250` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 251-500") `structured 251-500` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 501-1000") `structured 501-1000` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 1001-5000") `structured 1001-5000` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured over-5000") `structured over-5000` |
| Large dense nonlinear | — n/a | — n/a | ● parity<br>Parity with: L-BFGS-B<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 33-100") `large_dense 33-100` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 101-250") `large_dense 101-250` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 2● 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 251-500") `large_dense 251-500` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>2▼ 1● 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 501-1000") `large_dense 501-1000` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>2▼ 1◆ 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 1001-5000") `large_dense 1001-5000` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense over-5000") `large_dense over-5000` |
| Sparse / local parameter dependencies | — n/a | — n/a | ▲ advantage<br>Next best: pyceres sparse<br>4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 33-100") `sparse 33-100` | ▲ advantage<br>Next best: pyceres sparse<br>4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 101-250") `sparse 101-250` | ▼ disadvantage<br>Beaten by: SciPy trf sparse<br>3▼ 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 251-500") `sparse 251-500` | ▼ disadvantage<br>Beaten by: pyceres sparse<br>3▼ 1●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 501-1000") `sparse 501-1000` | ▼ disadvantage<br>Beaten by: pyceres sparse<br>3▼<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 1001-5000") `sparse 1001-5000` | ▼ disadvantage<br>Beaten by: pyceres sparse<br>2▼ 2●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse over-5000") `sparse over-5000` |
| Large observation counts (n independent of p) | ▲ advantage<br>Next best: SciPy lm<br>6▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n 1-8") `large_n 1-8` | ▲ advantage<br>Next best: SciPy trf<br>6▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n 9-32") `large_n 9-32` | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Repeated fits / symbolic regression / batched throughput | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched 1-8") `batched 1-8` | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched 9-32") `batched 9-32` | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched 33-100") `batched 33-100` | — n/a | — n/a | — n/a | — n/a | — n/a |
<!-- /generated -->

<details><summary>Loose-target view</summary>

<!-- generated:runtime-loose -->
**Parameter recovery (known generating parameters)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ▲ advantage<br>Next best: GSL (native)<br>13▲ | ? unverified<br>→ R1 | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ▲ advantage<br>Next best: varpro crate<br>13▲ | ▲ advantage<br>Next best: our VarPro<br>3▲ | ● parity<br>Parity with: our VarPro<br>1● 2▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>1▼ 2▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>1▼ 2▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>1▼ 2▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>1▼ 2▲ | ● parity<br>Parity with: MINPACK<br>3● |
| Structured equations / specialised starts | ▲ advantage<br>Next best: Ceres C++<br>13▲ | ▲ advantage<br>Next best: GSL (native)<br>11▲ 2✕ | ▲ advantage<br>Next best: MINPACK<br>11▲ 2✕ | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified |

**Fixed reference loss (certified, published or known zero)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ▲ advantage<br>Next best: Ceres C++<br>13▲ | ● parity<br>Parity with: MINPACK<br>2● 9▲ 2✕ | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ▲ advantage<br>Next best: MINPACK<br>13▲ | ▲ advantage<br>Next best: varpro crate<br>13▲ | ▲ advantage<br>Next best: Ceres C++<br>13▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 1▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 1▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 1▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 1▲ | ▼ disadvantage<br>Beaten by: varpro crate<br>2▼ 1● |
| Structured equations / specialised starts | ▲ advantage<br>Next best: MINPACK<br>11▲ 2✕ | ◌ no strong rival<br>Only weaker solvers run<br>3▲ 2✕ | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified |

**Best found in the same experiment (uncertified)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ▲ advantage<br>Next best: MINPACK<br>13▲ | ? unverified<br>→ R1 | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Structured equations / specialised starts | ▲ advantage<br>Next best: MINPACK<br>13▲ | ▲ advantage<br>Next best: MINPACK<br>13▲ | ● parity<br>Parity with: Ceres C++<br>13● | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified |

**Loss target only (evidence from before the objective split)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run dense_small 1-8 --target loose") `dense_small 1-8 --target loose` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run dense_small 9-32 --target loose") `dense_small 9-32 --target loose` | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ◌ no strong rival<br>Only weaker solvers run<br>1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 1-8 --target loose") `separable 1-8 --target loose` | ◌ no strong rival<br>Only weaker solvers run<br>1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 9-32 --target loose") `separable 9-32 --target loose` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 33-100 --target loose") `separable 33-100 --target loose` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 101-250 --target loose") `separable 101-250 --target loose` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 251-500 --target loose") `separable 251-500 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 501-1000 --target loose") `separable 501-1000 --target loose` | ◌ no strong rival<br>Only weaker solvers run<br>1● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 1001-5000 --target loose") `separable 1001-5000 --target loose` | ◌ no strong rival<br>Only weaker solvers run<br>5●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable over-5000 --target loose") `separable over-5000 --target loose` |
| Structured equations / specialised starts | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 1● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 33-100 --target loose") `structured 33-100 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 1● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 101-250 --target loose") `structured 101-250 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 1● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 251-500 --target loose") `structured 251-500 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 501-1000 --target loose") `structured 501-1000 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 2● 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 1001-5000 --target loose") `structured 1001-5000 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 3●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured over-5000 --target loose") `structured over-5000 --target loose` |
| Large dense nonlinear | — n/a | — n/a | ● parity<br>Parity with: L-BFGS-B<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 33-100 --target loose") `large_dense 33-100 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 2● 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 101-250 --target loose") `large_dense 101-250 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>3▼ 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 251-500 --target loose") `large_dense 251-500 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>2▼ 1● 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 501-1000 --target loose") `large_dense 501-1000 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>2▼ 1◆ 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 1001-5000 --target loose") `large_dense 1001-5000 --target loose` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense over-5000 --target loose") `large_dense over-5000 --target loose` |
| Sparse / local parameter dependencies | — n/a | — n/a | ▲ advantage<br>Next best: SciPy trf sparse<br>1● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 33-100 --target loose") `sparse 33-100 --target loose` | ▼ disadvantage<br>Beaten by: SciPy trf sparse<br>2▼ 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 101-250 --target loose") `sparse 101-250 --target loose` | ▼ disadvantage<br>Beaten by: SciPy trf sparse<br>3▼ 1●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 251-500 --target loose") `sparse 251-500 --target loose` | ▼ disadvantage<br>Beaten by: SciPy trf sparse<br>3▼ 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 501-1000 --target loose") `sparse 501-1000 --target loose` | ▼ disadvantage<br>Beaten by: SciPy trf sparse<br>3▼ 1●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 1001-5000 --target loose") `sparse 1001-5000 --target loose` | ▼ disadvantage<br>Beaten by: pyceres sparse<br>2▼ 2●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse over-5000 --target loose") `sparse over-5000 --target loose` |
| Large observation counts (n independent of p) | ▲ advantage<br>Next best: pyceres<br>6▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n 1-8 --target loose") `large_n 1-8 --target loose` | ◆ mixed<br>Trade-off with: PyTorch Adam<br>1◆ 5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n 9-32 --target loose") `large_n 9-32 --target loose` | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Repeated fits / symbolic regression / batched throughput | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched 1-8 --target loose") `batched 1-8 --target loose` | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched 9-32 --target loose") `batched 9-32 --target loose` | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched 33-100 --target loose") `batched 33-100 --target loose` | — n/a | — n/a | — n/a | — n/a | — n/a |
<!-- /generated -->
</details>

<details><summary>Observations per parameter (n:p), strict target</summary>

<!-- generated:runtime-np -->
**Parameter recovery (known generating parameters)**

| Problem / workload | n:p ≤ 4 | n:p 4–16 | n:p 16–64 | n:p > 64 |
|---|---|---|---|---|
| Small dense nonlinear curve fitting | ? unverified<br>→ R1 | ◆ mixed<br>Trade-off with: GSL (native)<br>5◆ 8▲ | ◆ mixed<br>Trade-off with: Ceres C++<br>4◆ 9▲ | ◆ mixed<br>Trade-off with: GSL (native)<br>5◆ 8▲ |
| Linear and separable nonlinear | ▼ disadvantage<br>Beaten by: our VarPro<br>1▼ 2▲ | ▲ advantage<br>Next best: varpro crate<br>13▲ | ▲ advantage<br>Next best: varpro crate<br>13▲ | ? unverified<br>→ R3 |
| Structured equations / specialised starts | ▲ advantage<br>Next best: MINPACK<br>11▲ 2✕ | ▲ advantage<br>Next best: MINPACK<br>11▲ 2✕ | ▲ advantage<br>Next best: Ceres C++<br>13▲ | ? unverified<br>→ R3 |

**Fixed reference loss (certified, published or known zero)**

| Problem / workload | n:p ≤ 4 | n:p 4–16 | n:p 16–64 | n:p > 64 |
|---|---|---|---|---|
| Small dense nonlinear curve fitting | ● parity<br>Parity with: MINPACK<br>1● 11▲ 1✕ | ▲ advantage<br>Next best: MINPACK<br>13▲ | ▲ advantage<br>Next best: GSL (native)<br>13▲ | ◌ no strong rival<br>Only weaker solvers run<br>2✕ |
| Linear and separable nonlinear | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 12▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 12▲ | ▼ disadvantage<br>Beaten by: our VarPro<br>2▼ 1▲ | ? unverified<br>→ R3 |
| Structured equations / specialised starts | ? unverified<br>→ R1 | ◌ no strong rival<br>Only weaker solvers run<br>3▲ 2✕ | ▲ advantage<br>Next best: MINPACK<br>11▲ 2✕ | ? unverified<br>→ R3 |

**Best found in the same experiment (uncertified)**

| Problem / workload | n:p ≤ 4 | n:p 4–16 | n:p 16–64 | n:p > 64 |
|---|---|---|---|---|
| Small dense nonlinear curve fitting | ? unverified<br>→ R1 | ▲ advantage<br>Next best: MINPACK<br>13▲ | ▲ advantage<br>Next best: MINPACK<br>13▲ | ▲ advantage<br>Next best: MINPACK<br>13▲ |
| Structured equations / specialised starts | ? unverified<br>→ R1 | ▲ advantage<br>Next best: MINPACK<br>13▲ | ▲ advantage<br>Next best: MINPACK<br>13▲ | ▲ advantage<br>Next best: MINPACK<br>13▲ |

**Loss target only (evidence from before the objective split)**

| Problem / workload | n:p ≤ 4 | n:p 4–16 | n:p 16–64 | n:p > 64 |
|---|---|---|---|---|
| Small dense nonlinear curve fitting | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run dense_small np-0-4") `dense_small np-0-4` | ? unverified<br>→ R1 | ? unverified<br>→ R1 | ? unverified<br>→ R1 |
| Linear and separable nonlinear | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable np-0-4") `separable np-0-4` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable np-4-16") `separable np-4-16` | ◌ no strong rival<br>Only weaker solvers run<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable np-16-64") `separable np-16-64` | ◌ no strong rival<br>Only weaker solvers run<br>1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable np-over-64") `separable np-over-64` |
| Structured equations / specialised starts | ● parity<br>Parity with: L-BFGS-B<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured np-0-4") `structured np-0-4` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured np-4-16") `structured np-4-16` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured np-16-64") `structured np-16-64` | ? unverified<br>→ R3 |
| Large dense nonlinear | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 1● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense np-0-4") `large_dense np-0-4` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense np-4-16") `large_dense np-4-16` | ▼ disadvantage<br>Beaten by: L-BFGS-B<br>1▼ 2● 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense np-16-64") `large_dense np-16-64` | ● parity<br>Parity with: L-BFGS-B<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense np-over-64") `large_dense np-over-64` |
| Sparse / local parameter dependencies | ▼ disadvantage<br>Beaten by: pyceres sparse<br>1▼ 1◆ 2●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse np-0-4") `sparse np-0-4` | ▼ disadvantage<br>Beaten by: pyceres sparse<br>2▼ 1● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse np-4-16") `sparse np-4-16` | ▼ disadvantage<br>Beaten by: SciPy trf sparse<br>2▼ 1◆ 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse np-16-64") `sparse np-16-64` | ● parity<br>Parity with: SciPy trf sparse<br>1● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse np-over-64") `sparse np-over-64` |
| Large observation counts (n independent of p) | ▲ advantage<br>Next best: SciPy lm<br>6▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n np-0-4") `large_n np-0-4` | ▲ advantage<br>Next best: SciPy lm<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n np-4-16") `large_n np-4-16` | ▲ advantage<br>Next best: pyceres<br>5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n np-16-64") `large_n np-16-64` | ▲ advantage<br>Next best: SciPy lm<br>6▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n np-over-64") `large_n np-over-64` |
| Repeated fits / symbolic regression / batched throughput | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched np-0-4") `batched np-0-4` | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched np-4-16") `batched np-4-16` | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched np-16-64") `batched np-16-64` | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched np-over-64") `batched np-over-64` |
<!-- /generated -->
</details>

### Evidence behind each measured cell

The deciding competitor for each cell, at the strict target. Success counts all cases
the competitor can express (supported cases). Unsolved cases and cases with no competitor record
(a watchdog kill; `missing_share` in the register, at most 11%) count as failures. Δ is
symbfitrs minus the competitor, in percentage points. The time ratio is the competitor's time
over symbfitrs' (above 1 means symbfitrs is faster), as a geometric mean over the cases both
solve. Intervals are 95% bootstraps over problems. The register has every competitor, both
targets, unconditional success, unsupported and missing shares, and the caveats.
The rows marked *pilot* show the earlier 0.3.4 results at MSE ≤ 1e-24 separately.
The runtime map uses those results only where a sweep verdict is unavailable.

<!-- generated:evidence -->
| Objective | Row | p | Deciding competitor | Status | Problems / cases | Success, symbfitrs vs competitor (supported) | Δ points [95% CI] | Time ratio [95% CI] | Source |
|---|---|---|---|---|---|---|---|---|---|
| recovery | Small dense nonlinear curve fitting | 1–8 | GSL LM (native) (native, exact derivatives) | ◆ mixed (measured) | 362 / 362 | 85% vs 98% | -13.5 [-17.1, -10.2] | 5.97× [5.50, 6.50] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| recovery | Linear and separable nonlinear | 1–8 | varpro crate (native, exact derivatives) | ▲ advantage (measured) | 35 / 70 | 94% vs 84% | +10.0 [+2.9, +17.1] | 2.77× [2.09, 3.84] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| recovery | Linear and separable nonlinear | 9–32 | Variable projection over LAPACK (our own) (native, exact derivatives) | ▲ advantage (measured) | 20 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 1.70× [1.50, 1.91] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| recovery | Linear and separable nonlinear | 33–100 | Variable projection over LAPACK (our own) (native, exact derivatives) | ● parity (measured) | 20 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 1.01× [0.94, 1.09] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| recovery | Linear and separable nonlinear | 101–250 | Variable projection over LAPACK (our own) (native, exact derivatives) | ▼ disadvantage (measured) | 20 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.83× [0.76, 0.91] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| recovery | Linear and separable nonlinear | 251–500 | Variable projection over LAPACK (our own) (native, exact derivatives) | ▼ disadvantage (measured) | 20 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.59× [0.53, 0.65] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| recovery | Linear and separable nonlinear | 501–1,000 | Variable projection over LAPACK (our own) (native, exact derivatives) | ▼ disadvantage (measured) | 20 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.50× [0.45, 0.54] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| recovery | Linear and separable nonlinear | 1,001–5,000 | Variable projection over LAPACK (our own) (native, exact derivatives) | ▼ disadvantage (measured) | 20 / 20 | 95% vs 95% | +0.0 [+0.0, +0.0] | 0.46× [0.39, 0.55] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| recovery | Linear and separable nonlinear | >5,000 | MINPACK (Rust) (native, exact derivatives) | ● parity (measured) | 6 / 6 | 0% vs 0% | +0.0 [+0.0, +0.0] | –× [–, –] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| recovery | Structured equations / specialised starts | 1–8 | Ceres C++ autodiff, tight tol. (native, exact derivatives) | ▲ advantage (measured) | 120 / 240 | 100% vs 88% | +11.2 [+7.5, +15.4] | 5.29× [5.00, 5.60] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| recovery | Structured equations / specialised starts | 9–32 | GSL LM (native) (native, exact derivatives) | ▲ advantage (measured) | 10 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 5.01× [4.74, 5.32] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| recovery | Structured equations / specialised starts | 33–100 | MINPACK (Rust) (native, exact derivatives) | ▲ advantage (measured) | 20 / 40 | 100% vs 25% | +75.0 [+65.0, +85.0] | 6.34× [5.97, 6.80] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| fixed | Small dense nonlinear curve fitting | 1–8 | Ceres C++ autodiff, tight tol. (native, exact derivatives) | ▲ advantage (measured) | 46 / 109 | 83% vs 76% | +6.4 [-2.8, +16.2] | 7.32× [5.72, 9.61] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| fixed | Small dense nonlinear curve fitting | 9–32 | MINPACK (Rust) (native, exact derivatives) | ● parity (measured) | 17 / 48 | 81% vs 83% | -2.1 [-6.5, +0.0] | 1.02× [0.67, 1.61] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| fixed | Linear and separable nonlinear | 1–8 | MINPACK (Rust) (native, exact derivatives) | ▲ advantage (measured) | 5 / 10 | 100% vs 30% | +70.0 [+50.0, +90.0] | –× [–, –] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| fixed | Linear and separable nonlinear | 9–32 | varpro crate (native, exact derivatives) | ▲ advantage (measured) | 20 / 40 | 98% vs 52% | +45.0 [+27.5, +62.5] | 3.03× [2.38, 3.80] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| fixed | Linear and separable nonlinear | 33–100 | Ceres C++ autodiff, tight tol. (native, exact derivatives) | ▲ advantage (measured) | 40 / 80 | 40% vs 0% | +40.0 [+27.5, +52.5] | –× [–, –] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| fixed | Linear and separable nonlinear | 101–250 | Variable projection over LAPACK (our own) (native, exact derivatives) | ▼ disadvantage (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.49× [0.45, 0.53] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| fixed | Linear and separable nonlinear | 251–500 | Variable projection over LAPACK (our own) (native, exact derivatives) | ▼ disadvantage (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.43× [0.40, 0.45] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| fixed | Linear and separable nonlinear | 501–1,000 | Variable projection over LAPACK (our own) (native, exact derivatives) | ▼ disadvantage (measured) | 10 / 10 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.30× [0.30, 0.30] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| fixed | Linear and separable nonlinear | 1,001–5,000 | Variable projection over LAPACK (our own) (native, exact derivatives) | ▼ disadvantage (measured) | 10 / 10 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.26× [0.25, 0.26] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| fixed | Linear and separable nonlinear | >5,000 | varpro crate (native, exact derivatives) | ▼ disadvantage (measured) | 3 / 3 | 0% vs 100% | -100.0 [-100.0, -100.0] | –× [–, –] | [r10-mixtures-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50923228216) |
| fixed | Structured equations / specialised starts | 1–8 | MINPACK (Rust) (native, exact derivatives) | ▲ advantage (measured) | 8 / 16 | 100% vs 100% | +0.0 [+0.0, +0.0] | 2.85× [2.41, 3.24] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| fixed | Structured equations / specialised starts | 9–32 | Ceres C++ autodiff, tight tol. (native, exact derivatives) | ? unverified (thin) | 4 / 8 | 100% vs 100% | +0.0 [+0.0, +0.0] | –× [–, –] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| competitive | Small dense nonlinear curve fitting | 1–8 | MINPACK (Rust) (native, exact derivatives) | ▲ advantage (measured) | 102 / 102 | 89% vs 75% | +14.7 [+6.9, +22.5] | 3.51× [2.92, 4.26] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| competitive | Small dense nonlinear curve fitting | 9–32 | Ceres C++ autodiff, tight tol. (native, exact derivatives) | ? unverified (thin) | 1 / 1 | 100% vs 0% | +100.0 [+100.0, +100.0] | –× [–, –] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| competitive | Structured equations / specialised starts | 1–8 | MINPACK (Rust) (native, exact derivatives) | ▲ advantage (measured) | 210 / 370 | 89% vs 88% | +0.8 [-2.7, +4.4] | 2.27× [2.16, 2.39] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| competitive | Structured equations / specialised starts | 9–32 | MINPACK (Rust) (native, exact derivatives) | ▲ advantage (measured) | 542 / 634 | 32% vs 16% | +15.8 [+11.2, +20.5] | 2.47× [2.01, 2.99] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| competitive | Structured equations / specialised starts | 33–100 | Ceres C++ autodiff, tight tol. (native, exact derivatives) | ● parity (measured) | 7 / 14 | 0% vs 0% | +0.0 [+0.0, +0.0] | –× [–, –] | [sweep-300-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50530858589) |
| loss | Small dense nonlinear curve fitting | 1–8 | Ceres via pyceres (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 18 / 18 | 100% vs 100% | +0.0 [+0.0, +0.0] | 8.49× [7.66, 9.31] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Small dense nonlinear curve fitting | 9–32 | Ceres via pyceres (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 12 / 12 | 100% vs 100% | +0.0 [+0.0, +0.0] | 3.86× [3.16, 4.75] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Linear and separable nonlinear | 1–8 | SARAH (NumPy) (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 9 / 9 | 100% vs 11% | +88.9 [+66.7, +100.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Linear and separable nonlinear | 9–32 | SARAH (NumPy) (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 6 / 6 | 100% vs 0% | +100.0 [+100.0, +100.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Linear and separable nonlinear | 33–100 | SciPy trf (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 36 / 36 | 100% vs 100% | +0.0 [+0.0, +0.0] | 6.07× [5.34, 7.12] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Linear and separable nonlinear | 101–250 | SciPy trf (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 4.35× [3.54, 5.97] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Linear and separable nonlinear | 251–500 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 15 / 15 | 100% vs 93% | +6.7 [+0.0, +20.0] | 6.99× [5.47, 9.09] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Linear and separable nonlinear | 501–1,000 | SciPy trf (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 10 / 10 | 100% vs 100% | +0.0 [+0.0, +0.0] | 2.26× [1.91, 2.71] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Linear and separable nonlinear | 1,001–5,000 | SciPy trf (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 10 / 10 | 100% vs 40% | +60.0 [+30.0, +90.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Linear and separable nonlinear | >5,000 | Ceres via pyceres (Python, closed-form NumPy derivatives) | ◌ no strong rival (measured) | 3 / 3 | 0% vs 0% | +0.0 [+0.0, +0.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Structured equations / specialised starts | 1–8 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ? unverified (thin) | 9 / 9 | 100% vs 100% | +0.0 [+0.0, +0.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Structured equations / specialised starts | 9–32 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ? unverified (thin) | 6 / 6 | 100% vs 100% | +0.0 [+0.0, +0.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Structured equations / specialised starts | 33–100 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 36 / 36 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.60× [0.49, 0.73] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Structured equations / specialised starts | 101–250 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.37× [0.35, 0.40] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Structured equations / specialised starts | 251–500 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.23× [0.22, 0.24] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Structured equations / specialised starts | 501–1,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 10 / 10 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.17× [0.16, 0.18] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Structured equations / specialised starts | 1,001–5,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 10 / 10 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.07× [0.07, 0.08] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Structured equations / specialised starts | >5,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 3 / 3 | 0% vs 100% | -100.0 [-100.0, -100.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Large dense nonlinear | 33–100 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.77× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| loss | Large dense nonlinear | 33–100 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ● parity (measured) | 72 / 72 | 100% vs 100% | +0.0 [+0.0, +0.0] | 1.02× [0.83, 1.26] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Large dense nonlinear | 101–250 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 30 / 30 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.29× [0.21, 0.42] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Large dense nonlinear | 101–250 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.17× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| loss | Large dense nonlinear | 251–500 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 30 / 30 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.12× [0.08, 0.17] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Large dense nonlinear | 251–500 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.07× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| loss | Large dense nonlinear | 501–1,000 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.03× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| loss | Large dense nonlinear | 501–1,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 20 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.09× [0.07, 0.13] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Large dense nonlinear | 1,001–5,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 20 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.04× [0.03, 0.05] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Large dense nonlinear | >5,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 6 / 6 | 0% vs 100% | -100.0 [-100.0, -100.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| loss | Sparse / local parameter dependencies | 33–100 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▲ advantage (measured) | 60 / 60 | 100% vs 100% | +0.0 [+0.0, +0.0] | 24.58× [17.51, 34.68] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| loss | Sparse / local parameter dependencies | 101–250 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▲ advantage (measured) | 30 / 30 | 100% vs 93% | +6.7 [+0.0, +16.7] | 6.19× [3.27, 11.47] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| loss | Sparse / local parameter dependencies | 251–500 | SciPy trf with LSMR and Jacobian sparsity (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 12 / 12 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.01× [0.01, 0.03] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| loss | Sparse / local parameter dependencies | 501–1,000 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 36 / 36 | 86% vs 92% | -5.6 [-19.4, +8.3] | 0.08× [0.06, 0.11] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| loss | Sparse / local parameter dependencies | 1,001–5,000 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 33 / 33 | 27% vs 94% | -66.7 [-81.8, -51.5] | –× [–, –] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| loss | Sparse / local parameter dependencies | >5,000 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 15 / 15 | 0% vs 80% | -80.0 [-100.0, -60.0] | –× [–, –] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| loss | Large observation counts (n independent of p) | 1–8 | SciPy lm (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 48 / 48 | 100% vs 100% | +0.0 [+0.0, +0.0] | 4.71× [4.16, 5.32] | [r3-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50306157865) |
| loss | Large observation counts (n independent of p) | 9–32 | SciPy trf (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 48 / 48 | 88% vs 83% | +4.2 [+0.0, +10.4] | 9.40× [8.01, 11.60] | [r3-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50306157865) |
| loss | Repeated fits / symbolic regression / batched throughput | 1–8 | SciPy lm (Python, finite differences) | ◌ no strong rival (measured) | 250 / 500 | 97% vs 88% | +8.6 [+6.2, +11.0] | 10.38× [9.56, 11.25] | [r6-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| loss | Repeated fits / symbolic regression / batched throughput | 9–32 | SciPy lm (Python, finite differences) | ◌ no strong rival (measured) | 30 / 60 | 100% vs 95% | +5.0 [+0.0, +11.7] | 30.40× [25.54, 35.71] | [r6-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| loss | Repeated fits / symbolic regression / batched throughput | 33–100 | SciPy lm (Python, finite differences) | ◌ no strong rival (measured) | 60 / 120 | 100% vs 65% | +35.0 [+24.2, +45.8] | 19.21× [15.45, 23.83] | [r6-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
<!-- /generated -->

## Memory map

Peak RSS is a separate dimension, not folded into runtime. Every number is whole-process peak
RSS measured by `/usr/bin/time` around one fresh process. It includes the interpreter, imports,
data and compiled model, not just the solver's own allocation. The ratio band is the same
1.2× as for time. In R3 and R5 every competitor's process also holds the compiled symbfitrs
model it takes derivatives from, so those cells overstate any symbfitrs lead. R1's competitors use their own NumPy derivatives.


<!-- generated:memory -->
**Parameter recovery (known generating parameters)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Linear and separable nonlinear | ? unverified<br>→ R5 | ▼ disadvantage<br>Beaten by: MINPACK<br>3▼ | ▼ disadvantage<br>Beaten by: MINPACK<br>3▼ | ▼ disadvantage<br>Beaten by: MINPACK<br>3▼ | ▼ disadvantage<br>Beaten by: MINPACK<br>3▼ | ▼ disadvantage<br>Beaten by: MINPACK<br>3▼ | ▼ disadvantage<br>Beaten by: varpro crate<br>3▼ | ? unverified |

**Fixed reference loss (certified, published or known zero)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Linear and separable nonlinear | ? unverified<br>→ R5 | ? unverified<br>→ R5 | ? unverified<br>→ R5 | ▼ disadvantage<br>Beaten by: MINPACK<br>3▼ | ▼ disadvantage<br>Beaten by: MINPACK<br>3▼ | ▼ disadvantage<br>Beaten by: MINPACK<br>3▼ | ▼ disadvantage<br>Beaten by: MINPACK<br>3▼ | ? unverified |

**Loss target only (evidence from before the objective split)**

| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ◌ no strong rival<br>Only weaker solvers run<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run dense_small 1-8 --view memory") `dense_small 1-8 --view memory` | ◌ no strong rival<br>Only weaker solvers run<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run dense_small 9-32 --view memory") `dense_small 9-32 --view memory` | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ◌ no strong rival<br>Only weaker solvers run<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 1-8 --view memory") `separable 1-8 --view memory` | ◌ no strong rival<br>Only weaker solvers run<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 9-32 --view memory") `separable 9-32 --view memory` | ◌ no strong rival<br>Only weaker solvers run<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 33-100 --view memory") `separable 33-100 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>1▼ 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 101-250 --view memory") `separable 101-250 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>1▼ 1● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 251-500 --view memory") `separable 251-500 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>1▼ 1● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 501-1000 --view memory") `separable 501-1000 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>2▼ 2● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable 1001-5000 --view memory") `separable 1001-5000 --view memory` | ◌ no strong rival<br>Only weaker solvers run<br>2● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run separable over-5000 --view memory") `separable over-5000 --view memory` |
| Structured equations / specialised starts | ▲ advantage<br>Next best: L-BFGS-B<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 1-8 --view memory") `structured 1-8 --view memory` | ▲ advantage<br>Next best: L-BFGS-B<br>1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 9-32 --view memory") `structured 9-32 --view memory` | ▲ advantage<br>Next best: L-BFGS-B<br>2● 3▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 33-100 --view memory") `structured 33-100 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>1▼ 2● 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 101-250 --view memory") `structured 101-250 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>3▼ 1● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 251-500 --view memory") `structured 251-500 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>3▼ 1● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 501-1000 --view memory") `structured 501-1000 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>4▼ 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured 1001-5000 --view memory") `structured 1001-5000 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>4▼ 1●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run structured over-5000 --view memory") `structured over-5000 --view memory` |
| Large dense nonlinear | — n/a | — n/a | ● parity<br>Parity with: SciPy lm<br>4● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 33-100 --view memory") `large_dense 33-100 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>1▼ 3● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 101-250 --view memory") `large_dense 101-250 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>2▼ 2● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 251-500 --view memory") `large_dense 251-500 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>3▼ 1● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 501-1000 --view memory") `large_dense 501-1000 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>2▼ 2● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense 1001-5000 --view memory") `large_dense 1001-5000 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>2▼ 2● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_dense over-5000 --view memory") `large_dense over-5000 --view memory` |
| Sparse / local parameter dependencies | — n/a | — n/a | ● parity<br>Parity with: pyceres sparse<br>2● 2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 33-100 --view memory") `sparse 33-100 --view memory` | ▼ disadvantage<br>Beaten by: pyceres sparse<br>1▼ 2● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 101-250 --view memory") `sparse 101-250 --view memory` | ▼ disadvantage<br>Beaten by: pyceres sparse<br>3▼ 1●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 251-500 --view memory") `sparse 251-500 --view memory` | ▼ disadvantage<br>Beaten by: pyceres sparse<br>3▼ 1●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 501-1000 --view memory") `sparse 501-1000 --view memory` | ▼ disadvantage<br>Beaten by: SciPy trf sparse<br>2▼ 2●<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse 1001-5000 --view memory") `sparse 1001-5000 --view memory` | ▼ disadvantage<br>Beaten by: SciPy trf sparse<br>2▼ 1● 1▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run sparse over-5000 --view memory") `sparse over-5000 --view memory` |
| Large observation counts (n independent of p) | ▼ disadvantage<br>Beaten by: SARAH<br>1▼ 1● 4▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n 1-8 --view memory") `large_n 1-8 --view memory` | ▼ disadvantage<br>Beaten by: SARAH<br>1▼ 5▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run large_n 9-32 --view memory") `large_n 9-32 --view memory` | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Repeated fits / symbolic regression / batched throughput | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched 1-8 --view memory") `batched 1-8 --view memory` | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched 9-32 --view memory") `batched 9-32 --view memory` | ◌ no strong rival<br>Only weaker solvers run<br>2▲<br>[Run](#rerun-a-box "uv run python -m bench.competitive run batched 33-100 --view memory") `batched 33-100 --view memory` | — n/a | — n/a | — n/a | — n/a | — n/a |
<!-- /generated -->

### Speed and memory together

In the 0.3.4 pilot, solvers start from the same point and aim for MSE ≤ 1e-24.
A solver dominates another when it reaches the target at least as fast, uses at most as much
memory and improves strictly on at least one measure. Ties can share the Pareto front. symbfitrs is dominated by L-BFGS-B at every tested size.

<!-- generated:pareto -->
| p | Solver | Time to MSE ≤ 1e-24 | Peak RSS | Pareto-optimal |
|---|---|---|---|---|
| 100 | L-BFGS-B | 0.00351 s | 83 MiB | yes |
| 100 | symbfitrs | 0.00453 s | 86 MiB | no (L-BFGS-B) |
| 100 | SciPy lm | 0.00994 s | 82 MiB | yes |
| 100 | SARAH | 0.277 s | 82 MiB | yes |
| 250 | L-BFGS-B | 0.0103 s | 84 MiB | yes |
| 250 | symbfitrs | 0.0613 s | 96 MiB | no (L-BFGS-B) |
| 250 | SciPy lm | 0.131 s | 90 MiB | no (L-BFGS-B) |
| 250 | SARAH | 0.411 s | 83 MiB | yes |
| 500 | L-BFGS-B | 0.0445 s | 90 MiB | yes |
| 500 | symbfitrs | 0.677 s | 143 MiB | no (L-BFGS-B) |
| 500 | SARAH | 0.953 s | 89 MiB | yes |
| 500 | SciPy lm | 1.01 s | 119 MiB | no (L-BFGS-B, SARAH) |
| 1,000 | L-BFGS-B | 0.151 s | 113 MiB | yes |
| 1,000 | SARAH | 1.72 s | 113 MiB | yes |
| 1,000 | symbfitrs | 5.83 s | 326 MiB | no (L-BFGS-B, SARAH) |
| 1,000 | SciPy lm | 8.42 s | 233 MiB | no (L-BFGS-B, SARAH) |
<!-- /generated -->


### RAM-budget feasibility

The largest tested p each solver reached at the matched target, given each whole-process peak RSS
budget, **inferred from the uncapped pilot peaks**. No pilot run was capped. The capped R5 runs
below replace it.

<!-- generated:ram-budget -->
| RAM budget | symbfitrs | SARAH (NumPy) | SciPy L-BFGS-B | SciPy lm |
|---|---|---|---|---|
| 128 MiB | p = 250 | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 500 |
| 256 MiB | p = 500 | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 512 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 1,024 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 2,048 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 4,096 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 8,192 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
<!-- /generated -->

The seed run also measured peak RSS with each solver's own stopping rule
([run 49695530063](https://github.com/wd7512/symbfitrs/actions/runs/49695530063), logs in
`evidence/pilot-0.3.4/runtime-rss.txt`, on an Intel Xeon 6973P-C VM). It gave the
same picture: 327 MiB for symbfitrs at p = 1,000 against 114 MiB for L-BFGS and 113 MiB for SARAH.

**Capped runs (R5).** Each fit ran under a `systemd-run -p MemoryMax=` cap, stepping up through the
budgets until it fit. A cell is the largest p that solved under that cap for both families
(tanh/sin and rational, n = 4p) ([run 50288391051](https://github.com/wd7512/symbfitrs/actions/runs/50288391051),
`evidence/r5-0.4.0/caps.csv`). Competitors take derivatives from the compiled symbfitrs
model, so they carry its tape too.

| RAM cap | symbfitrs | Ceres via pyceres | SciPy L-BFGS-B | SciPy lm | SciPy trf | SARAH (NumPy) |
|---|---|---|---|---|---|---|
| 128 MiB | p = 500 | p = 250 | p = 500 | p = 250 | p = 250 | p = 500 |
| 256 MiB | p = 500 | p = 500 | p = 500 | p = 500 | p = 500 | p = 500 |
| 512 MiB | p = 1,000 | p = 1,000 | p = 1,000 | p = 1,000 | p = 1,000 | p = 500 |
| 1,024 MiB | p = 2,000 | p = 1,000 | p = 1,000 | p = 1,000 | p = 1,000 | p = 500 |
| 2,048 MiB | p = 2,000 | p = 2,000 | p = 1,000 | p = 1,000 | p = 1,000 | p = 500 |

SARAH stops at p = 500, and L-BFGS-B and SciPy LM/TRF at 1,000, because they time out, not because
of memory.

## What the statuses mean

| Status | Rule (`[policy]` in `taxonomy.toml`) |
|---|---|
| ▲ advantage | Success is ≥ 5 points higher with a 95% interval above 0, or success is undecided (the difference is under 5 points or its interval spans 0) and the time ratio is ≥ 1.2× with its interval above 1. No metric favours the competitor. |
| ▼ disadvantage | The mirror image of advantage. |
| ◆ mixed | One metric favours symbfitrs and the other favours the competitor, for example more solves but slower. |
| ● parity | Neither success nor time separates the two, with at least 10 cases both solved so time could have; or neither solver reaches the target within the cap. |
| ✕ unsupported | The competitor cannot express at least 50% of the cases (VarPro packages need a separable form; PyTorch cannot take some expressions). This is recorded separately from failing. |
| ? unverified | Fewer than 3 problems, no evidence, or success undecided with at least one solve but fewer than 10 shared solves. |
| ◌ no strong rival | Every measured comparison is weak (off the row's `strong` list or given finite-difference derivatives) and symbfitrs wins or ties each one. |

- **Grades:** *measured* cells meet the rules above. *Pilot* cells are one seed of one family, so
  the status comes from the point estimate with no interval. Treat them as a hypothesis with a
  number attached, not a result.
- **Fixed competitor list:** one setting per library, fixed before any cell was computed (the
  README chart's best settings plus the native crates), so the least-favourable rule cannot be
  gamed by searching variants.
- **Comparing like with like:**
  - The Python sweep baselines use finite-difference Jacobians (PyTorch Adam uses autograd), so
    their time ratios include Python and Jacobian overhead. The pilot's baselines (SciPy LM
    included) use analytic derivatives hand-written for that one equation, and R1's baselines closed-form NumPy residuals and Jacobians for each family. The native rows (Ceres C++, MINPACK, GSL, varpro) are the fair
    algorithmic comparison.
  - Time is time to a common target, never final runtime alone.
  - References follow each suite's type (certified, known zero, or best found; see #235 /
    PR #236).
- **Not the gate:** this map does not replace the calibrated STC/LTC regression gate and is not
  read by it.

## Edge cases and coverage

Each entry says what covers it today. Full audit:
[`plans/BENCHMARK_GAPS.md`](../plans/BENCHMARK_GAPS.md).

| Edge case | Covered by | Competitive status |
|---|---|---|
| Rank deficiency, ill-conditioning, near-collinear parameters | MGH singular problems, NIST Lanczos/Bennett5, gate rank reproducers (p ≤ 12) | Inside the small dense row only; not separated out |
| n < p, n ≈ p | MGH (m = p for 14 problems); nothing at scale | Gap |
| Noisy vs noise-free | Empirical suites are noisy; synthetic suites are noise-free with a zero reference | Not separated; no SNR sweep |
| Near, far and adversarial starts | Synthetic near/far, NIST start1/start2, MGH x0/10x0/100x0 | Pooled into each row; a per-start split could reveal sensitivity to initial estimates |
| Local minima, permutation symmetry, identifiability | Mixtures (permutable), Stringer | R1 parameter error is permutation- and sign-aware; exp-mixture is unidentifiable above p = 8 |
| Non-finite evaluations, saturation | Soil retention, E. coli growth, tanh families | Pooled |
| Weighted residuals | Impedance and soil retention fit weighted residuals; FitBenchmarking has error columns but runs without them | Pooled, not separated |
| Bounds, transforms; linear blocks whose bounds disable VarPro | None in the benchmark | Gap |
| Dense vs sparse Jacobians | R4 local peaks and splines, p 50–10,000, n:p 2–128 | Measured: behind from p = 251 |
| Expression depth and size | Shallow (depth ~2–3) | Gap |
| Large n independent of p | R3, n from 50 to 10⁷ at p = 4 and 32 | Measured: ahead on time, behind SARAH on memory |
| Memory pressure, deadline overruns at large p | R5 capped runs; R1 to p = 5,200; R4 to p = 10,000 under a 12 GiB cap | Measured |
| Compile cost vs steady-state fit | R6 times the queue amortised and unamortised | Measured (R6) |
| Single vs many workers, SMT | R6 with 1, 2 and 4 workers | Workers measured; SMT not separated |
| Equal loss vs equal parameter recovery; precision floor | R1 records each fit's parameter error against the known truth | Measured (R8): strict-MSE success and recovery agree on identifiable families |
| Failure vs unsupported vs missing record | Split in the register (`unsupported_share`, `missing_share`) | Done |

## Experiments and findings

These are the original questions, tests and success criteria for R1–R9. Effort estimates
refer to scripting and runner time, from under a day (S) to a few days (M) or a week or
more (L). See the [results](#results-040) and [opportunities for improvement](../competitive-advantage.md#opportunities-for-improvement).

| # | Question (falsifiable hypothesis) | Baseline | Minimum decisive experiment | Success criterion | Effort | Links |
|---|---|---|---|---|---|---|
| R1 | Is the large-dense loss to L-BFGS structural? H: at p ≥ 250, L-BFGS-B reaches MSE ≤ 1e-12 at least 5× faster than symbfitrs on at least 3 of 4 dense families, seeds pooled. | SciPy L-BFGS-B, SciPy LM/TRF, Ceres dense LM, SARAH | 4 dense families (tanh/sin, exp mixture, rational, coupled tanh) × p ∈ {50, 100, 250, 500, 1,000, 2,000} × 5 seeds, n = 4p, plus n = 16p and 64p up to p = 500 for the n:p view. Gradients come from the **same symbolic expression** (no hand-vectorised advantage). Compile time recorded separately. | Confirmed if the 5× gap holds with intervals excluding 1 on ≥ 3 families. If refuted, mark the pilot cells obsolete. | M | The 0.3.4 pilot; #228 |
| R2 | Where do the ~213 MiB that symbfitrs uses beyond L-BFGS at p = 1,000 go? H: more than half of symbfitrs' incremental peak is dense m×p copies (Jacobian, VarPro basis, J′J) beyond the theoretical ~38 MiB. | Theoretical workspace: m·p·8 B (≈ 32 MB) + p²·8 B | Allocation profile (heaptrack or RSS sampling) of the pilot fit at p = 500 and 1,000, attributing peak bytes to call sites | A named list of buffers that explains ≥ 80% of the incremental peak. Then a follow-up issue with a measured target. | S | Memory map |
| R3 | Does time scale linearly in n at fixed p? H: for p ∈ {4, 32}, symbfitrs' time to target grows ≤ 1.2× per doubling of n up to n = 10⁷, and its RSS stays within 2× of the data footprint. | SciPy LM/TRF, Ceres, L-BFGS, mini-batch Adam/SARAH | 2 families (an exp mixture, which is separable, and coupled tanh) × n ∈ 10²…10⁷ (×10) × 3 seeds, at matched targets, with time and peak RSS | The large-n row gets measured statuses for p ≤ 32 | S | n:p view |
| R4 | Is there a sparse/local-dependency class where symbolic sparsity wins? H: on block-structured problems (K independent local peaks, p = 50–5,000), Ceres sparse Cholesky beats symbfitrs' dense path by ≥ 10× from p ≥ 500. | Ceres SPARSE_NORMAL_CHOLESKY, SciPy TRF + `jac_sparsity`/LSMR | A sparse fixture generator (local peaks, piecewise spline coefficients), n:p from 2 to 64, 3 seeds, at matched targets, with time and peak RSS | Sparse row measured. A ≥ 10× gap justifies designing a symbolic-sparsity route; otherwise it is a recorded non-goal. | M | BENCHMARK_GAPS §2.2 |
| R5 | What is the real RAM ceiling? H: under a 256 MiB cgroup cap symbfitrs solves p ≤ 500 dense problems, while L-BFGS solves p = 1,000 (the largest tested). | As R1 | R1's grid under `systemd-run -p MemoryMax=` at each budget, plus one fresh-process peak-RSS run per sweep suite (small rows), recording OOM kill, cap exceeded, timeout and unsupported separately | RAM-budget table regenerated from capped runs; memory cells for the small rows measured | S | RAM-budget table |
| R6 | Does compile-once/fit-many beat alternatives end to end? H: on the 1,123-fit queue, symbfitrs' Pool clears the queue ≥ 5× faster than Ceres or SciPy in a process pool of equal size, compile and setup included. | Ceres (C++ and pyceres) and SciPy in a `multiprocessing` pool; PySR's internal optimiser for symbolic-regression candidate ranking | The existing throughput job with competitors added, timing compile and setup both amortised and unamortised, and peak RSS, 1–5 workers | The batched row is measured. Fitter claims are kept apart from end-to-end symbolic-regression claims. | M | #278, #274 |
| R7 | Why is p 9–32 small dense only level with MINPACK? H: MINPACK's 0.77× time ratio comes from a few problems with many cheap iterations, where symbfitrs' per-step overhead dominates. | MINPACK (Rust), GSL LM (native) | Per-problem time ratios from the existing sweep, then a trace of the slowest 3 problems | A named mechanism and a gate-sized speed PR, or a documented reason for the parity | S | Gate |
| R8 | Are the structured-row wins real recoveries or best-found artefacts? H: under known-parameter references, the structured 9–32 strict success (45%) rises above 70% and the status holds. | Same competitors | Rerun the structured row with the reference types of PR #236 | The structured row is split by reference type | S (after #236) | #235, #236 |
| R9 | Do the wins survive outside today's suites? H: on #228's new domains, symbfitrs keeps ▲ at p ≤ 32. | Same competitors | The next release sweep with #228's suites | Each new suite is a cell entry with its own status | L | #228, #157 |

### Results (0.4.0)

| # | Status | Finding | Evidence |
|---|---|---|---|
| R1 | Done | **Direction confirmed, 5× threshold not met.** With hand-written NumPy derivatives for every competitor, L-BFGS-B is faster than symbfitrs on 3 of 4 families at p ≥ 250 (pooled: 19× on tanh/sin, 5.0× on coupled tanh, 4.0× on rational), so two families clear 5×, not the predicted three. On exp-mixture symbfitrs is 8× faster and solves 15 cases L-BFGS-B misses. At p = 5,200 L-BFGS-B reaches the target within 60 s on every tanh/sin, rational and coupled-tanh case; no other solver reaches it on any. An earlier run with competitors on the compiled symbfitrs model showed the reverse (L-BFGS-B 2.6–15× slower on large dense up to p = 1,000; pooled over p ≥ 250, 2.7–83× slower per family), which measured derivative cost, not the solver; it stays as `r1-0.4.0`, off the map. | `r1n-0.4.0` ([run 50371879789](https://github.com/wd7512/symbfitrs/actions/runs/50371879789)); seeds 5–9 at p 1,000/2,000: [run 50397989848](https://github.com/wd7512/symbfitrs/actions/runs/50397989848); control `r1-0.4.0` ([run 50323082052](https://github.com/wd7512/symbfitrs/actions/runs/50323082052)) |
| R2 | Done | **Confirmed.** Named buffers explain 86% of the incremental heap at p = 1,000: tape bound buffers 92 MiB (40%), m×p blocks 61 MiB (26%), interpreter 37 MiB (16%), the NumPy data 31 MiB (13%), J′J 15 MiB (7%). The tape alone is 2.4× the theoretical m·p + p² workspace. | `r2-0.4.0/report.md` |
| R3 | Done | **Confirmed on time.** symbfitrs is the fastest at every n up to 10⁷. At n = 10⁷ it uses less memory than the LM solvers (2.7 GB against 4.5 GB) but more than SARAH (0.3 GB), which streams mini-batches. | `r3-0.4.0` ([run 50306157865](https://github.com/wd7512/symbfitrs/actions/runs/50306157865)) |
| R4 | Done | **Confirmed.** Up to p = 250 symbfitrs is ahead (1.8–2.3× against SciPy LM). From p = 251 sparse Ceres and SciPy TRF + LSMR are 13–67× faster, and above p = 1,000 symbfitrs mostly misses the 60 s cap. At p = 10,000 the dense path runs out of memory. Symbolic sparsity is one possible explanation to test. | `r4-0.4.0` ([run 50340086534](https://github.com/wd7512/symbfitrs/actions/runs/50340086534)) |
| R5 | Done | **Refuted.** Under a 256 MiB cap symbfitrs solves p = 500, as predicted, but so does every competitor. At 1 GiB symbfitrs alone reaches p = 2,000. Competitors here still use the compiled symbfitrs model; R1's NumPy-derivative run shows L-BFGS-B at 0.5× symbfitrs' RSS from p = 1,000, so this table flatters symbfitrs. See [RAM-budget feasibility](#ram-budget-feasibility). | `r5-0.4.0` |
| R6 | Done | **Confirmed.** The 500-fit queue clears 6.8–8.9× faster than SciPy LM or Ceres in equal-sized process pools (1, 2 and 4 workers), compile and setup included, with 495 strict solves against 364–413. | `r6-0.4.0` (`throughput-full.csv`) |
| R7 | Done | **Partly confirmed.** Iteration counts match MINPACK (median ratio 1.08). The gap is a fixed ~12 µs per step, decisive when MINPACK's whole fit takes 0.01–0.25 ms, plus the indicator-column harness MGH uses. Two start points stop just short of the strict target, worth 1–2 success points. | `r7-0.4.0/report.md` |
| R8 | Done | **Confirmed.** Reference split: with a known zero reference (synthetic coupled tanh and shapes) structured p 9–32 strict success is 100%, against 43% on measured data scored to the best loss found; both halves keep ▲ (186× faster than native GSL LM on the known-reference problems, +7 points and 2.0× on the measured ones). Recovery: R1 records every fit's relative parameter error against the known truth (permutation- and sign-aware). On tanh/sin, rational and coupled tanh every strict solve by every solver recovers the parameters to ≤ 1e-4, so loss-based success is not hiding wrong answers. Exp-mixture parameters are not identifiable above p = 8: every solver but SARAH reaches the loss there, with median errors of 0.15–0.33. | `r8-0.4.0/report.md`, `r1n-0.4.0` (`param_err`) |
| R9 | Done (owner scope: the 4 domains #228 has built; sorption and economics are #228 follow-ups) | **Mostly confirmed.** At p ≤ 32 symbfitrs keeps ▲ on biology (E. coli growth: 98% vs 100% success, 50× faster), electrical physics (impedance: 3.2–5.1× against MINPACK) and chemistry (XPS: 3.8× against native GSL LM at p 1–8, +5 points at 9–32). On soil physics (Hohenbrink retention) it is **◆ mixed**: 85× faster than VarProPy but solving 91% against 99%. Chemistry sorption has no suite yet, and the economics suite (PSTR) runs but its results are not published, for data-rights reasons. | `r9-0.4.0/report.md` (`bench/competitive/experiments/r9_domains.py`) |
| R10 | Done | **symbfitrs is behind on large mixtures.** Variable projection over LAPACK (our own, not a published library) is faster from about 200 parameters: up to 4× on exponential mixtures and 3× on sine and Lorentzian lines. At 33–100 they are level. Native solvers also use far less memory than a Python process running symbfitrs. | `r10-mixtures-0.4.0` ([run 50923228216](https://github.com/wd7512/symbfitrs/actions/runs/50923228216)) |

### Non-goals (revisit when the evidence changes)

- **GPU and device-memory competition.** The library is a CPU fitter. Host RSS is never compared
  with VRAM.
- **End-to-end symbolic regression search.** PySR and SAGE-Fit are compared as fitters only.
- **Optimising large or sparse cases at the expense of small-fit STC/LTC.** R1–R5 measure first;
  any route they motivate must pass the gate like everything else.
- **Claiming a class from one dataset.** A row is a sample of a class, never the class.

## Rerun a box

From the checkout you want to test, use Python 3.12, Rust and uv. Each **Run** link
in the tables shows the arguments to append to `uv run python -m bench.competitive run`. The
runner uses your local extension and reports its version, Git revision and whether
the solver sources have uncommitted changes.

```sh
uv run python -m bench.competitive list
uv run python -m bench.competitive run large_dense 101-250 --estimate
uv run python -m bench.competitive run large_dense 101-250 --against scipy_l_bfgs --quick
uv run python -m bench.competitive run large_dense 101-250 --against scipy_l_bfgs
uv run --with pyceres==2.6 python -m bench.competitive run large_dense 101-250
```

The last command runs the full box (30 cases with six fitters). **Local box: advantage**
means symbfitrs beat every ranked competitor in that run. For time and peak RSS,
ratios above one favour symbfitrs. Read solve rates alongside time, which uses only
shared solves. Brackets give 95% intervals. A faster time alone may leave a mixed
verdict if the competitor solves more cases.

- `--estimate` lists fit counts, total scoring budgets and available historical peak
  memory. Wall time also includes process startup, warmup and model construction.
  Large cases can require several GiB even in a preview.
- `--quick` samples up to three cases per source with the original budgets and seeds.
  Its ratios are descriptive. `--against` selects one solver ID from the list.
  Neither option awards a box verdict.
- Use `--view memory` for peak RSS, `--target loose` for loose runtime targets,
  or a ratio bin such as `large_n np-16-64` for observations per parameter.
  The batched row replays isolated fits. Queue throughput is a separate R6 experiment.

The runner selects the archived case IDs and reruns each side on this machine.
R1 uses the published NumPy derivatives. Release suites load bundled fixtures and
recompute best-found references from the local fits, so changing the solver set
can change those references. Compare on an idle machine. Treat the published
numbers as context across machines. The runner writes raw measurements, build
information and comparisons under `results/competitive/`. The published evidence
stays unchanged.

For optional Python baselines use `uv run --group baselines python -m bench.competitive run …`.
Full release comparisons can also require CPU PyTorch, GSL and native Ceres.
See the [chart workflow](../../.github/workflows/benchmark-charts.yml) for Linux
dependencies. Missing solvers, mismatched case IDs or failed fits stop the comparison.
Use a single installed competitor for a narrower test.

## Updating the map

1. After a release chart sweep (`benchmark-charts.yml`), download its `benchmark-charts`
   artifact.
2. Create the destination directory and extract the cases with
   `uv run python -m bench.competitive extract <artifact>/results docs/competitive/evidence/sweep-<version>/cases.csv.gz`.
3. Copy the artifact’s `docs/benchmark-manifest.json` beside the cases as `manifest.json`.
4. Add a `[[source]]` entry in `taxonomy.toml` with `release = "<version>"` for the chart
   sweep. Keep exactly one active release sweep. Individual experiments retain their own
   versions and caps. Retire the source it replaces with
   `superseded_by = "<new id>"` on the old entry: it leaves the map but keeps its provenance and
   files, so links to old evidence still resolve.
5. Run `uv run python -m bench.competitive.experiments.r8_reference_types` and
   `uv run python -m bench.competitive.experiments.r9_domains` to archive the split reports under
   `evidence/r8-<version>/` and `evidence/r9-<version>/`. Use `--out DIR` for a trial run.
6. Run `uv run python -m bench.competitive build` to regenerate the register, SVG and
   tables in both documents. The guide scores the application suites directly from the sweep.
   A unit test runs `build --check` to catch stale generated content.
7. Review every status that changed against the raw records before merging. A status change is a
   claim change and needs the owner. Mark incomparable evidence (a different target, harness or
   reference type) in its source's `caveat` rather than mixing it in.

Check the guide's prose, chart description, source dates and experiment summaries against
the refreshed numbers in the same PR. A fresh release sweep does not refresh independent
experiments. Keep the original version visible beside their claims.

### Adding an application

Start with a [representative benchmark](../how-to/how-to-add-a-benchmark.md). Once its
results can be published in the release sweep, add the suite ID and reader-facing label
to `[applications]` in `taxonomy.toml`. Check the relevant row's `match` rules and, if
applicable, the reference split in `r8_reference_types.py`. Rebuild the guide and check
case counts, starts, success and time against the raw records. Record limitations even
when the comparison favours symbfitrs. For a new hypothesis without data, describe
what to test in the guide and leave it out of the measured table.

## Sources

- **sweep-300-0.4.0 (release sweep):** `benchmark-charts` [run 50530858589](https://github.com/wd7512/symbfitrs/actions/runs/50530858589),
  symbfitrs 0.4.0 from PyPI with the benchmark code after #236, #297, #299 and #300, 2026-12-19,
  AMD EPYC 7763 (2 cores, 4 threads), pinned to one CPU. Independent calls at 1 and 10 ms
  (protocol `independent-capped-v1`), 1,565 problems with one objective each (547 recovery,
  148 fixed, 870 best found), now including the 396 noise-audit problems in the small dense
  row. Versions, roster and topology are in
  [`evidence/sweep-300-0.4.0/manifest.json`](evidence/sweep-300-0.4.0/manifest.json); the
  final-cap cases are in [`evidence/sweep-300-0.4.0/cases.csv.gz`](evidence/sweep-300-0.4.0/cases.csv.gz).
- **sweep-236-0.4.0 (superseded, kept as evidence):** `benchmark-charts` [run 50501447640](https://github.com/wd7512/symbfitrs/actions/runs/50501447640),
  symbfitrs 0.4.0 from PyPI with the benchmark code of PR #236, 2026-12-19, pinned to one CPU.
  Independent calls at 1 and 10 ms (protocol `independent-capped-v1`), 1,169 problems with one
  objective each, compact synthetic grid. Versions, roster and topology are in
  [`evidence/sweep-236-0.4.0/manifest.json`](evidence/sweep-236-0.4.0/manifest.json); the
  final-cap cases are in [`evidence/sweep-236-0.4.0/cases.csv.gz`](evidence/sweep-236-0.4.0/cases.csv.gz).
- **sweep-0.4.0 (superseded, kept as evidence):** `benchmark-charts` [run 50069634218](https://github.com/wd7512/symbfitrs/actions/runs/50069634218),
  symbfitrs 0.4.0 from PyPI, 2026-12-17, AMD EPYC 9V45 (2 cores, 4 threads), pinned to one CPU.
  Library versions are in [`evidence/sweep-0.4.0/manifest.json`](evidence/sweep-0.4.0/manifest.json).
  Nine of the ten configured suites have records (corporate investment produced none), and each
  measured cell has 29–662 cases. The case-level extract is in
  [`evidence/sweep-0.4.0/cases.csv.gz`](evidence/sweep-0.4.0/cases.csv.gz).
  The p = 128–999 scale diagnostic (symbfitrs only) is in `scale-diagnostic.jsonl`.
- **pilot-0.3.4:** large-scale pilot, symbfitrs 0.3.4 from PyPI, 2026-12-16, Intel Xeon 6975P-C
  (the runtime/RSS run was on a 6973P-C),
  one seed, y = tanh(Aθ) + 0.1 sin(Aθ), n = 4p, FP64, all solvers from θ = 0.
  [Matched-MSE run 49696389670](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) and
  [runtime/RSS run 49695530063](https://github.com/wd7512/symbfitrs/actions/runs/49695530063).
  The experiment's branch has been deleted, so its script, workflow, logs and CPU topology are kept
  in [`evidence/pilot-0.3.4/`](evidence/pilot-0.3.4/). symbfitrs' hit times are shifted
  up by the unobserved setup and tail (at most 0.76 s at p = 1,000), which favours the baselines.
