# Competitive advantage map

Where symbfitrs is measurably ahead of other fitters, where it is level or behind, and where
nobody has measured yet. The statuses come from versioned evidence
([`competitive/register.csv`](competitive/register.csv)) by fixed rules
([`competitive/taxonomy.toml`](competitive/taxonomy.toml)). They are regenerated, not hand-edited
(see [Updating the map](#updating-the-map)). Tracked in #291.

> **Draft — awaiting owner review.** The taxonomy, the parity policy (1.2× time band, 5-point
> success margin) and the research priorities below are proposals. Until they are approved, no
> status here is a published competitive claim.

## In two minutes

- **Ahead (measured, 0.4.0):** small dense p ≤ 8; separable problems from p = 1 to 5,000;
  structured problems at p ≤ 32; observation counts up to n = 10⁷; batched queues. symbfitrs
  solves at least as many cases as every alternative tested, and is faster on the cases both
  solve: 4.7–9.4× on large n, 7–49× against L-BFGS-B on the separable row (exp-mixture). Above p = 500
  only SciPy TRF keeps up, 2.3× slower at p 501–1,000; above p = 1,000 the others solve 0–40% of
  cases against symbfitrs' 100%.
- **Batched (R6):** a 500-fit queue clears in 0.5–2.0 s with symbfitrs against 4.5–18 s for
  SciPy LM or Ceres in a process pool of the same size (1–4 workers). symbfitrs solves 495 of 500
  at the strict target; the others solve 363–413.
- **Level:** small dense problems with 9–32 parameters against native MINPACK (0.77× symbfitrs'
  time, interval 0.51–1.16×). R7 found the same iteration counts and a fixed cost of about 12 µs
  per step, amplified by the indicator-column harness MGH uses. Also level: large dense p 33–100
  against L-BFGS-B (1.02×).
- **Behind (measured):**
  - Large, well-conditioned dense and structured problems from p ≈ 100, against SciPy L-BFGS-B
    with hand-written NumPy gradients: 1.7–13× slower on structured p 33–5,000, 3.4–28× on large
    dense p 101–5,000. Above p = 5,000 L-BFGS-B reaches the strict target within 60 s on every
    case, symbfitrs on none. Both recover the true parameters, so the loss is speed, not accuracy.
    Pooled over p ≥ 250, L-BFGS-B is 19× faster on tanh/sin, 5.0× on coupled tanh and 4.0× on the
    rational family. symbfitrs' Levenberg–Marquardt step costs O(n·p²) against L-BFGS-B's O(n·p),
    and these families need few steps.
  - Sparse problems from p = 251. symbfitrs fits the whole expression densely. Sparse Ceres and
    SciPy TRF with LSMR are 13–67× faster at p 251–1,000, and above p = 1,000 they solve 80–94% of
    cases against 0–27%. At p = 10,000 symbfitrs runs out of memory under a 12 GiB cap.
  - Memory: large dense and structured problems from p = 101 (0.28–0.81× the RSS of SARAH or
    L-BFGS-B), large observation counts (0.53–0.67× SARAH, which streams mini-batches), sparse
    problems from p = 101.
- **Where symbfitrs still wins at large p: hard problems.** On the exp-mixture family symbfitrs
  is 8× faster than L-BFGS-B pooled over p ≥ 250 and solves 15 cases it misses; at p = 2,000 it
  is the only solver to solve every case.
- **Derivative code matters as much as the solver.** An earlier R1 run gave every competitor its
  derivatives from the compiled symbfitrs model. There L-BFGS-B was 2.6–15× slower than symbfitrs
  on large dense problems up to p = 1,000, because each of its many steps paid symbfitrs' per-call
  cost from Python. With hand-written NumPy
  derivatives it is the fastest solver above p ≈ 100, as the 0.3.4 pilot found. The map uses the
  NumPy run; the earlier one stays in the evidence as a solver-overhead control.
- **Parameter recovery (R8):** wherever a solver reaches the strict MSE target on an identifiable
  family it recovers the true parameters (relative error ≤ 1e-4), so loss-based success and
  recovery agree. Exp-mixture parameters are not identifiable above p = 8 for any solver.
- **New domains (R9):** the wins hold at p ≤ 32 on biology, electrical physics and chemistry (XPS)
  data. Soil retention is ◆ mixed: 85× faster than VarProPy but 91% against 99% success.
- **Memory caveat:** R1's memory cells use competitors' own NumPy derivatives. R3 and R5 still give
  competitors the compiled symbfitrs model, whose tape buffers are 40% of symbfitrs' extra heap
  at p = 1,000 (R2), so those cells overstate any symbfitrs lead.
- **Absolute weakness inside an advantage:** structured problems with 9–32 parameters. symbfitrs
  wins the comparison but reaches the strict target within 25 ms on only 45% of cases: Stringer
  56%, impedance 50%, XPS 8% (XPS fits are scored to 1 s in the README and mostly need more than
  25 ms). Being ahead of the field is not the same as solving the class.

## Start here: where to contribute

Every cell of the map is now measured or n/a. Experiments R1–R9 are done; what they found is
in the [research backlog](#research-backlog). What is left to contribute:

| Next step | What it settles | Blocked on | Effort |
|---|---|---|---|
| Soil retention success | Why symbfitrs solves 91% of soil-retention cases against VarProPy's 99% (R9's one ◆) | — | S |
| Sorption and economics domains (rest of [R9](#research-backlog)) | Whether the wins hold on #228's last two domains | #228 | L |
| A first-order or quasi-Newton path for large p | R1's loss to L-BFGS-B on well-conditioned problems from p ≈ 100 | Design first | L |
| R3 and R5 with competitors' own derivatives | The large-n memory cells and the RAM-cap table without the symbfitrs tape in every competitor's process | — | M |
| A symbolic-sparsity route | R4's sparse loss (13–67× from p = 251, out of memory at 10,000) | Design first | L |
| Per-step overhead | R7's ~12 µs per step, the whole of the small dense 9–32 parity | — | M |

S is under a day of runner time and scripting, M a few days, L a week or more. When an experiment
is done, add its results as a `[[source]]` and rebuild ([Updating the map](#updating-the-map)), then
open a PR. The map's evidence is `needs-owner`, so the owner reviews the new statuses.

## Runtime and success map

<img alt="Runtime and success at the strict target by problem structure and parameter count. Small dense: advantage at p 1–8, parity at 9–32. Separable: advantage from p 1 to 5,000, parity above. Structured: advantage at p 1–32, disadvantage from 33. Large dense: parity at p 33–100, disadvantage from 101. Sparse: advantage at p 33–250, disadvantage from 251. Large observation counts and batched throughput: advantage at every measured size." src="competitive/runtime-map.svg">


Each cell compares symbfitrs with every fixed competitor measured there and shows the **least
favourable** result, so ▲ means "ahead of every alternative tested", not "ahead of the typical
one". Main view: each suite's strict target, success within a 25 ms cap, one thread, setup
excluded. The 25 ms cap is common to every suite. The README scores some suites to 100 ms or
1 s, and those later solves count as unsolved here, for symbfitrs and competitors alike.
Large-dense cells come from R1 with competitors' own NumPy derivatives (60 s cap per fit). The
small squares in each box show every solver compared there, one square each, coloured by its own
status; the box's text names the least favourable one and how many were compared.

Reading a cell: **— n/a** means the row does not apply at that size (small dense stops at 32
parameters, where large dense starts; sparse problems start at 33; large-n and batched rows cover
the small models they are about). **? unverified → R*n*** means nobody has measured it yet, and
names the [backlog experiment](#research-backlog) that would. A bare **? unverified** is a
gap no planned experiment reaches yet (p above 5,000, or large dense and sparse problems with
more than 64 observations per parameter).

<!-- generated:runtime-strict -->
| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ▲ advantage<br>worst of 15: Ceres via pyceres<br>15▲ | ● parity<br>worst of 15: MINPACK (Rust)<br>2● 11▲ 2✕ | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ▲ advantage<br>worst of 14: varpro crate<br>14▲ | ▲ advantage<br>worst of 14: VarProPy<br>14▲ | ▲ advantage<br>worst of 15: SciPy trf<br>15▲ | ▲ advantage<br>worst of 5: SciPy trf<br>5▲ | ▲ advantage<br>worst of 5: SciPy L-BFGS-B<br>5▲ | ▲ advantage<br>worst of 5: SciPy trf<br>5▲ | ▲ advantage<br>worst of 5: SciPy trf<br>5▲ | ● parity<br>worst of 5: Ceres via pyceres<br>5● |
| Structured equations / specialised starts | ▲ advantage<br>worst of 13: iminuit Migrad<br>13▲ | ▲ advantage<br>worst of 13: GSL LM (native)<br>13▲ | ▼ disadvantage<br>worst of 15: SciPy L-BFGS-B<br>1▼ 12▲ 2✕ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4● |
| Large dense nonlinear | — n/a | — n/a | ● parity<br>worst of 5: SciPy L-BFGS-B<br>1● 4▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 2● 2▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>2▼ 1● 2▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>2▼ 1◆ 2▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4● |
| Sparse / local parameter dependencies | — n/a | — n/a | ▲ advantage<br>worst of 4: SciPy lm<br>4▲ | ▲ advantage<br>worst of 4: SciPy lm<br>4▲ | ▼ disadvantage<br>worst of 4: SciPy trf with LSMR and Jacobian sparsity<br>3▼ 1▲ | ▼ disadvantage<br>worst of 4: Ceres via pyceres, sparse normal Cholesky<br>3▼ 1● | ▼ disadvantage<br>worst of 3: Ceres via pyceres, sparse normal Cholesky<br>3▼ | ▼ disadvantage<br>worst of 4: Ceres via pyceres, sparse normal Cholesky<br>2▼ 2● |
| Large observation counts (n independent of p) | ▲ advantage<br>worst of 6: SciPy lm<br>6▲ | ▲ advantage<br>worst of 6: SciPy trf<br>6▲ | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Repeated fits / symbolic regression / batched throughput | ▲ advantage<br>worst of 2: SciPy lm<br>2▲ | ▲ advantage<br>worst of 2: SciPy lm<br>2▲ | ▲ advantage<br>worst of 2: SciPy lm<br>2▲ | — n/a | — n/a | — n/a | — n/a | — n/a |
<!-- /generated -->

<details><summary>Loose-target view</summary>

<!-- generated:runtime-loose -->
| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ▲ advantage<br>worst of 15: Ceres via pyceres<br>15▲ | ● parity<br>worst of 15: MINPACK (Rust)<br>2● 11▲ 2✕ | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ▲ advantage<br>worst of 14: varpro crate<br>14▲ | ▲ advantage<br>worst of 14: GSL LM (native)<br>14▲ | ▲ advantage<br>worst of 15: Ceres via pyceres<br>15▲ | ▲ advantage<br>worst of 5: Ceres via pyceres<br>5▲ | ▲ advantage<br>worst of 5: SciPy L-BFGS-B<br>5▲ | ▼ disadvantage<br>worst of 4: SciPy L-BFGS-B<br>1▼ 3▲ | ● parity<br>worst of 4: SciPy L-BFGS-B<br>1● 3▲ | ● parity<br>worst of 5: Ceres via pyceres<br>5● |
| Structured equations / specialised starts | ▲ advantage<br>worst of 13: iminuit Migrad<br>13▲ | ▲ advantage<br>worst of 13: Ceres C++ autodiff, tight tol.<br>13▲ | ▼ disadvantage<br>worst of 15: SciPy L-BFGS-B<br>1▼ 1● 11▲ 2✕ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 1● 3▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 1● 3▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 2● 2▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4● |
| Large dense nonlinear | — n/a | — n/a | ● parity<br>worst of 5: SciPy L-BFGS-B<br>1● 4▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 2● 2▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>3▼ 2▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>2▼ 1● 2▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>2▼ 1◆ 2▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4● |
| Sparse / local parameter dependencies | — n/a | — n/a | ● parity<br>worst of 4: Ceres via pyceres<br>1● 3▲ | ▼ disadvantage<br>worst of 4: SciPy trf with LSMR and Jacobian sparsity<br>2▼ 2▲ | ▼ disadvantage<br>worst of 4: SciPy trf with LSMR and Jacobian sparsity<br>3▼ 1● | ▼ disadvantage<br>worst of 4: SciPy trf with LSMR and Jacobian sparsity<br>3▼ 1▲ | ▼ disadvantage<br>worst of 4: SciPy trf with LSMR and Jacobian sparsity<br>3▼ 1● | ▼ disadvantage<br>worst of 4: Ceres via pyceres, sparse normal Cholesky<br>2▼ 2● |
| Large observation counts (n independent of p) | ▲ advantage<br>worst of 6: Ceres via pyceres<br>6▲ | ◆ mixed<br>worst of 6: PyTorch Adam<br>1◆ 5▲ | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Repeated fits / symbolic regression / batched throughput | ▲ advantage<br>worst of 2: SciPy lm<br>2▲ | ▲ advantage<br>worst of 2: SciPy lm<br>2▲ | ▲ advantage<br>worst of 2: Ceres via pyceres<br>2▲ | — n/a | — n/a | — n/a | — n/a | — n/a |
<!-- /generated -->
</details>

<details><summary>Observations per parameter (n:p), strict target</summary>

<!-- generated:runtime-np -->
| Problem / workload | n:p ≤ 4 | n:p 4–16 | n:p 16–64 | n:p > 64 |
|---|---|---|---|---|
| Small dense nonlinear curve fitting | ● parity<br>worst of 15: GSL LM (native)<br>2● 11▲ 2✕ | ▲ advantage<br>worst of 13: Ceres C++ autodiff, tight tol.<br>13▲ | ▲ advantage<br>worst of 13: varpro crate<br>13▲ | ▲ advantage<br>worst of 13: MINPACK (Rust)<br>13▲ |
| Linear and separable nonlinear | ▲ advantage<br>worst of 15: SciPy trf<br>15▲ | ▲ advantage<br>worst of 15: SciPy trf<br>15▲ | ▲ advantage<br>worst of 15: varpro crate<br>15▲ | ▲ advantage<br>worst of 1: SARAH (NumPy)<br>1▲ |
| Structured equations / specialised starts | ● parity<br>worst of 15: SciPy L-BFGS-B<br>1● 12▲ 2✕ | ▼ disadvantage<br>worst of 15: SciPy L-BFGS-B<br>1▼ 14▲ | ▼ disadvantage<br>worst of 15: SciPy L-BFGS-B<br>1▼ 14▲ | ▲ advantage<br>worst of 13: GSL LM (native)<br>13▲ |
| Large dense nonlinear | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 1● 3▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 4▲ | ▼ disadvantage<br>worst of 5: SciPy L-BFGS-B<br>1▼ 2● 2▲ | ● parity<br>worst of 5: SciPy L-BFGS-B<br>1● 4▲ |
| Sparse / local parameter dependencies | ▼ disadvantage<br>worst of 4: Ceres via pyceres, sparse normal Cholesky<br>1▼ 1◆ 2● | ▼ disadvantage<br>worst of 4: Ceres via pyceres, sparse normal Cholesky<br>2▼ 1● 1▲ | ▼ disadvantage<br>worst of 4: SciPy trf with LSMR and Jacobian sparsity<br>2▼ 1◆ 1▲ | ● parity<br>worst of 4: SciPy trf with LSMR and Jacobian sparsity<br>1● 3▲ |
| Large observation counts (n independent of p) | ▲ advantage<br>worst of 6: SciPy lm<br>6▲ | ▲ advantage<br>worst of 5: SciPy lm<br>5▲ | ▲ advantage<br>worst of 5: Ceres via pyceres<br>5▲ | ▲ advantage<br>worst of 6: SciPy lm<br>6▲ |
| Repeated fits / symbolic regression / batched throughput | ▲ advantage<br>worst of 2: SciPy lm<br>2▲ | ▲ advantage<br>worst of 2: SciPy lm<br>2▲ | ▲ advantage<br>worst of 2: Ceres via pyceres<br>2▲ | ▲ advantage<br>worst of 2: Ceres via pyceres<br>2▲ |
<!-- /generated -->
</details>

### Evidence behind each measured cell

The least favourable competitor for each cell, at the strict target. Success counts all cases
the competitor can express (supported cases). Unsolved cases and cases with no competitor record
(a watchdog kill; `missing_share` in the register, at most 11%) count as failures. Δ is
symbfitrs minus the competitor, in percentage points. The time ratio is the competitor's time
over symbfitrs' (above 1 means symbfitrs is faster), as a geometric mean over the cases both
solve. Intervals are 95% bootstraps over problems. The register has every competitor, both
targets, unconditional success, unsupported and missing shares, and the caveats.

<!-- generated:evidence -->
| Row | p | Least favourable competitor | Status | Problems / cases | Success, symbfitrs vs competitor (supported) | Δ points [95% CI] | Time ratio [95% CI] | Source |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | 1–8 | Ceres via pyceres (Python, closed-form NumPy derivatives) | ▲ advantage (measured) | 18 / 18 | 100% vs 100% | +0.0 [+0.0, +0.0] | 8.49× [7.66, 9.31] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Small dense nonlinear curve fitting | 9–32 | MINPACK (Rust) (native, exact derivatives) | ● parity (measured) | 18 / 49 | 92% vs 94% | -2.0 [-6.4, +0.0] | 0.77× [0.51, 1.16] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Linear and separable nonlinear | 1–8 | varpro crate (native, exact derivatives) | ▲ advantage (measured) | 40 / 80 | 95% vs 94% | +1.2 [+0.0, +3.8] | 35.92× [16.14, 82.80] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Linear and separable nonlinear | 9–32 | VarProPy (Python, finite differences) | ▲ advantage (measured) | 20 / 40 | 100% vs 100% | +0.0 [+0.0, +0.0] | 301.84× [283.70, 325.18] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Linear and separable nonlinear | 33–100 | SciPy trf (Python, closed-form NumPy derivatives) | ▲ advantage (measured) | 36 / 36 | 100% vs 100% | +0.0 [+0.0, +0.0] | 6.07× [5.34, 7.12] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Linear and separable nonlinear | 101–250 | SciPy trf (Python, closed-form NumPy derivatives) | ▲ advantage (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 4.35× [3.54, 5.97] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Linear and separable nonlinear | 251–500 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▲ advantage (measured) | 15 / 15 | 100% vs 93% | +6.7 [+0.0, +20.0] | 6.99× [5.47, 9.09] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Linear and separable nonlinear | 501–1,000 | SciPy trf (Python, closed-form NumPy derivatives) | ▲ advantage (measured) | 10 / 10 | 100% vs 100% | +0.0 [+0.0, +0.0] | 2.26× [1.91, 2.71] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Linear and separable nonlinear | 1,001–5,000 | SciPy trf (Python, closed-form NumPy derivatives) | ▲ advantage (measured) | 10 / 10 | 100% vs 40% | +60.0 [+30.0, +90.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Linear and separable nonlinear | >5,000 | Ceres via pyceres (Python, closed-form NumPy derivatives) | ● parity (measured) | 3 / 3 | 0% vs 0% | +0.0 [+0.0, +0.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Structured equations / specialised starts | 1–8 | iminuit Migrad (Python, finite differences) | ▲ advantage (measured) | 338 / 626 | 92% vs 89% | +3.2 [+0.3, +6.1] | 48.30× [44.66, 51.96] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Structured equations / specialised starts | 9–32 | GSL LM (native) (native, exact derivatives) | ▲ advantage (measured) | 556 / 662 | 45% vs 38% | +6.6 [+3.2, +10.3] | 3.12× [2.38, 4.10] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Structured equations / specialised starts | 33–100 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 36 / 36 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.60× [0.49, 0.73] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Structured equations / specialised starts | 101–250 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.37× [0.35, 0.40] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Structured equations / specialised starts | 251–500 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.23× [0.22, 0.24] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Structured equations / specialised starts | 501–1,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 10 / 10 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.17× [0.16, 0.18] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Structured equations / specialised starts | 1,001–5,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 10 / 10 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.07× [0.07, 0.08] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Structured equations / specialised starts | >5,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 3 / 3 | 0% vs 100% | -100.0 [-100.0, -100.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Large dense nonlinear | 33–100 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ● parity (measured) | 72 / 72 | 100% vs 100% | +0.0 [+0.0, +0.0] | 1.02× [0.83, 1.26] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Large dense nonlinear | 33–100 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.77× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| Large dense nonlinear | 101–250 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 30 / 30 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.29× [0.21, 0.42] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Large dense nonlinear | 101–250 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.17× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| Large dense nonlinear | 251–500 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 30 / 30 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.12× [0.08, 0.17] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Large dense nonlinear | 251–500 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.07× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| Large dense nonlinear | 501–1,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 20 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.09× [0.07, 0.13] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Large dense nonlinear | 501–1,000 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.03× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| Large dense nonlinear | 1,001–5,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 20 / 20 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.04× [0.03, 0.05] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Large dense nonlinear | >5,000 | SciPy L-BFGS-B (Python, closed-form NumPy derivatives) | ▼ disadvantage (measured) | 6 / 6 | 0% vs 100% | -100.0 [-100.0, -100.0] | –× [–, –] | [r1n-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50371879789) |
| Sparse / local parameter dependencies | 33–100 | SciPy lm (Python, exact analytic derivatives) | ▲ advantage (measured) | 60 / 60 | 100% vs 100% | +0.0 [+0.0, +0.0] | 1.79× [1.54, 2.05] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | 101–250 | SciPy lm (Python, exact analytic derivatives) | ▲ advantage (measured) | 30 / 30 | 100% vs 100% | +0.0 [+0.0, +0.0] | 2.32× [1.86, 2.85] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | 251–500 | SciPy trf with LSMR and Jacobian sparsity (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 12 / 12 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.01× [0.01, 0.03] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | 501–1,000 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 36 / 36 | 86% vs 92% | -5.6 [-19.4, +8.3] | 0.08× [0.06, 0.11] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | 1,001–5,000 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 33 / 33 | 27% vs 94% | -66.7 [-81.8, -51.5] | –× [–, –] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | >5,000 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 15 / 15 | 0% vs 80% | -80.0 [-100.0, -60.0] | –× [–, –] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Large observation counts (n independent of p) | 1–8 | SciPy lm (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 48 / 48 | 100% vs 100% | +0.0 [+0.0, +0.0] | 4.71× [4.16, 5.32] | [r3-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50306157865) |
| Large observation counts (n independent of p) | 9–32 | SciPy trf (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 48 / 48 | 88% vs 83% | +4.2 [+0.0, +10.4] | 9.40× [8.01, 11.60] | [r3-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50306157865) |
| Repeated fits / symbolic regression / batched throughput | 1–8 | SciPy lm (Python, finite differences) | ▲ advantage (measured) | 250 / 500 | 97% vs 88% | +8.6 [+6.2, +11.0] | 10.38× [9.56, 11.25] | [r6-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Repeated fits / symbolic regression / batched throughput | 9–32 | SciPy lm (Python, finite differences) | ▲ advantage (measured) | 30 / 60 | 100% vs 95% | +5.0 [+0.0, +11.7] | 30.40× [25.54, 35.71] | [r6-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Repeated fits / symbolic regression / batched throughput | 33–100 | SciPy lm (Python, finite differences) | ▲ advantage (measured) | 60 / 120 | 100% vs 65% | +35.0 [+24.2, +45.8] | 19.21× [15.45, 23.83] | [r6-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
<!-- /generated -->

## Memory map

Peak RSS is a separate dimension, not folded into runtime. Every number is whole-process peak
RSS measured by `/usr/bin/time` around one fresh process. It includes the interpreter, imports,
data and compiled model, not just the solver's own allocation. The ratio band is the same
1.2× as for time. In R3 and R5 every competitor's process also holds the compiled symbfitrs
model it takes derivatives from, so those cells overstate any symbfitrs lead (see the memory
caveat in [In two minutes](#in-two-minutes)). R1's competitors use their own NumPy derivatives.


<!-- generated:memory -->
| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ● parity<br>worst of 5: SARAH (NumPy)<br>1● 4▲ | ● parity<br>worst of 5: SARAH (NumPy)<br>1● 4▲ | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ● parity<br>worst of 5: SARAH (NumPy)<br>1● 4▲ | ● parity<br>worst of 5: SARAH (NumPy)<br>1● 4▲ | ● parity<br>worst of 5: SARAH (NumPy)<br>1● 4▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>1▼ 4▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>1▼ 1● 3▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>1▼ 1● 3▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>2▼ 2● 1▲ | ● parity<br>worst of 5: SARAH (NumPy)<br>2● 3▲ |
| Structured equations / specialised starts | ● parity<br>worst of 5: SARAH (NumPy)<br>1● 4▲ | ● parity<br>worst of 5: SARAH (NumPy)<br>1● 4▲ | ● parity<br>worst of 5: SARAH (NumPy)<br>2● 3▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>1▼ 2● 2▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>3▼ 1● 1▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>3▼ 1● 1▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>4▼ 1▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>4▼ 1● |
| Large dense nonlinear | — n/a | — n/a | ● parity<br>worst of 5: SARAH (NumPy)<br>4● 1▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>1▼ 3● 1▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>2▼ 2● 1▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>3▼ 1● 1▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>2▼ 2● 1▲ | ▼ disadvantage<br>worst of 5: SARAH (NumPy)<br>2▼ 2● 1▲ |
| Sparse / local parameter dependencies | — n/a | — n/a | ● parity<br>worst of 4: Ceres via pyceres<br>2● 2▲ | ▼ disadvantage<br>worst of 4: Ceres via pyceres, sparse normal Cholesky<br>1▼ 2● 1▲ | ▼ disadvantage<br>worst of 4: Ceres via pyceres, sparse normal Cholesky<br>3▼ 1● | ▼ disadvantage<br>worst of 4: Ceres via pyceres, sparse normal Cholesky<br>3▼ 1● | ▼ disadvantage<br>worst of 4: SciPy trf with LSMR and Jacobian sparsity<br>2▼ 2● | ▼ disadvantage<br>worst of 4: SciPy trf with LSMR and Jacobian sparsity<br>2▼ 1● 1▲ |
| Large observation counts (n independent of p) | ▼ disadvantage<br>worst of 6: SARAH (NumPy)<br>1▼ 1● 4▲ | ▼ disadvantage<br>worst of 6: SARAH (NumPy)<br>1▼ 5▲ | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Repeated fits / symbolic regression / batched throughput | ▲ advantage<br>worst of 2: Ceres via pyceres<br>2▲ | ▲ advantage<br>worst of 2: Ceres via pyceres<br>2▲ | ▲ advantage<br>worst of 2: Ceres via pyceres<br>2▲ | — n/a | — n/a | — n/a | — n/a | — n/a |
<!-- /generated -->

### Speed and memory together

At matched accuracy (MSE ≤ 1e-24, same start). A solver is Pareto-optimal when no other solver
is both at least as fast and at least as small; otherwise the table names the solvers that dominate
it. symbfitrs is dominated by L-BFGS-B at every tested size.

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
`competitive/evidence/pilot-0.3.4/runtime-rss.txt`, on an Intel Xeon 6973P-C VM). It gave the
same picture: 327 MiB for symbfitrs at p = 1,000 against 114 MiB for L-BFGS and 113 MiB for SARAH.

**Capped runs (R5).** Each fit ran under a `systemd-run -p MemoryMax=` cap, stepping up through the
budgets until it fit. A cell is the largest p that solved under that cap for both families
(tanh/sin and rational, n = 4p) ([run 50288391051](https://github.com/wd7512/symbfitrs/actions/runs/50288391051),
`competitive/evidence/r5-0.4.0/caps.csv`). Competitors take derivatives from the compiled symbfitrs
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

| Status | Rule (proposed, `[policy]` in `taxonomy.toml`) |
|---|---|
| ▲ advantage | Success is ≥ 5 points higher with a 95% interval above 0, or success is undecided (the difference is under 5 points or its interval spans 0) and the time ratio is ≥ 1.2× with its interval above 1. No metric favours the competitor. |
| ▼ disadvantage | The mirror image of advantage. |
| ◆ mixed | One metric favours symbfitrs and the other favours the competitor, for example more solves but slower. |
| ● parity | Neither success nor time separates the two, with at least 10 cases both solved so time could have; or neither solver reaches the target within the cap. |
| ✕ unsupported | The competitor cannot express at least 50% of the cases (VarPro packages need a separable form; PyTorch cannot take some expressions). This is recorded separately from failing. |
| ? unverified | Fewer than 3 problems, no evidence, or success undecided while both solve fewer than 10 common cases (too few to time). |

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
[`plans/BENCHMARK_GAPS.md`](plans/BENCHMARK_GAPS.md).

| Edge case | Covered by | Competitive status |
|---|---|---|
| Rank deficiency, ill-conditioning, near-collinear parameters | MGH singular problems, NIST Lanczos/Bennett5, gate rank reproducers (p ≤ 12) | Inside the small dense row only; not separated out |
| n < p, n ≈ p | MGH (m = p for 14 problems); nothing at scale | Gap |
| Noisy vs noise-free | Empirical suites are noisy; synthetic suites are noise-free with a zero reference | Not separated; no SNR sweep |
| Near, far and adversarial starts | Synthetic near/far, NIST start1/start2, MGH x0/10x0/100x0 | Pooled into each row; a per-start view is a backlog item |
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

## Research backlog

Ranked by practical impact, size of the measured gap, how plausible a structural advantage is,
cost, and confidence in the current evidence. **Measure first. Nothing here asks for solver
code,** and each item must leave small-fit STC/LTC no slower. Effort: S is under a day of
runner time and scripting, M a few days, L a week or more.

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
| R4 | Done | **Confirmed.** Up to p = 250 symbfitrs is ahead (1.8–2.3× against SciPy LM). From p = 251 sparse Ceres and SciPy TRF + LSMR are 13–67× faster, and above p = 1,000 symbfitrs mostly misses the 60 s cap. At p = 10,000 the dense path runs out of memory. A ≥ 10× gap justifies designing a symbolic-sparsity route. | `r4-0.4.0` ([run 50340086534](https://github.com/wd7512/symbfitrs/actions/runs/50340086534)) |
| R5 | Done | **Refuted.** Under a 256 MiB cap symbfitrs solves p = 500, as predicted, but so does every competitor. At 1 GiB symbfitrs alone reaches p = 2,000. Competitors here still use the compiled symbfitrs model; R1's NumPy-derivative run shows L-BFGS-B at 0.5× symbfitrs' RSS from p = 1,000, so this table flatters symbfitrs. See [RAM-budget feasibility](#ram-budget-feasibility). | `r5-0.4.0` |
| R6 | Done | **Confirmed.** The 500-fit queue clears 6.8–8.9× faster than SciPy LM or Ceres in equal-sized process pools (1, 2 and 4 workers), compile and setup included, with 495 strict solves against 364–413. | `r6-0.4.0` (`throughput-full.csv`) |
| R7 | Done | **Partly confirmed.** Iteration counts match MINPACK (median ratio 1.08). The gap is a fixed ~12 µs per step, decisive when MINPACK's whole fit takes 0.01–0.25 ms, plus the indicator-column harness MGH uses. Two start points stop just short of the strict target, worth 1–2 success points. | `r7-0.4.0/report.md` |
| R8 | Done | **Confirmed.** Reference split: with a known zero reference (synthetic coupled tanh and shapes) structured p 9–32 strict success is 100%, against 43% on measured data scored to the best loss found; both halves keep ▲ (186× faster than native GSL LM on the known-reference problems, +7 points and 2.0× on the measured ones). Recovery: R1 records every fit's relative parameter error against the known truth (permutation- and sign-aware). On tanh/sin, rational and coupled tanh every strict solve by every solver recovers the parameters to ≤ 1e-4, so loss-based success is not hiding wrong answers. Exp-mixture parameters are not identifiable above p = 8: every solver but SARAH reaches the loss there, with median errors of 0.15–0.33. | `r8-0.4.0/report.md`, `r1n-0.4.0` (`param_err`) |
| R9 | Done (owner scope: the 4 domains #228 has built; sorption and economics are #228 follow-ups) | **Mostly confirmed.** At p ≤ 32 symbfitrs keeps ▲ on biology (E. coli growth: 98% vs 100% success, 50× faster), electrical physics (impedance: 3.2–5.1× against MINPACK) and chemistry (XPS: 3.8× against native GSL LM at p 1–8, +5 points at 9–32). On soil physics (Hohenbrink retention) it is **◆ mixed**: 85× faster than VarProPy but solving 91% against 99%. Chemistry sorption has no suite yet, and the economics suite (PSTR) runs but its results are not published, for data-rights reasons. | `r9-0.4.0/report.md` (`bench/experiments/r9_domains.py`) |

### Non-goals (revisit when the evidence changes)

- **GPU and device-memory competition.** The library is a CPU fitter. Host RSS is never compared
  with VRAM.
- **End-to-end symbolic regression search.** PySR and SAGE-Fit are compared as fitters only.
- **Optimising large or sparse cases at the expense of small-fit STC/LTC.** R1–R5 measure first;
  any route they motivate must pass the gate like everything else.
- **Claiming a class from one dataset.** A row is a sample of a class, never the class.

## Updating the map

1. After a release chart sweep (`benchmark-charts.yml`), download its `benchmark-charts`
   artifact.
2. Extract the cases:
   `uv run python -m bench.competitive extract <artifact>/results docs/competitive/evidence/sweep-<version>/cases.csv.gz`.
3. Copy `docs/benchmark-manifest.json` beside the cases.
4. Add a `[[source]]` entry in `taxonomy.toml`. Retire the source it replaces by removing its entry
   and keeping its files, so links to old evidence still resolve.
5. Run `uv run python -m bench.competitive build`. It rewrites `register.csv`, `runtime-map.svg` and
   the generated blocks of this page. `build --check` fails when any of them is stale, and a unit
   test runs it.
6. Review every status that changed against the raw records before merging. A status change is a
   claim change and needs the owner. Mark incomparable evidence (a different target, harness or
   reference type) in its source's `caveat` rather than mixing it in.

Hand-written text outside the generated blocks, including the two-minute summary, must be
checked against the regenerated numbers in the same PR.

## Sources

- **sweep-0.4.0:** `benchmark-charts` [run 50069634218](https://github.com/wd7512/symbfitrs/actions/runs/50069634218),
  symbfitrs 0.4.0 from PyPI, 2026-12-17, AMD EPYC 9V45 (2 cores, 4 threads), pinned to one CPU.
  Library versions are in [`evidence/sweep-0.4.0/manifest.json`](competitive/evidence/sweep-0.4.0/manifest.json).
  Nine of the ten configured suites have records (corporate investment produced none), and each
  measured cell has 29–662 cases. The case-level extract is in
  [`evidence/sweep-0.4.0/cases.csv.gz`](competitive/evidence/sweep-0.4.0/cases.csv.gz).
  The p = 128–999 scale diagnostic (symbfitrs only) is in `scale-diagnostic.jsonl`.
- **pilot-0.3.4:** large-scale pilot, symbfitrs 0.3.4 from PyPI, 2026-12-16, Intel Xeon 6975P-C
  (the runtime/RSS run was on a 6973P-C),
  one seed, y = tanh(Aθ) + 0.1 sin(Aθ), n = 4p, FP64, all solvers from θ = 0.
  [Matched-MSE run 49696389670](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) and
  [runtime/RSS run 49695530063](https://github.com/wd7512/symbfitrs/actions/runs/49695530063).
  The experiment's branch has been deleted, so its script, workflow, logs and CPU topology are kept
  in [`evidence/pilot-0.3.4/`](competitive/evidence/pilot-0.3.4/). symbfitrs' hit times are shifted
  up by the unobserved setup and tail (at most 0.76 s at p = 1,000), which favours the baselines.
