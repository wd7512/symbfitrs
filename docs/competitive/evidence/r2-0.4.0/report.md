# R2 memory attribution — report

Command: `uv run --no-sync python -m bench.experiments.r2_memory --out out/r2_memory` | quick=False | idle massif heap 5.66 MiB | CPU INTEL(R) XEON(R) PLATINUM 8573C x4

## Hypothesis verdict

- p=500 (m=2000): massif peak heap 64.1 MiB, incremental over idle 58.4 MiB; named buffers explain 85.7% of incremental heap; 2 live Rust block(s) of size m*p*8 (7.6 MiB each) at peak.
- p=1000 (m=4000): massif peak heap 236.6 MiB, incremental over idle 230.9 MiB; named buffers explain 86.2% of incremental heap; 2 live Rust block(s) of size m*p*8 (30.5 MiB each) at peak.

## Named buffers (massif peak, by class)

### p=500
- Rust tape Bound buffer (f or fj program, Bound::new in src/tape.rs): 23.12 MiB (39.6% of incremental heap)
- Rust m x p block (Problem.x columns / solver Jacobian / factor clone): 15.24 MiB (26.1% of incremental heap)
- CPython interpreter/objects: 14.04 MiB (24.0% of incremental heap)
- python numpy array A (data, m x p): 7.64 MiB (13.1% of incremental heap)
- Rust p x p block (J'J gram / Cholesky or damped clone): 3.81 MiB (6.5% of incremental heap)
- Rust other (compiled programs / solver workspace): 0.25 MiB (0.4% of incremental heap)
- theory m*p*8 + p*p*8 = 9.5 MiB; fj tape buf >= 15.3 MiB, f tape buf >= 7.6 MiB.

### p=1000
- Rust tape Bound buffer (f or fj program, Bound::new in src/tape.rs): 92.04 MiB (39.9% of incremental heap)
- Rust m x p block (Problem.x columns / solver Jacobian / factor clone): 61.00 MiB (26.4% of incremental heap)
- CPython interpreter/objects: 37.44 MiB (16.2% of incremental heap)
- python numpy array A (data, m x p): 30.55 MiB (13.2% of incremental heap)
- Rust p x p block (J'J gram / Cholesky or damped clone): 15.26 MiB (6.6% of incremental heap)
- Rust other (compiled programs / solver workspace): 0.27 MiB (0.1% of incremental heap)
- theory m*p*8 + p*p*8 = 38.1 MiB; fj tape buf >= 61.1 MiB, f tape buf >= 30.5 MiB.

## Scaling

- points: 3; log-log slope of incremental RSS vs p: 1.7106762868920171
- vs m*p: coef 8.029964190476191 (x m*p*8 B), R^2 0.9999999923176717
- vs p^2: coef 32.119856761904764 (x p*p*8 B), R^2 0.9999999923176717
- n=4p makes m*p = 4*p^2 exactly collinear; mp and p2 fits are equivalent here

## Caveats (read before folding in)

- Installed `_core.abi3.so` is stripped: massif frames inside Rust are bare addresses.
  Buffers above are named by live block size + stack shape matched to the src/ inventory
  (src/problem.rs Problem.x, src/tape.rs Bound buffers, src/solvers/core.rs Jacobian js,
  src/linalg.rs gram/clones), not by symbol. m*p-sized Rust blocks therefore lump
  Problem.x columns, the solver Jacobian and any factorization clone of them.
- Massif peak is within its default 1% peak-inaccuracy; RSS peak (VmHWM) is exact.
- Incremental heap = massif peak - idle (imports-only) heap; RSS incremental uses
  VmHWM(peak) - VmRSS(idle). The two differ by non-heap RSS and allocator retention.
- Single seed (the pilot seed 20261216+p per p); n=4p only, so m*p and p^2 scaling
  cannot be separated (collinear). Full-LM route confirmed: model.linear == [] (no VarPro).
