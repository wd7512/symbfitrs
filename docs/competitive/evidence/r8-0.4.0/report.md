# R8 by reference type (sweep-0.4.0, strict target)

| Structured row, reference type | p bin | Status | Least favourable competitor | Problems / cases | Success | Time ratio |
|---|---|---|---|---|---|---|
| Best found (measured data) | 1–8 | advantage | varpro crate | 218 / 386 | 88% vs 85% | 6.33× [5.97, 6.72] |
| Best found (measured data) | 9–32 | advantage | GSL LM (native) | 546 / 642 | 43% vs 36% | 2.00× [1.83, 2.21] |
| Best found (measured data) | 33–100 | parity | Ceres via pyceres | 7 / 14 | 0% vs 0% | – |
| Known zero (synthetic coupled tanh and shapes) | 1–8 | advantage | iminuit Migrad | 120 / 240 | 100% vs 95% | 57.78× [53.36, 62.72] |
| Known zero (synthetic coupled tanh and shapes) | 9–32 | advantage | GSL LM (native) | 10 / 20 | 100% vs 100% | 185.59× [181.97, 189.80] |
| Known zero (synthetic coupled tanh and shapes) | 33–100 | advantage | Optimistix LM | 20 / 40 | 100% vs 100% | 432.88× [362.77, 514.53] |
