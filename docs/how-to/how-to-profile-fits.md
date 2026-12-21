# Profile where a fit spends its time

One command runs the gate's timed cases and prints a table per case family:

```sh
uv run python -m bench.prepare        # once: unpack the bundled data
uv run python -m bench.fetch_pstr     # once, optional: 16 more cases
uv run maturin develop --release --features python,split   # optional: adds the solve split
uv run --no-sync python -m bench.profile_fits        # one to two minutes
```

The solve split is compiled out of normal builds, including released wheels, because its timers
made every fit slower even when switched off. Without that build the two split columns are empty.

`--stage stc` takes the short gate subset, `--every 8` every eighth case, and `--json rows.json`
keeps the per-case rows. Like the gate, it passes each case's starts and weights as lists, so
`python` includes converting them: arrays are cheaper. Run it on a quiet machine, and compare two builds only on the same one.
It is a guide to where to look: only the [gate](../../CONTRIBUTING.md#what-the-gate-measures)
decides whether a change is faster.

For a single fit, ask for the same phases directly:

```python
model.fit(x, y, timing=True).timing     # bind, estimators, solve, python (ms)
model.fit(x, y, timing="split").timing  # also solve_model and solve_linalg, in a `split` build
```

`solve_model` is model and Jacobian evaluation. `solve_linalg` is factorisations, damped step
solves and the variable-projection Jacobian. What is left of `solve` is column scaling, copies and
bookkeeping. The split reads the clock inside the solver, which can lengthen a fit of a few
microseconds by about a third, so use `timing=True` for absolute times.
