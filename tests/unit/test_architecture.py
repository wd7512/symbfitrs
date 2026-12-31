"""Enforce the production tree and package boundaries from the v0.2.0 plan."""

import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOP_LEVEL = {
    ".github",
    ".gitignore",
    ".python-version",
    "AGENTS.md",
    "CITATION.cff",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "Cargo.lock",
    "Cargo.toml",
    "LICENSE",
    "LICENSE-fdlibm",
    "README.md",
    "build.rs",
    "pyproject.toml",
    "rust-toolchain.toml",
    "uv.lock",
    "src",
    "python",
    "bench",
    "tests",
    "docs",
    "examples",
}
BUDGETS = {
    "src/lib.rs": 40,
    # #427: the dense solve's large allocations, checked first.
    "src/room.rs": 37,
    # +4 (#368): limits for fits whose parts cancel.
    # +2: where Jacobian tails that underflow are zeroed.
    # +2: the columns from which gemm forms JᵀJ, and its row blocks.
    "src/constants.rs": 38,
    # +11 (owner-approved, #275): Euclidean mod(x, period) with exact remainder checks.
    "src/special.rs": 81,
    # -74 (#330): the checks after a fit moved to finish.rs.
    # +3: large sparse models take their own solve.
    "src/fit.rs": 52,
    # +34 with fit.rs (owner-approved, #330): what is checked after a fit, jumps included.
    # +2 (owner-approved, #351): then look for the place of a jump.
    # +41 (owner-approved, #331): a parameter that changes no prediction.
    # +5 (coordinator-approved, #331): fits without a bend skip the bend retry.
    # +4 (#368): a reset shared with the check of parts.
    "src/finish.rs": 173,
    # The loss check for models solved in parts (#368).
    "src/parts.rs": 88,
    # Moving an unused abs, max, min or where back into the data (#331).
    "src/bends.rs": 187,
    # The search for the place of a jump (owner-approved, #351).
    "src/jumps.rs": 216,
    # +7 (owner-approved, #276): physical/optimised start and bound mapping helpers.
    # +5 (owner-approved, #183): the accepted-iterate trace rows recorded in Tracker::record.
    "src/tracker.rs": 164,
    # +19 (owner-approved, #276): this feature's own production lines (transforms argument).
    # +9 (owner-approved, #270): this feature's own production lines.
    # +13 (owner-approved, #269): this feature's own production lines.
    # +4 (owner-approved, #271): the step_limit argument.
    # +33 (owner-approved, #183): multi-start RawData/RawOptions and the trace binding.
    "src/python.rs": 298,
    # +49 (owner-approved, #276): Transform maths and the transformed residual/Jacobian path.
    # +37 (owner-approved, #351): the arguments of steps, and rows with one parameter set per data point.
    # +33 (coordinator-approved): the split tape, so derivatives reuse the values.
    # +20: zeroing Jacobian tails that underflow.
    # +6: a vector maximum that stops early: about 3% on AMD at 140-320 parameters.
    "src/problem.rs": 397,
    # +4 (owner-approved, #271): step_limit validation and plumbing.
    # +102 (owner-approved, #183): multi-start starts, StartCtx and per-start budgets.
    # +2 (owner-approved, #294): transforms only when present; transformed starts checked first.
    # +9 (coordinator-approved): fit_queue, which loads each job's data when it starts.
    # +1: the estimators report an allocation that fails too (#427).
    "src/driver.rs": 410,
    # +2 (#350): Jacobi works on the few rows of a pivoted QR that count.
    # +23 (#291): routes large fits to the kernels in blocked.rs.
    # +7: large normal equations are factorised by blocks.
    # +8: the basis and its QR are asked for before they are made, the QR out of line (#427).
    "src/linalg.rs": 382,
    # +31: the blocked Cholesky.
    # +10: the large J'J is formed only on and above its diagonal blocks.
    # +6: JᵀJ in row blocks, so gemm holds no second Jacobian.
    # +6: large copies are asked for before they are made (#427).
    "src/blocked.rs": 192,
    # +11 (coordinator-approved): the split tape, so derivatives reuse the values.
    # +55: a sine and cosine of one column share a pass.
    # +20: a big tape is checked without reserving its buffer; the width pass is its own function.
    "src/tape.rs": 466,
    # Sine and cosine in blocks.
    "src/trig.rs": 73,
    "src/solvers/mod.rs": 71,
    "src/solvers/full.rs": 106,
    # +7 (owner-approved, #269): the work-limit checks, keeping dev's Damping helpers.
    # +3 (owner-approved, #276): the transforms option.
    # +18 (owner-approved, #271, over dev's 230): the step cap and its stall/ftol guards,
    # run inside the bounded loop so the default unbounded loop is unchanged (the CI timing
    # gate failed every version that added a capped loop copy or runtime checks to it).
    # +5: a converged fit stops before a trial that predicts nothing.
    "src/solvers/core.rs": 259,
    # The sparse solve: terms evaluated where not zero, envelope Cholesky, LM.
    "src/sparse/eval.rs": 104,
    "src/sparse/mod.rs": 328,
    "src/sparse/model.rs": 195,
    "src/sparse/skyline.rs": 72,
    # +1: the basis of a rank-deficient Φ, asked for first (#427).
    "src/solvers/varpro.rs": 268,
    # +28: subspace iteration ahead of the SVD for the spectral start estimate.
    # +5: short runs try subspace iteration only when the data is smooth.
    "src/spectral.rs": 373,
    "src/shape_start.rs": 570,
    "src/tanh_init.rs": 267,
    # +18 (owner-approved, #275): mod(x, period) parser, tape op, derivatives and separability.
    # +3 (coordinator-approved): the split tape, so derivatives reuse the values.
    # +47 (#374): spotting the parameters that the linear ones absorb.
    # +104: a model's additive terms, for the sparse solve, and whether they can be zero.
    "src/expr.rs": 922,
    # +22 (coordinator-approved): a fixed multiply-rotate hasher for the expression memo tables,
    # replacing SipHash, which was 40% of compile time. Its own file keeps expr.rs at its budget.
    "src/hash.rs": 22,
    # +19 (owner-approved, #273): output-bounds check and its public docstring live in
    # Python at the simplicity reviewer's direction; 248 on dev after #279's docstrings.
    # +5 (owner-approved, #277): this feature's own production lines.
    # +14 (owner-approved, #276): this feature's own production lines.
    # +10 (owner-approved, #270): this feature's own production lines.
    # +11 (owner-approved, #270): _result fills FitResult.__dict__ directly (~0.5 µs/fit faster).
    # +23 (owner-approved, #269): +12 own lines, +11 from docstrings merged with #270.
    # +2 (owner-approved, perf): fit_many skips bounds work for unbounded jobs (~340 ns/job).
    # +8 (owner-approved, #271): this feature's own production lines, including the
    # step_limit docstring clarification (+2) that the cap limits LM steps only.
    # +3 (owner-approved, #275): mod(x, period) in the compile docstring.
    # +51 (owner-approved, #183): multi-start p0, the trace/start accessors and their docs.
    "python/symbfitrs/__init__.py": 402,
    "python/symbfitrs/diagnose.py": 155,
    "python/symbfitrs/profile.py": 60,
}
EXCLUDED = ("bench/", "tests/", "docs/", "examples/", ".github/")


def output(*command: str) -> str:
    return subprocess.check_output(command, cwd=ROOT, text=True, timeout=120)


def test_tracked_layout():
    tracked = set(output("git", "ls-files", "-z").strip("\0").split("\0"))
    unexpected = {path.split("/")[0] for path in tracked} - TOP_LEVEL
    assert not unexpected, f"Disallowed top-level entries: {sorted(unexpected)}"
    unexpected = {path for path in tracked if path.startswith("src/")} - BUDGETS.keys()
    assert not unexpected, f"Disallowed src/ entries: {sorted(unexpected)}"
    package = {p for p in tracked if p.startswith("python/symbfitrs/") and p.endswith(".py")}
    unexpected = package - BUDGETS.keys()
    assert not unexpected, f"Unbudgeted package modules: {sorted(unexpected)}"


def test_production_line_budgets():
    over_budget = []
    for path, budget in BUDGETS.items():
        code = (ROOT / path).read_text(encoding="utf-8").splitlines()
        if path.endswith(".rs") and "#[cfg(test)]" in code:
            code = code[: code.index("#[cfg(test)]")]
        comment = "//" if path.endswith(".rs") else "#"
        lines = sum(bool(line.strip()) and not line.lstrip().startswith(comment) for line in code)
        if lines > budget:
            over_budget.append(f"{path}: {lines} production lines, budget {budget}")
    assert not over_budget, "\n".join(over_budget)


def test_root_cargo_dependencies():
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    assert manifest["features"]["default"] == []
    dependencies = manifest["dependencies"]
    unexpected = dependencies.keys() - {"nalgebra", "libm", "pyo3"}
    assert not unexpected, f"Disallowed root dependencies: {sorted(unexpected)}"
    assert dependencies["pyo3"]["optional"]
    assert manifest["features"]["python"] == ["dep:pyo3"]
    for key in ("build-dependencies", "dev-dependencies", "target", "workspace"):
        assert key not in manifest, f"Disallowed root Cargo.toml section: {key}"
    assert "build" not in manifest["package"], "Root manifest specifies a build script"


def test_cargo_package_contents():
    files = output("cargo", "package", "--list", "--allow-dirty").splitlines()
    unexpected = [path for path in files if path.startswith(EXCLUDED)]
    assert not unexpected, f"Development files in Cargo package: {unexpected}"
    assert {"Cargo.toml", "LICENSE", "LICENSE-fdlibm", "src/lib.rs"} <= set(files)
