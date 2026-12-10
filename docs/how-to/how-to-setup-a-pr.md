# How to Set Up a PR

1. Branch off the target branch (`dev-3-0` until 0.3.0 is released) in a clean worktree.
   Keep one idea per PR.
2. Run `uv run gate` and `uv run check` locally. Every static, layout and test check must
   exit 0.
3. Put one gate-mode line in the PR description: `Gate: feature` (default), `Gate: speed`,
   `Gate: accuracy` or `Gate: simplify`. Add `Perf: yes` to time a change whose compiled
   build would otherwise be byte-identical to the base. What each mode accepts is in
   [`CONTRIBUTING.md`](../../CONTRIBUTING.md).
4. Open the PR. Gate v2 runs the short stage (STC) on every push, then the full panel (LTC)
   once STC passes, each on a standard GitHub runner with base and candidate side by side.
   Speed mode's LTC stage runs on three runners and pools them.
5. Read the gate's summary on the PR: S (the solved count) for both builds, any lost case,
   and the timing test's M with its interval. A failed test is final: change the idea, do
   not re-run.

Every threshold lives in `bench/gate/policy.toml`. The values are final (owner sign-off,
[`docs/plans/DECISIONS_0_3_0.md`](../plans/DECISIONS_0_3_0.md) §6.5): changing one needs a
new calibration and the owner's approval. Why each value is what it is:
[`docs/calibration/gate-v2.md`](../calibration/gate-v2.md) and
[`docs/plans/GATE_V2_VALIDATION.md`](../plans/GATE_V2_VALIDATION.md). The 0.2.x Tier gate's
calibration is kept for history in
[`docs/calibration/tier-gate-0-2.md`](../calibration/tier-gate-0-2.md).
