"""R8: are the structured-row wins real recoveries or best-found artefacts?

Hypothesis: under known-parameter references the structured p 9–32 strict success (45%) rises
above 70% and the status holds. This splits the map's structured row by the reference type
each suite is already scored against in the release sweep: a known zero loss (noise-free
synthetic) or the best loss found by any solver (measured data). Parameter recovery, the other
half of R8, needs the recovery reports of PR #236 and is not measured here.

    uv run python -m bench.competitive.experiments.r8_reference_types [--out DIR]
"""

from __future__ import annotations

from bench.competitive.experiments.r9_domains import report

EMPIRICAL = ["stringer2019_gratings", "xps_spectra", "soil_retention", "impedance", "ecoli_growth"]
REFERENCES = {
    "known": (
        "Known zero (synthetic coupled tanh and shapes)",
        [
            {"suite": "synthetic_scale", "models": ["coupled_tanh"]},
            {"suite": "synthetic_scale", "dataset": "shapes"},
        ],
    ),
    "best_found": ("Best found (measured data)", [{"suite": s} for s in EMPIRICAL]),
}


def main(argv: list[str] | None = None) -> int:
    return report(argv, "R8", "by reference type", "Structured row, reference type", REFERENCES)


if __name__ == "__main__":
    raise SystemExit(main())
