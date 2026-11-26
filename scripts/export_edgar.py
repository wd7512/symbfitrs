"""Export the EDGAR (Stringer et al. 2019) orientation-tuning cells to a compact .npz.

Runs inside the edgar-deepseek environment so cell selection, response normalisation and the
fit trials are exactly edgar's own (`edgar_study.datasets.prepare`, protocol
strict-holdout-v1). The recording's SHA-256 is verified by edgar's loader before unpickling.

    uv run --project ~/Repos/edgar-deepseek python -I scripts/export_edgar.py \
        --dataset ~/Repos/edgar-deepseek/data/gratings_drifting_GT1_2019_04_12_1.npy \
        --out data/external/edgar/tuning.npz
"""

import argparse
from pathlib import Path

import numpy as np
from edgar_study.datasets import load_dataset, prepare


def extract_stimulus_related_response(data, n_pcs=0):
    # upstream utils.extract_stimulus_related_response with n_pcs=0 and defaults: sresp unchanged
    assert n_pcs == 0
    return np.asarray(data["sresp"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="strict-holdout-v1")
    args = ap.parse_args()
    response, angles, sha = load_dataset(args.dataset, extract_stimulus_related_response)
    x, y, groups, idx = prepare(response, angles, args.protocol)
    split = np.full(len(idx["eligible_cell_ids"]), "", dtype=object)
    for name, rows in groups.items():
        split[rows] = name
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        x=np.asarray(x, np.float64),
        y=np.asarray(y, np.float64),
        cell_ids=idx["eligible_cell_ids"],
        split=split.astype(str),
        fit_cols=idx["fit_trial_columns"],
        sha256=sha,
        protocol=args.protocol,
    )
    print(f"{len(split)} cells x {x.shape[1]} trials -> {args.out}")


if __name__ == "__main__":
    main()
