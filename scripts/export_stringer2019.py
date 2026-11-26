"""Export the Stringer et al. (2019) drifting-gratings cells to a compact .npz.

Runs inside the edgar-deepseek environment so eligible cells, their trials and the response
normalisation are exactly edgar's (`edgar_study.datasets.prepare`); all trials are kept. The
recording's SHA-256 is verified by edgar's loader before unpickling.

    uv run --project ~/Repos/edgar-deepseek python -I scripts/export_stringer2019.py \
        --dataset ~/Repos/edgar-deepseek/data/gratings_drifting_GT1_2019_04_12_1.npy \
        --out data/external/stringer2019/gratings.npz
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
    args = ap.parse_args()
    response, angles, sha = load_dataset(args.dataset, extract_stimulus_related_response)
    x, y, _, idx = prepare(response, angles, "strict-holdout-v1")  # split unused
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        x=np.asarray(x, np.float64),
        y=np.asarray(y, np.float64),
        cell_ids=idx["eligible_cell_ids"],
        sha256=sha,
    )
    print(f"{len(idx['eligible_cell_ids'])} cells x {x.shape[1]} trials -> {args.out}")


if __name__ == "__main__":
    main()
