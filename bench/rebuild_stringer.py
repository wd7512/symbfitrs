"""Rebuild the research fixture from Figshare file 15479246 supplied locally."""

import hashlib
import sys
from pathlib import Path

import numpy as np

STRINGER_SHA256 = "dbfbb9cd7764bd15feddf8c0d79a8e17a51d956a978c01f87e54b472b42e1b57"
ACTIVE_SHARE, CONCENTRATION = 0.4, 0.55  # cell eligibility, as in the EDGAR study


def verify_recording(rec: Path) -> None:
    sha = hashlib.sha256()
    with rec.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != STRINGER_SHA256:
        raise SystemExit(f"{rec}: checksum differs from the pinned figshare file")


def rebuild(rec: Path, out: Path) -> None:
    """Recreate the fixture from the original checksum-pinned local recording."""
    verify_recording(rec)
    d = np.load(rec, allow_pickle=True).item()
    resp, angles = np.asarray(d["sresp"]), np.asarray(d["istim"])
    active = resp > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        conc = np.abs((np.exp(2j * angles)[None, :] * resp).sum(1) / resp.sum(1))
    cells = np.flatnonzero((active.mean(1) > ACTIVE_SHARE) & (conc > CONCENTRATION))
    n = int(resp.shape[1] * ACTIVE_SHARE)
    trials = np.stack([np.flatnonzero(active[c])[:n] for c in cells])
    y = resp[cells[:, None], trials].astype(np.float64)
    y = 100 * y / np.linalg.norm(y, axis=1, keepdims=True)
    np.savez_compressed(out, x=angles[trials].astype(np.float64), y=y, cell_ids=cells)
    print(f"  {len(cells)} cells x {n} trials -> {out}")


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]), Path(sys.argv[2]))
