"""Opt-in download and conversion of the version-1 measured growth workbooks.

Run with uv run --with openpyxl==3.1.5 python -m bench.fetch_ecoli.
No fitted growth parameters are imported. The original workbooks are checksum-pinned.
"""

from __future__ import annotations

import hashlib
import io
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / "external" / "ecoli_growth"
SOURCES = (
    (53453711, "d81c738fdf7885195203de9b8b28bc221cf81992dffe1288c42b81aa6876d921"),
    (53453714, "ea786d6bd4dda4edb34ba66abeb08c265c69139e596711966c344f5fb5be33a3"),
    (53453717, "48d262491f3842b4ce3733232ce5314d52e0b8f151ffd2f0b3732cb99ea0b992"),
    (53453720, "7e24eea2188306d1d40d0fc6279fae0f18f512b226dacee153d8a5e068eb97d6"),
    (53453723, "19bfba23dff5f57b029e2668f6fd93dd0a62fae1ebde33eb0b4d8b199d8cb4c6"),
    (53453726, "f23718872628186658c08662466b842886022c4845c16d88411912ca28b27d0c"),
    (53453729, "411245c11cb282cb1b66f9a0f1da896c77a2b4a8614597ac8132aca3e4908781"),
)
MEDIUM = (53453759, "e3d82236c0f9a65cff55bebf1d5478b15a0972111422c32a3395deb5c5509cdd")


def workbook(source):
    file_id, digest = source
    url = f"https://ndownloader.figshare.com/files/{file_id}"
    with urllib.request.urlopen(url, timeout=120) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Figshare file {file_id}: SHA-256 mismatch")
    return pd.read_excel(io.BytesIO(raw), engine="openpyxl")


def build_archive(meta_frame, frames):
    """Convert metadata and per-round growth frames to the loader's archive arrays."""
    meta = meta_frame[["Label", "Assay ID", "Condition ID"]].dropna()
    if meta["Label"].duplicated().any():
        raise ValueError("Duplicate metadata curve labels")
    meta = meta.set_index("Label")
    labels, conditions, rounds, times, od, offsets = [], [], [], [], [], [0]
    seen = set()
    for round_index, frame in enumerate(frames, 1):
        if "Time (h)" not in frame.columns:
            raise ValueError(f"Round {round_index} workbook has no 'Time (h)' column")
        x = pd.to_numeric(frame["Time (h)"], errors="coerce").to_numpy(float)
        for label in frame.columns:
            if not re.fullmatch(r"Curve\d+", str(label)):
                continue
            if label not in meta.index or label in seen:
                raise ValueError(f"Unknown or duplicate curve {label}")
            info = meta.loc[label]
            round_id = f"Round{round_index:02d}"
            if not str(info["Assay ID"]).startswith(round_id + "_"):
                raise ValueError(f"Curve {label} assigned to wrong round")
            seen.add(label)
            y = pd.to_numeric(frame[label], errors="coerce").to_numpy(float)
            keep = np.isfinite(x) & np.isfinite(y)
            labels.append(label)
            conditions.append(str(info["Condition ID"]))
            rounds.append(round_id)
            times.extend(x[keep])
            od.extend(y[keep])
            offsets.append(len(times))
    if not labels:
        raise ValueError("No measured curve columns")
    archive = {
        "labels": np.asarray(labels, dtype=str),
        "conditions": np.asarray(conditions, dtype=str),
        "rounds": np.asarray(rounds, dtype=str),
        "times": np.asarray(times, dtype=float),
        "od": np.asarray(od, dtype=float),
        "offsets": np.asarray(offsets, dtype=np.int64),
    }
    return archive, len(set(meta.index) - seen)


def main():
    meta = workbook(MEDIUM)
    frames = [workbook(source) for source in SOURCES]
    archive, unmatched = build_archive(meta, frames)
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "growth.npz"
    np.savez_compressed(path, **archive)
    print(
        f"{path}: {len(archive['labels'])} raw curve labels, "
        f"{len(archive['times'])} finite measured points"
    )
    print(f"Metadata labels not present in growth sheets: {unmatched}")
    print(f"Prepared SHA-256: {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
