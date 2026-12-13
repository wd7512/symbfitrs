"""Opt-in download and conversion of the Hansen (1999) investment panel.

Run with ``uv run python -m bench.fetch_pstr``. The source archive
(joe_99m.zip from Hansen's Wisconsin replication page) is SHA-256-pinned
and verified fail-closed; only its plain-text ``invest.txt`` member
(565 firms x 15 years, columns inva/vala/cfa/debta) is converted to a
prepared CSV. The archive states no data licence (see bench/PSTR.md):
the fetcher downloads to the caller's machine and this repository
redistributes nothing. No estimated parameters are imported.
"""

from __future__ import annotations

import hashlib
import io
import time
import urllib.error
import urllib.request
import zipfile
from http.client import IncompleteRead
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data" / "external" / "pstr_investment"
URL = "https://users.ssc.wisc.edu/~behansen/progs/joe_99m.zip"
SHA256 = "95e5808a2f4c04cb6f020ff2c53da8f6cf7247f52a8aec369342761142e8bf0a"
MEMBER = "invest.txt"
YEARS = list(range(1973, 1988))
COLUMNS = ("inva", "vala", "cfa", "debta")


def parse_invest(text: str) -> np.ndarray:
    """Parse the 4-column plain-text member into a (rows, 4) float array."""
    rows = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(f"invest.txt line {lineno}: expected 4 columns, got {len(parts)}")
        try:
            rows.append([float(v) for v in parts])
        except ValueError as exc:
            raise ValueError(f"invest.txt line {lineno}: non-numeric value") from exc
    data = np.array(rows, dtype=float)
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError("invest.txt must parse to a finite 2-D array")
    return data


def prepared_csv(data: np.ndarray) -> bytes:
    """Canonical prepared panel CSV (firm-major, 1973-1987) for one matrix."""
    if len(data) % len(YEARS):
        raise ValueError(f"row count {len(data)} is not a multiple of {len(YEARS)} years")
    out = io.StringIO()
    out.write("firm_id,year,inva,vala,debta,cfa\n")
    for firm, start in enumerate(range(0, len(data), len(YEARS))):
        for t, row in enumerate(data[start : start + len(YEARS)]):
            inva, vala, cfa, debta = row
            out.write(f"{firm},{YEARS[t]},{inva:.8f},{vala:.8f},{debta:.8f},{cfa:.8f}\n")
    return out.getvalue().encode()


def download() -> bytes:
    """Retry transient transport errors only. Integrity failures are final."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL, timeout=60) as response:
                return response.read()
        except (OSError, IncompleteRead) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (
                408,
                429,
                500,
                502,
                503,
                504,
            ):
                raise
            if attempt == 2:
                raise RuntimeError("PSTR input unavailable after three attempts") from exc
            time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def main() -> None:
    cached = ROOT / "src" / "joe_99m.zip"
    raw = cached.read_bytes() if cached.exists() else b""
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raw = download()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError("joe_99m.zip: SHA-256 mismatch against the pinned source digest")
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if MEMBER not in archive.namelist():
            raise ValueError(f"{MEMBER} missing from the pinned archive")
        text = archive.read(MEMBER).decode()
    data = parse_invest(text)
    prepared = prepared_csv(data)
    target = ROOT / "panel.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(prepared)
    digest = hashlib.sha256(prepared).hexdigest()
    print(f"{target}: {len(data)} rows ({len(data) // len(YEARS)} firms x {len(YEARS)} years)")
    print(f"Prepared SHA-256: {digest}")


if __name__ == "__main__":
    main()
