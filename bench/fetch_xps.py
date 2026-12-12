"""Opt-in download and conversion of the Longo et al. HAXPES source files.

Run with ``uv run python -m bench.fetch_xps``. Each Zenodo CSV is
SHA-256-pinned and verified before parsing. A source file concatenates
region scans as blocks of four preamble lines (index, sample, region,
replicate) followed by ``energy,intensity`` rows; each block becomes one
prepared spectrum. Only narrow core-level regions are kept (see
bench/XPS.md); surveys and Auger (KLL) blocks are excluded by design.
No fitted parameters from any source are imported.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "external" / "xps_spectra"
RECORD = "10003052"
SOURCE_DOI = "10.5281/zenodo.10003052"
LICENSE = "CC-BY-4.0"  # Zenodo rights metadata for record 10003052 (dataset licence)

CORE_REGIONS = {"Al1s", "Si1s", "Al2p", "Si2p", "O1s", "Ni2p", "Ni2p3"}

SOURCES = (
    (
        "5A_AlKLL_SiKLL_HAXPES.csv",
        "ae77409ffff001a6e3062dfd358ee10a56ddd93ba470214d42979a3ddc8231f3",
    ),
    ("5A_HAXPES_details.csv", "75a58dd5c74675087c147748d80e2509319fe99c844b1051eeb9fd956c0a19e0"),
    ("Al2O3_Al1s.csv", "d091e4102cfb4196c4a4e0e39ef78d1d73912cad0af8f92ee97ac1d01488a0f3"),
    ("Al2O3_AlKLL_HAXPES.csv", "d8df681bd2a03e81c0fe11775c4bad777934f12efc0b13790133d8354f67d897"),
    ("Al2O3_HAXPES.csv", "78d6923288128981e4b6f2d3fc2435d188ee8473f63e1a5d3c73704d0f333a3e"),
    ("Ni1@Al2O3_Al1s.csv", "e43506ee53eed7b298b7113a9ae7e0f07a412756226c6d282947e9b1719356f6"),
    (
        "Ni1@Al2O3_AlKLL_HAXPES.csv",
        "749158b4e70fc8a42579dc8ba63028379b2e6282be1d1f0eace45a9da2700dd6",
    ),
    ("Ni1@Al2O3_HAXPES.csv", "53545ac20d295e17cd1976c5ea04679ffbbb59b351329de863406ee38370fbd9"),
    ("Ni1@SiO2_Si1s.csv", "e83e9ba1eaf633ca8575f7d0e09f19485d4a3b36a96ad94de487a18c8c6a4151"),
    (
        "Ni1@SiO2_SiKLL_HAXPES.csv",
        "5c542f71569167c9c985b3dddfe02738c9f792ceda68a8c710cdb19de3413a86",
    ),
    ("Ni1@SiO2_haxpes.csv", "093a420d6d4a7ea25ebd4cb263da583c9992c87e207db0c411168b849b0cc17e"),
    ("Ni2@Al2O3_Al1s.csv", "eff8a460f9777d6c20ebd73fe432f9786c3ee356174f39921327a492320db6c7"),
    (
        "Ni2@Al2O3_AlKLL_HAXPES.csv",
        "8bab0d0a6d069bd96caf47fe87c8835aa2c412320fd994d070ea105cc482d627",
    ),
    ("Ni2@Al2O3_HAXPES.csv", "6ed0947da4b63a679890b5d0fb9d7e66809677adf852253dd6e24e5905c14f85"),
    ("Ni2@SiO2_Si1s.csv", "4f59cb7f61c1f6a6048c9a7bed49aa4a910229b70899bfb7a5331a5c6427859b"),
    (
        "Ni2@SiO2_SiKLL_HAXPES.csv",
        "a287bd2e8005e5f57aa8d4ad34413da025f59ba61fc08fef863589a821e94e23",
    ),
    ("Ni2@SiO2_haxpes.csv", "76bda0ae37f5756fab209a82246970fde5845f23202ceb7a51c5c31288254e9f"),
    (
        "Ni2@al2o3_HAXPES_survey.csv",
        "ee8f700997baa38522f40d227abb7fb0f878c5635a3108164babd2261b908b7a",
    ),
    (
        "Ni2@al2o3_XPS_survey.csv",
        "7fac42788c62d74daa4709ccd5c977e35e3dd1d7054d6d65d16063e2ea822ab0",
    ),
    ("Ni3@Al2O3_Al1s.csv", "ba87450a0fc47cf73adcda86270f32c2be41b269fe0907ea3b5de9c97f322fea"),
    (
        "Ni3@Al2O3_AlKLL_HAXPES.csv",
        "0352b96a935a98820c27409683469c0d1349c809a96c090ac5671189944e9665",
    ),
    ("Ni3@Al2O3_HAXPES.csv", "9a185ded7df511abf71c3a4dd6b2d00357e663b868022f6ee79c6031dc12bcc5"),
    ("Ni3@SiO2_Si1s.csv", "9025addaedd96d44b2efdd7500f4b3cc6d77fc5d636cb37508484404861da382"),
    (
        "Ni3@SiO2_SiKLL_HAXPES.csv",
        "4605e41948eda7072a4dc718b5791880cc58cf8dbe1ad7278d68bf7c4f47f4de",
    ),
    ("Ni3@SiO2_haxpes.csv", "57da7459fb23385771a3ebd4b2b8c4e2e25caa0601815b782b318b6fbc7e0f9d"),
    ("Ni5A_AlKLL_HAXPES.csv", "9075ede7f3fb75d41735ae4e49200b8bc146e14bc7f07e66a69f7fbba1324fb6"),
    ("Ni5A_HAXPES.csv", "05552b6c59041570e9eb0ada63aa3fc2f8948ae262bdb30bcb714ced6caa2cca"),
    ("Ni5A_SiKLL_HAXPES.csv", "cc8c037dffb26da1fc2cb30c7e03149454b678a6269cd5f554278e692c1c0a70"),
    (
        "Nisilicaalumina_Al1s_Si1s.csv",
        "983b9355fadac46f66661e5c093dac6e5a59935b20aa4a8da0d953fba625d62c",
    ),
    (
        "Nisilicaalumina_SiKLL_AlKLL_HAXPES.csv",
        "6933a1bd32e2c85a3cfcc510c18e34ed5506a7ed3181a9f67033ce90c1fdeef1",
    ),
    (
        "Nisilicaalumina_haxpes.csv",
        "7c884bb529303d3e3ea0b66082284fd23f50ba80661c43a6db7a77289dab4f5a",
    ),
    ("SiO2_Si1s.csv", "8c417abebbb8b82ebbfb64ea2851c890042e73cc10748da6f684469922949422"),
    ("SiO2_SiKLL_HAXPES.csv", "f7525d8b60be7853bee2add54b51f7a777a5b11e7546175cb67c77d9f91e2174"),
    ("SiO2_haxpes.csv", "5125943a8199087fe21830bc964b0208ffd8ae5a8d5ef0282a5bd4d78860d9fb"),
)


def download(name: str, digest: str) -> bytes:
    """Fetch one source file (or reuse a verified cache) and check its pin."""
    cached = ROOT / "src" / name
    if cached.exists() and hashlib.sha256(cached.read_bytes()).hexdigest() == digest:
        return cached.read_bytes()
    url = f"https://zenodo.org/api/records/{RECORD}/files/{urllib.parse.quote(name)}/content"
    with urllib.request.urlopen(url, timeout=120) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{name}: SHA-256 mismatch against the pinned source digest")
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(raw)
    return raw


def parse_blocks(text: str) -> list[dict]:
    """Split concatenated source text into region blocks (pure, testable)."""
    lines = text.splitlines()
    blocks: list[dict] = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        if i + 3 >= len(lines):
            raise ValueError(f"truncated block preamble at line {i}: {lines[i:]!r}")
        index, sample, region, replicate = (ln.strip() for ln in lines[i : i + 4])
        i += 4
        energy, intensity = [], []
        while i < len(lines) and lines[i].strip():
            parts = lines[i].split(",")
            if len(parts) != 2:
                raise ValueError(f"malformed data row at line {i}: {lines[i]!r}")
            try:
                e_val, i_val = float(parts[0]), float(parts[1])
            except ValueError as exc:
                raise ValueError(f"non-numeric data row at line {i}: {lines[i]!r}") from exc
            energy.append(e_val)
            intensity.append(i_val)
            i += 1
        if not energy:
            raise ValueError(f"block {sample!r}/{region!r} has no data rows")
        blocks.append(
            {
                "index": index,
                "sample": sample,
                "region": region,
                "replicate": replicate,
                "energy_ev": energy,
                "intensity": intensity,
            }
        )
    if not blocks:
        raise ValueError("source text contains no blocks")
    return blocks


def prepared_csv(block: dict) -> bytes:
    """Canonical prepared CSV bytes (energy ascending) for one block."""
    order = sorted(range(len(block["energy_ev"])), key=lambda j: block["energy_ev"][j])
    out = io.StringIO()
    out.write("energy_ev,intensity\n")
    for j in order:
        # repr() is the shortest string that round-trips the float exactly:
        # prepared values are bit-identical to parsed source values at any
        # source precision (the Zenodo files carry 4 decimals).
        out.write(f"{block['energy_ev'][j]!r},{block['intensity'][j]!r}\n")
    return out.getvalue().encode()


def main() -> None:
    spectra = []
    total_points = 0
    for name, digest in SOURCES:
        raw = download(name, digest)
        for block in parse_blocks(raw.decode()):
            if block["region"] not in CORE_REGIONS:
                continue
            stem = name.removesuffix(".csv")
            sid = f"{stem}__{block['region']}"
            if any(s["id"] == sid for s in spectra):
                raise ValueError(f"duplicate prepared spectrum ID {sid} from {name}")
            data = prepared_csv(block)
            (ROOT / f"{sid}.csv").parent.mkdir(parents=True, exist_ok=True)
            (ROOT / f"{sid}.csv").write_bytes(data)
            spectra.append(
                {
                    "id": sid,
                    "file": f"{sid}.csv",
                    "source_member": f"{name}#{block['sample']}/{block['region']}",
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
            total_points += len(block["energy_ev"])
    manifest = {
        "schema": 1,
        "source_doi": SOURCE_DOI,
        "license": LICENSE,
        "spectra": spectra,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{ROOT / 'manifest.json'}: {len(spectra)} prepared spectra, {total_points} points")


if __name__ == "__main__":
    main()
