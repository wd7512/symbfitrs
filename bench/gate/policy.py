"""Gate v2 thresholds, loaded from ``policy.toml`` next to this file."""

import tomllib
from pathlib import Path

POLICY = tomllib.loads(Path(__file__).with_name("policy.toml").read_text())
