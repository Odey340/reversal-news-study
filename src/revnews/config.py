"""Paths and the fixed parameters from PREREGISTRATION.md."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

WARMUP = "2004-01-01"
DEV_START, DEV_END = "2007-01-01", "2020-12-31"
HOLD_START, HOLD_END = "2021-01-01", "2025-12-31"
FORMATION, HOLDING, N_Q, MIN_NAMES, MIN_PRICE = 5, 5, 5, 10, 5.0
COSTS_BPS = (5, 10, 20)
