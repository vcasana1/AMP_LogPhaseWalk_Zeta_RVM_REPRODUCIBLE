#!/usr/bin/env python3
"""Configuration for the AMP reproducibility pipeline."""

from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SCRIPTS_DIR = ROOT / "scripts"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
PAPER_SNAPSHOT_DIR = ROOT / "paper_snapshot"
ARCHIVE_DIR = ROOT / "archive"

TXT_DIR = RESULTS_DIR / "txt"
CSV_DIR = RESULTS_DIR / "csv"
MAT_DIR = RESULTS_DIR / "mat"
NPZ_DIR = RESULTS_DIR / "npz"

DEFAULT_ZERO_FILE = Path(os.environ.get(
    "AMP_ZERO_FILE",
    "/Users/vcasana/Documents/SN_CN/8_BINS/zeross.bin",
))
DEFAULT_RVM_FILE = Path(os.environ.get(
    "AMP_RVM_FILE",
    "/Users/vcasana/Documents/SN_CN/8_BINS/zLamb.bin",
))

SEED = int(os.environ.get("AMP_SEED", "20260626"))
FAST = os.environ.get("AMP_FAST", "0") == "1"

if FAST:
    NULL_DRAWS = int(os.environ.get("AMP_NULL_DRAWS", "20"))
    MAX_PLOT_POINTS = int(os.environ.get("AMP_MAX_PLOT_POINTS", "6000"))
else:
    NULL_DRAWS = int(os.environ.get("AMP_NULL_DRAWS", "100"))
    MAX_PLOT_POINTS = int(os.environ.get("AMP_MAX_PLOT_POINTS", "16000"))

WINDOW_LIST = [100, 250, 500, 1000, 2000, 5000, 10000, 25000, 50000]
ORDER_BLOCK_SIZE = 5000
CLOCK_SMOOTH_WINDOW = 10001


def ensure_directories() -> None:
    for directory in [
        DATA_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        PAPER_SNAPSHOT_DIR,
        ARCHIVE_DIR,
        TXT_DIR,
        CSV_DIR,
        MAT_DIR,
        NPZ_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

