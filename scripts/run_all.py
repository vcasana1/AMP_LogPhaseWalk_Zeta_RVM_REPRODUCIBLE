#!/usr/bin/env python3
"""Run the AMP reproducibility pipeline."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


STEPS = [
    "00_check_data.py",
    "01_core_all_zero_audit.py",
    "02_null_tests.py",
    "03_rayleigh_erlang_component_audit.py",
    "04_odlyzko_gue_controls.py",
    "05_all_zero_noise_null_figure.py",
]


def main() -> None:
    for step in STEPS:
        print(f"\n=== Running {step} ===", flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / step)], check=True)
    print("\nPipeline completed.")


if __name__ == "__main__":
    main()
