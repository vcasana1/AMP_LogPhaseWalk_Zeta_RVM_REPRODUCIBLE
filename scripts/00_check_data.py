#!/usr/bin/env python3
"""Check binary data files and write a reproducibility manifest."""

from __future__ import annotations

import datetime as dt
import platform
import sys

import numpy as np

from amp_repro_config import DEFAULT_RVM_FILE, DEFAULT_ZERO_FILE, TXT_DIR, ensure_directories
from amp_repro_utils import load_double_bin, sha256_file


def main() -> None:
    ensure_directories()
    zero_file = DEFAULT_ZERO_FILE
    rvm_file = DEFAULT_RVM_FILE
    gamma = load_double_bin(zero_file)
    rvm = load_double_bin(rvm_file)
    paired = min(gamma.size, rvm.size)

    lines = [
        "AMP reproducibility manifest",
        f"Generated UTC: {dt.datetime.now(dt.UTC).isoformat()}",
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        "",
        f"Zero file: {zero_file}",
        f"Zero file bytes: {zero_file.stat().st_size}",
        f"Zero file SHA256: {sha256_file(zero_file)}",
        f"Zero entries: {gamma.size}",
        f"First zero ordinate: {gamma[0]:.16g}",
        f"Last zero ordinate: {gamma[-1]:.16g}",
        "",
        f"RVM file: {rvm_file}",
        f"RVM file bytes: {rvm_file.stat().st_size}",
        f"RVM file SHA256: {sha256_file(rvm_file)}",
        f"RVM entries: {rvm.size}",
        f"First RVM ordinate: {rvm[0]:.16g}",
        f"Last RVM ordinate: {rvm[-1]:.16g}",
        "",
        f"Paired entries used by default: {paired}",
        f"Active residual count: {max(paired - 2, 0)}",
        "Default policy: use all paired entries; no 2,000,000 truncation.",
    ]
    output = TXT_DIR / "manifest.txt"
    output.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Manifest written to {output}")


if __name__ == "__main__":
    main()

