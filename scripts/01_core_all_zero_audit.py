#!/usr/bin/env python3
"""Core all-zero computation for the AMP log-phase walk observable."""

from __future__ import annotations

import numpy as np

from amp_repro_config import (
    CSV_DIR,
    DEFAULT_RVM_FILE,
    DEFAULT_ZERO_FILE,
    FIGURES_DIR,
    MAT_DIR,
    MAX_PLOT_POINTS,
    NPZ_DIR,
    TXT_DIR,
    WINDOW_LIST,
    ensure_directories,
)
from amp_repro_utils import (
    METRIC_NAMES,
    complex_metrics,
    compute_objects,
    ks_rayleigh_gue_exponential,
    load_double_bin,
    plot_complex_paths,
    write_csv,
    write_mat_v4,
)


def window_metrics(step: np.ndarray, windows: list[int]) -> np.ndarray:
    cumulative = np.concatenate([[0 + 0j], np.cumsum(step)])
    energy = np.concatenate([[0.0], np.cumsum(np.abs(step) ** 2)])
    rows = []
    for window in windows:
        if window >= step.size:
            continue
        block_sum = cumulative[window:] - cumulative[:-window]
        block_energy = energy[window:] - energy[:-window]
        ratio = np.abs(block_sum) / np.sqrt(np.maximum(block_energy, np.finfo(float).eps))
        index = int(np.argmax(ratio))
        rows.append(
            [
                window,
                float(np.max(ratio)),
                float(np.mean(ratio)),
                float(np.median(ratio)),
                float(np.quantile(ratio, 0.95)),
                float(np.quantile(ratio, 0.99)),
                index + 3,
                index + window + 2,
            ]
        )
    return np.asarray(rows, dtype=float)


def main() -> None:
    ensure_directories()
    gamma_all = load_double_bin(DEFAULT_ZERO_FILE)
    rvm_all = load_double_bin(DEFAULT_RVM_FILE)
    objects = compute_objects(gamma_all, rvm_all)
    N = int(objects["N"][0])
    residual = objects["residual_exact"]
    linear = objects["residual_linear"]
    zeta = objects["zeta"]
    rvm_term = objects["rvm_term"]

    metrics_rows = np.vstack(
        [
            complex_metrics(zeta),
            complex_metrics(rvm_term),
            complex_metrics(residual),
            complex_metrics(linear),
        ]
    )
    metric_labels = ["zeta", "rvm", "residual_exact", "residual_linear"]

    gaps = np.abs(np.diff(residual))
    gap_stats = np.array(
        [
            float(np.mean(gaps)),
            float(np.median(gaps)),
            float(np.std(gaps)),
            float(np.quantile(gaps, 0.90)),
            float(np.quantile(gaps, 0.95)),
            float(np.quantile(gaps, 0.99)),
        ],
        dtype=float,
    )
    gap_ks = ks_rayleigh_gue_exponential(gaps)
    windows = window_metrics(residual, WINDOW_LIST)

    cumulative_zeta = np.cumsum(zeta)
    cumulative_rvm = np.cumsum(rvm_term)
    cumulative_residual = np.cumsum(residual)

    np.savez_compressed(
        NPZ_DIR / "core_all_zero_audit.npz",
        N=N,
        k=objects["k"],
        tau=objects["tau"],
        delta=objects["delta"],
        metrics=metrics_rows,
        gap_stats=gap_stats,
        gap_ks=gap_ks,
        window_metrics=windows,
    )
    write_mat_v4(
        MAT_DIR / "core_all_zero_audit.mat",
        {
            "N": np.array([N]),
            "metrics": metrics_rows,
            "gapStats": gap_stats,
            "gapKS": gap_ks,
            "windowMetrics": windows,
        },
    )
    write_csv(CSV_DIR / "core_metrics.csv", ["object", *METRIC_NAMES], np.column_stack([metric_labels, metrics_rows]))
    write_csv(
        CSV_DIR / "window_metrics.csv",
        ["window", "maxQ", "meanQ", "medianQ", "q95Q", "q99Q", "startIndex", "endIndex"],
        windows,
    )

    plot_complex_paths(
        FIGURES_DIR / "fig_core_cumulative_paths.png",
        [
            ("zeta", cumulative_zeta, (50, 90, 210)),
            ("rvm", cumulative_rvm, (40, 160, 90)),
            ("residual", cumulative_residual, (210, 80, 70)),
        ],
        f"Core cumulative paths, N={N}",
        max_points=MAX_PLOT_POINTS,
    )
    plot_complex_paths(
        FIGURES_DIR / "fig_residual_path.png",
        [("residual exact", cumulative_residual, (210, 80, 70))],
        f"Exact transformed residual path, N={N}",
        max_points=MAX_PLOT_POINTS,
    )

    summary = [
        "Core all-zero audit",
        f"N = {N}",
        f"Active residual count = {residual.size}",
        "Metrics:",
    ]
    for label, row in zip(metric_labels, metrics_rows):
        summary.append(label + " " + " ".join(f"{name}={value:.12g}" for name, value in zip(METRIC_NAMES, row)))
    summary.extend(
        [
            "",
            "Gap statistics:",
            f"mean={gap_stats[0]:.12g} median={gap_stats[1]:.12g} std={gap_stats[2]:.12g} q90={gap_stats[3]:.12g} q95={gap_stats[4]:.12g} q99={gap_stats[5]:.12g}",
            f"KS Rayleigh={gap_ks[0]:.12g} GUE={gap_ks[1]:.12g} Exponential={gap_ks[2]:.12g}",
            "",
            "Window metrics:",
        ]
    )
    for row in windows:
        summary.append(
            f"W={int(row[0])} maxQ={row[1]:.12g} meanQ={row[2]:.12g} medianQ={row[3]:.12g} q95={row[4]:.12g} q99={row[5]:.12g} start={int(row[6])} end={int(row[7])}"
        )
    (TXT_DIR / "core_summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()

