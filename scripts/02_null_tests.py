#!/usr/bin/env python3
"""Null tests for ordered phase geometry."""

from __future__ import annotations

import numpy as np

from amp_repro_config import (
    CLOCK_SMOOTH_WINDOW,
    CSV_DIR,
    DEFAULT_RVM_FILE,
    DEFAULT_ZERO_FILE,
    FIGURES_DIR,
    MAT_DIR,
    MAX_PLOT_POINTS,
    NPZ_DIR,
    NULL_DRAWS,
    ORDER_BLOCK_SIZE,
    SEED,
    TXT_DIR,
    ensure_directories,
)
from amp_repro_utils import (
    METRIC_NAMES,
    complex_metrics,
    compute_objects,
    load_double_bin,
    null_summary,
    paper_clock,
    plot_complex_paths,
    write_csv,
    write_mat_v4,
)


def block_permutation_terms(terms: np.ndarray, block_size: int, rng: np.random.Generator) -> np.ndarray:
    count = terms.size
    block_count = int(np.ceil(count / block_size))
    blocks = np.arange(block_count)
    rng.shuffle(blocks)
    indices = np.concatenate([np.arange(b * block_size, min((b + 1) * block_size, count)) for b in blocks])
    return terms[indices]


def smooth_vector(x: np.ndarray, window: int) -> np.ndarray:
    window = min(window, x.size if x.size % 2 == 1 else x.size - 1)
    if window < 3:
        return x.copy()
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(x, kernel, mode="same")


def transformed_residual_with_tau(gamma: np.ndarray, rvm: np.ndarray, delta: np.ndarray, tau: np.ndarray) -> np.ndarray:
    base = np.exp(tau / 2 + 1j * rvm * tau)
    return base * (np.exp(1j * tau * delta) - 1)


def main() -> None:
    ensure_directories()
    rng = np.random.default_rng(SEED)
    gamma_all = load_double_bin(DEFAULT_ZERO_FILE)
    rvm_all = load_double_bin(DEFAULT_RVM_FILE)
    objects = compute_objects(gamma_all, rvm_all)
    N = int(objects["N"][0])
    residual = objects["residual_exact"]
    gamma = objects["gamma"]
    rvm = objects["rvm"]
    delta = objects["delta"]
    tau = objects["tau"]
    k = objects["k"]
    real_metrics = complex_metrics(residual)

    order_names = [
        "real_order",
        "global_permutation",
        "block_permutation_5000",
        "reverse_order",
        "circular_shift",
        "sort_by_amplitude",
        "sort_by_phase",
    ]
    order_terms = [
        residual,
        residual[rng.permutation(residual.size)],
        block_permutation_terms(residual, ORDER_BLOCK_SIZE, rng),
        residual[::-1],
        np.roll(residual, residual.size // 3),
        residual[np.argsort(np.abs(residual))],
        residual[np.argsort(np.angle(residual))],
    ]
    order_metrics = np.vstack([complex_metrics(terms) for terms in order_terms])

    clock_names = [
        "paper_clock",
        "constant_mean_clock",
        "shuffled_clock",
        "circular_shift_clock",
        "smoothed_clock",
    ]
    tau_constant = np.full_like(tau, float(np.mean(tau)))
    tau_shuffled = tau.copy()
    rng.shuffle(tau_shuffled)
    tau_shifted = np.roll(tau, tau.size // 3)
    tau_smoothed = smooth_vector(tau, CLOCK_SMOOTH_WINDOW)
    clock_terms = [
        residual,
        transformed_residual_with_tau(gamma, rvm, delta, tau_constant),
        transformed_residual_with_tau(gamma, rvm, delta, tau_shuffled),
        transformed_residual_with_tau(gamma, rvm, delta, tau_shifted),
        transformed_residual_with_tau(gamma, rvm, delta, tau_smoothed),
    ]
    clock_metrics = np.vstack([complex_metrics(terms) for terms in clock_terms])

    phase_null_metrics = np.zeros((NULL_DRAWS, len(METRIC_NAMES)))
    sign_null_metrics = np.zeros((NULL_DRAWS, len(METRIC_NAMES)))
    conjugation_null_metrics = np.zeros((NULL_DRAWS, len(METRIC_NAMES)))
    noise_null_metrics = np.zeros((NULL_DRAWS, len(METRIC_NAMES)))
    amplitude = np.abs(residual)
    base = objects["base"]
    for draw in range(NULL_DRAWS):
        phase = rng.uniform(-np.pi, np.pi, size=residual.size)
        phase_null_metrics[draw] = complex_metrics(amplitude * np.exp(1j * phase))

        signs = rng.choice(np.array([-1.0, 1.0]), size=residual.size)
        sign_null_metrics[draw] = complex_metrics(signs * residual)

        conjugation_mask = rng.choice(np.array([False, True]), size=residual.size)
        mixed = residual.copy()
        mixed[conjugation_mask] = np.conj(mixed[conjugation_mask])
        conjugation_null_metrics[draw] = complex_metrics(mixed)

        noise = rng.normal(float(np.mean(delta)), float(np.std(delta)), size=delta.size)
        noise_terms = base * (np.exp(1j * tau * noise) - 1)
        noise_null_metrics[draw] = complex_metrics(noise_terms)

    null_blocks = {
        "phase_randomized_preserve_amplitude": phase_null_metrics,
        "random_signs": sign_null_metrics,
        "random_conjugation": conjugation_null_metrics,
        "rvm_calibrated_gaussian_noise": noise_null_metrics,
    }
    null_summary_rows = []
    null_summary_labels = []
    for null_name, metrics in null_blocks.items():
        for metric_index, metric_name in enumerate(METRIC_NAMES):
            null_summary_rows.append(null_summary(real_metrics[metric_index], metrics[:, metric_index]))
            null_summary_labels.append((null_name, metric_name))
    null_summary_rows = np.vstack(null_summary_rows)

    np.savez_compressed(
        NPZ_DIR / "null_tests.npz",
        N=N,
        realMetrics=real_metrics,
        orderMetrics=order_metrics,
        clockMetrics=clock_metrics,
        phaseNullMetrics=phase_null_metrics,
        signNullMetrics=sign_null_metrics,
        conjugationNullMetrics=conjugation_null_metrics,
        noiseNullMetrics=noise_null_metrics,
        nullSummary=null_summary_rows,
    )
    write_mat_v4(
        MAT_DIR / "null_tests.mat",
        {
            "N": np.array([N]),
            "realMetrics": real_metrics,
            "orderMetrics": order_metrics,
            "clockMetrics": clock_metrics,
            "phaseNullMetrics": phase_null_metrics,
            "signNullMetrics": sign_null_metrics,
            "conjugationNullMetrics": conjugation_null_metrics,
            "noiseNullMetrics": noise_null_metrics,
            "nullSummary": null_summary_rows,
        },
    )
    write_csv(CSV_DIR / "order_null_metrics.csv", ["null", *METRIC_NAMES], np.column_stack([order_names, order_metrics]))
    write_csv(CSV_DIR / "clock_null_metrics.csv", ["null", *METRIC_NAMES], np.column_stack([clock_names, clock_metrics]))
    write_csv(
        CSV_DIR / "random_null_summary.csv",
        ["null", "metric", "real", "nullMean", "nullStd", "z", "pLow", "pHigh"],
        np.column_stack([np.array(null_summary_labels, dtype=object), null_summary_rows]),
    )

    plot_complex_paths(
        FIGURES_DIR / "fig_order_null_paths.png",
        [
            ("real", np.cumsum(order_terms[0]), (40, 90, 210)),
            ("global permutation", np.cumsum(order_terms[1]), (210, 80, 70)),
            ("reverse", np.cumsum(order_terms[3]), (60, 150, 80)),
            ("sort phase", np.cumsum(order_terms[6]), (180, 80, 180)),
        ],
        f"Order null paths, N={N}",
        max_points=MAX_PLOT_POINTS,
    )
    plot_complex_paths(
        FIGURES_DIR / "fig_clock_null_paths.png",
        [
            ("paper clock", np.cumsum(clock_terms[0]), (40, 90, 210)),
            ("constant clock", np.cumsum(clock_terms[1]), (210, 80, 70)),
            ("shuffled clock", np.cumsum(clock_terms[2]), (60, 150, 80)),
            ("smoothed clock", np.cumsum(clock_terms[4]), (180, 80, 180)),
        ],
        f"Clock null paths, N={N}",
        max_points=MAX_PLOT_POINTS,
    )

    lines = [
        "Null tests",
        f"N = {N}",
        f"Random null draws = {NULL_DRAWS}",
        "",
        "Order null metrics:",
    ]
    for label, row in zip(order_names, order_metrics):
        lines.append(label + " " + " ".join(f"{name}={value:.12g}" for name, value in zip(METRIC_NAMES, row)))
    lines.append("")
    lines.append("Clock null metrics:")
    for label, row in zip(clock_names, clock_metrics):
        lines.append(label + " " + " ".join(f"{name}={value:.12g}" for name, value in zip(METRIC_NAMES, row)))
    lines.append("")
    lines.append("Random null summaries: real nullMean nullStd z pLow pHigh")
    for (null_name, metric_name), row in zip(null_summary_labels, null_summary_rows):
        lines.append(f"{null_name} {metric_name} " + " ".join(f"{value:.12g}" for value in row))
    (TXT_DIR / "nulls_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

