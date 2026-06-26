#!/usr/bin/env python3
"""All-zero independent-noise null figure for the AMP manuscript.

The manuscript figure is a 3D projection of cumulative paths
(Re S_k, Im S_k, k).  The vertical coordinate makes tube/spiral morphology
visible even when the planar projection is inhomogeneous.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from amp_repro_config import (
    DEFAULT_RVM_FILE,
    DEFAULT_ZERO_FILE,
    FIGURES_DIR,
    MAT_DIR,
    MAX_PLOT_POINTS,
    NPZ_DIR,
    SEED,
    TXT_DIR,
    ensure_directories,
)
from amp_repro_utils import (
    complex_metrics,
    compute_objects,
    load_double_bin,
    write_mat_v4,
)


PAPER_DIR = Path("/Users/vcasana/Documents/AMP_/AMP REVIEW")
FIGURE_NAME = "fig_all_zero_noise_null_paths.png"


def max_window_amplitude(step: np.ndarray, window: int) -> float:
    cumulative = np.concatenate([[0 + 0j], np.cumsum(step)])
    block_sum = cumulative[window:] - cumulative[:-window]
    return float(np.max(np.abs(block_sum)))


def sample_path(values: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if values.size <= max_points:
        idx = np.arange(values.size)
    else:
        idx = np.linspace(0, values.size - 1, max_points).astype(int)
    return values[idx], idx.astype(float)


def project_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    ranges: tuple[float, float, float, float, float, float],
    box: tuple[int, int, int, int],
) -> list[tuple[int, int]]:
    xmin, xmax, ymin, ymax, zmin, zmax = ranges
    x0, y0, x1, y1 = box
    xn = 2 * (x - xmin) / max(xmax - xmin, np.finfo(float).eps) - 1
    yn = 2 * (y - ymin) / max(ymax - ymin, np.finfo(float).eps) - 1
    zn = (z - zmin) / max(zmax - zmin, np.finfo(float).eps)

    # Oblique projection: horizontal plane carries Re/Im, vertical axis carries k.
    px = 0.72 * xn - 0.54 * yn
    py = -0.24 * xn - 0.20 * yn - 1.15 * zn

    px_min, px_max = -1.28, 1.28
    py_min, py_max = -1.42, 0.45
    sx = x0 + (px - px_min) / (px_max - px_min) * (x1 - x0)
    sy = y0 + (py - py_min) / (py_max - py_min) * (y1 - y0)
    return list(zip(sx.astype(int), sy.astype(int)))


def draw_3d_axes(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    ranges: tuple[float, float, float, float, float, float],
    font,
) -> None:
    xmin, xmax, ymin, ymax, zmin, zmax = ranges
    origin = np.array([xmin, ymin, zmin], dtype=float)
    axes = [
        (np.array([xmax, ymin, zmin]), "Re S_k"),
        (np.array([xmin, ymax, zmin]), "Im S_k"),
        (np.array([xmin, ymin, zmax]), "k"),
    ]
    origin_pt = project_3d(
        np.array([origin[0]]), np.array([origin[1]]), np.array([origin[2]]), ranges, box
    )[0]
    for endpoint, label in axes:
        end_pt = project_3d(
            np.array([endpoint[0]]), np.array([endpoint[1]]), np.array([endpoint[2]]), ranges, box
        )[0]
        draw.line((origin_pt, end_pt), fill=(90, 90, 90), width=2)
        draw.text((end_pt[0] + 5, end_pt[1] - 8), label, fill=(60, 60, 60), font=font)


def draw_legend(draw: ImageDraw.ImageDraw, font) -> None:
    x0, y0 = 950, 60
    draw.rectangle((x0 - 15, y0 - 20, x0 + 280, y0 + 95), fill="white", outline=(80, 80, 80))
    entries = [
        ("RVM pure", (65, 150, 90)),
        ("RVM plus independent noise", (210, 80, 70)),
        ("true zeta", (45, 90, 210)),
    ]
    for idx, (label, color) in enumerate(entries):
        y = y0 + 28 * idx
        draw.line((x0, y, x0 + 38, y), fill=color, width=4)
        draw.text((x0 + 50, y - 9), label, fill=(0, 0, 0), font=font)


def plot_cumulative_paths_3d(
    path: Path,
    series: list[tuple[str, np.ndarray, tuple[int, int, int]]],
    title: str,
    max_points: int,
) -> None:
    image = Image.new("RGB", (1400, 1000), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("Arial.ttf", 18)
        title_font = ImageFont.truetype("Arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    draw.text((40, 24), title, fill=(0, 0, 0), font=title_font)
    draw.text((40, 56), "3D projection: vertical coordinate is k", fill=(60, 60, 60), font=font)
    box = (80, 110, 1320, 920)

    sampled = [(label, *sample_path(values, max_points), color) for label, values, color in series]
    all_values = np.concatenate([values for _label, values, _idx, _color in sampled])
    all_idx = np.concatenate([idx for _label, _values, idx, _color in sampled])
    pad_x = 0.08 * max(float(np.ptp(all_values.real)), 1.0)
    pad_y = 0.08 * max(float(np.ptp(all_values.imag)), 1.0)
    ranges = (
        float(all_values.real.min() - pad_x),
        float(all_values.real.max() + pad_x),
        float(all_values.imag.min() - pad_y),
        float(all_values.imag.max() + pad_y),
        float(all_idx.min()),
        float(all_idx.max()),
    )

    draw_3d_axes(draw, box, ranges, font)
    # Draw background controls first and true zeta last.
    for label, values, idx, color in sampled:
        points = project_3d(values.real, values.imag, idx, ranges, box)
        if len(points) > 1:
            width = 3 if label == "true zeta" else 2
            draw.line(points, fill=color, width=width)
    draw_legend(draw, font)
    image.save(path)


def main() -> None:
    ensure_directories()
    rng = np.random.default_rng(SEED + 5)

    gamma_all = load_double_bin(DEFAULT_ZERO_FILE)
    rvm_all = load_double_bin(DEFAULT_RVM_FILE)
    objects = compute_objects(gamma_all, rvm_all)

    N = int(objects["N"][0])
    tau = objects["tau"]
    gamma = objects["gamma"]
    rvm = objects["rvm"]
    delta = objects["delta"]
    rvm_term = objects["rvm_term"]
    zeta = objects["zeta"]
    base = objects["base"]

    noise = rng.normal(float(np.mean(delta)), float(np.std(delta)), size=delta.size)
    noisy = base * np.exp(1j * tau * noise)

    cumulative_rvm = np.cumsum(rvm_term)
    cumulative_noisy = np.cumsum(noisy)
    cumulative_zeta = np.cumsum(zeta)

    metrics = np.vstack(
        [
            complex_metrics(rvm_term),
            complex_metrics(noisy),
            complex_metrics(zeta),
        ]
    )
    labels = ["rvm_pure", "rvm_plus_independent_noise", "zeta_true"]
    window = 500
    window_max = np.array(
        [
            max_window_amplitude(rvm_term, window),
            max_window_amplitude(noisy, window),
            max_window_amplitude(zeta, window),
        ],
        dtype=float,
    )

    plot_cumulative_paths_3d(
        FIGURES_DIR / FIGURE_NAME,
        [
            ("RVM pure", cumulative_rvm, (65, 150, 90)),
            ("RVM plus independent noise", cumulative_noisy, (210, 80, 70)),
            ("true zeta", cumulative_zeta, (45, 90, 210)),
        ],
        f"All-zero independent-noise null, N={N}",
        max_points=MAX_PLOT_POINTS,
    )
    plot_cumulative_paths_3d(
        PAPER_DIR / FIGURE_NAME,
        [
            ("RVM pure", cumulative_rvm, (65, 150, 90)),
            ("RVM plus independent noise", cumulative_noisy, (210, 80, 70)),
            ("true zeta", cumulative_zeta, (45, 90, 210)),
        ],
        f"All-zero independent-noise null, N={N}",
        max_points=MAX_PLOT_POINTS,
    )

    np.savez_compressed(
        NPZ_DIR / "all_zero_noise_null_figure.npz",
        N=N,
        seed=SEED + 5,
        deltaMean=float(np.mean(delta)),
        deltaStd=float(np.std(delta)),
        metrics=metrics,
        window=window,
        windowMax=window_max,
    )
    write_mat_v4(
        MAT_DIR / "all_zero_noise_null_figure.mat",
        {
            "N": np.array([N]),
            "seed": np.array([SEED + 5]),
            "deltaMean": np.array([float(np.mean(delta))]),
            "deltaStd": np.array([float(np.std(delta))]),
            "metrics": metrics,
            "window": np.array([window]),
            "windowMax": window_max,
        },
    )

    lines = [
        "All-zero independent-noise null figure",
        f"N = {N}",
        f"Active count = {delta.size}",
        f"Seed = {SEED + 5}",
        f"delta mean = {float(np.mean(delta)):.12g}",
        f"delta std = {float(np.std(delta)):.12g}",
        f"Window = {window}",
        "Figure projection = 3D cumulative paths (Re S_k, Im S_k, k)",
        f"Figure file = {FIGURE_NAME}",
        "",
        "Metrics:",
    ]
    metric_names = [
        "finalAbs",
        "maxAbs",
        "meanAbs",
        "medianAbs",
        "finalQ",
        "maxQ",
        "meanQ",
        "medianQ",
        "q95Q",
        "q99Q",
    ]
    for label, row, wmax in zip(labels, metrics, window_max):
        metric_text = " ".join(f"{name}={value:.12g}" for name, value in zip(metric_names, row))
        lines.append(f"{label} {metric_text} windowMaxAbs={wmax:.12g}")
    (TXT_DIR / "all_zero_noise_null_figure.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
