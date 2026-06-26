#!/usr/bin/env python3
"""Utility functions for AMP reproducibility scripts."""

from __future__ import annotations

import csv
import hashlib
import math
import struct
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image, ImageDraw


METRIC_NAMES = [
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


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_double_bin(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f8")


def paper_clock(k: np.ndarray) -> np.ndarray:
    return np.pi * np.log(np.log(k)) / np.log(k)


def compute_objects(gamma_all: np.ndarray, rvm_all: np.ndarray) -> dict[str, np.ndarray]:
    N = min(gamma_all.size, rvm_all.size)
    k = np.arange(3, N + 1, dtype=np.float64)
    gamma = gamma_all[2:N]
    rvm = rvm_all[2:N]
    tau = paper_clock(k)
    delta = gamma - rvm
    base = np.exp(tau / 2 + 1j * rvm * tau)
    zeta = np.exp(tau / 2 + 1j * gamma * tau)
    rvm_term = base
    residual_exact = base * (np.exp(1j * tau * delta) - 1)
    residual_linear = 1j * tau * base * delta
    return {
        "N": np.array([N], dtype=np.int64),
        "k": k,
        "gamma": gamma,
        "rvm": rvm,
        "tau": tau,
        "delta": delta,
        "base": base,
        "zeta": zeta,
        "rvm_term": rvm_term,
        "residual_exact": residual_exact,
        "residual_linear": residual_linear,
    }


def complex_metrics(step: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(step)
    energy = np.sqrt(np.cumsum(np.abs(step) ** 2))
    q = np.abs(cumulative) / np.maximum(energy, np.finfo(float).eps)
    return np.array(
        [
            np.abs(cumulative[-1]),
            np.max(np.abs(cumulative)),
            np.mean(np.abs(cumulative)),
            np.median(np.abs(cumulative)),
            q[-1],
            np.max(q),
            np.mean(q),
            np.median(q),
            np.quantile(q, 0.95),
            np.quantile(q, 0.99),
        ],
        dtype=float,
    )


def real_metrics(step: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(step, dtype=np.float64)
    energy = np.sqrt(np.cumsum(step * step, dtype=np.float64))
    q = np.abs(cumulative) / np.maximum(energy, np.finfo(float).eps)
    return np.array(
        [
            abs(cumulative[-1]),
            np.max(np.abs(cumulative)),
            np.mean(np.abs(cumulative)),
            np.median(np.abs(cumulative)),
            q[-1],
            np.max(q),
            np.mean(q),
            np.median(q),
            np.quantile(q, 0.95),
            np.quantile(q, 0.99),
        ],
        dtype=float,
    )


def null_summary(real_value: float, null_values: np.ndarray) -> np.ndarray:
    values = np.asarray(null_values, dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if values.size > 1 else 0.0
    z = (real_value - mean) / (std if std > 0 else np.finfo(float).eps)
    p_low = float(np.mean(values <= real_value))
    p_high = float(np.mean(values >= real_value))
    return np.array([real_value, mean, std, z, p_low, p_high], dtype=float)


def ks_distance_sorted(x: np.ndarray, cdf: Callable[[np.ndarray], np.ndarray]) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    empirical = np.arange(1, n + 1) / n
    model = np.clip(cdf(x), 0, 1)
    return float(np.max(np.abs(empirical - model)))


def erf_vector(x: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf)(x)


def ks_rayleigh_gue_exponential(x: np.ndarray) -> np.ndarray:
    s = np.sort(np.asarray(x, dtype=float) / np.mean(x))
    sigma_rayleigh = math.sqrt(2 / math.pi)
    rayleigh = lambda u: 1 - np.exp(-(u * u) / (2 * sigma_rayleigh * sigma_rayleigh))
    gue = lambda u: erf_vector(2 * u / math.sqrt(math.pi)) - (4 * u / math.pi) * np.exp(-4 * u * u / math.pi)
    exponential = lambda u: 1 - np.exp(-u)
    return np.array(
        [
            ks_distance_sorted(s, rayleigh),
            ks_distance_sorted(s, gue),
            ks_distance_sorted(s, exponential),
        ],
        dtype=float,
    )


def write_mat_v4(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with path.open("wb") as handle:
        for name, array in arrays.items():
            arr = np.asarray(array)
            if arr.ndim == 0:
                arr = arr.reshape(1, 1)
            elif arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            elif arr.ndim > 2:
                arr = arr.reshape(arr.shape[0], -1)
            is_complex = np.iscomplexobj(arr)
            arr = np.asarray(arr, dtype=np.complex128 if is_complex else np.float64, order="F")
            encoded_name = name.encode("ascii") + b"\0"
            handle.write(struct.pack("<5i", 0, arr.shape[0], arr.shape[1], 1 if is_complex else 0, len(encoded_name)))
            handle.write(encoded_name)
            handle.write(np.asarray(arr.real, dtype="<f8", order="F").tobytes(order="F"))
            if is_complex:
                handle.write(np.asarray(arr.imag, dtype="<f8", order="F").tobytes(order="F"))


def write_csv(path: Path, header: Iterable[str], rows: np.ndarray) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(header))
        for row in np.asarray(rows):
            writer.writerow(row.tolist())


def sample_complex_path(z: np.ndarray, max_points: int) -> np.ndarray:
    if z.size <= max_points:
        return z
    idx = np.linspace(0, z.size - 1, max_points).astype(int)
    return z[idx]


def plot_complex_paths(path: Path, series: list[tuple[str, np.ndarray, tuple[int, int, int]]], title: str, max_points: int = 16000) -> None:
    image = Image.new("RGB", (1200, 950), "white")
    draw = ImageDraw.Draw(image)
    draw.text((30, 20), title, fill=(0, 0, 0))
    x0, y0, x1, y1 = 80, 80, 1140, 860
    draw.rectangle((x0, y0, x1, y1), outline=(0, 0, 0))
    sampled = [(label, sample_complex_path(values, max_points), color) for label, values, color in series]
    all_values = np.concatenate([values for _label, values, _color in sampled])
    xmin, xmax = float(all_values.real.min()), float(all_values.real.max())
    ymin, ymax = float(all_values.imag.min()), float(all_values.imag.max())
    if xmax == xmin:
        xmax = xmin + 1
    if ymax == ymin:
        ymax = ymin + 1
    pad_x = 0.04 * (xmax - xmin)
    pad_y = 0.04 * (ymax - ymin)
    xmin -= pad_x
    xmax += pad_x
    ymin -= pad_y
    ymax += pad_y

    def project(value: complex) -> tuple[int, int]:
        px = x0 + (value.real - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - (value.imag - ymin) / (ymax - ymin) * (y1 - y0)
        return int(px), int(py)

    legend_y = 885
    for index, (label, values, color) in enumerate(sampled):
        points = [project(complex(v)) for v in values]
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
        lx = 90 + 270 * (index % 4)
        ly = legend_y + 22 * (index // 4)
        draw.line((lx, ly, lx + 35, ly), fill=color, width=4)
        draw.text((lx + 45, ly - 8), label, fill=(0, 0, 0))
    image.save(path)


def bar_plot(path: Path, labels: list[str], values: np.ndarray, title: str) -> None:
    image = Image.new("RGB", (1200, 760), "white")
    draw = ImageDraw.Draw(image)
    draw.text((30, 20), title, fill=(0, 0, 0))
    x0, y0, x1, y1 = 80, 80, 1140, 620
    draw.rectangle((x0, y0, x1, y1), outline=(0, 0, 0))
    values = np.asarray(values, dtype=float)
    vmax = max(float(np.max(np.abs(values))), 1e-12)
    width = (x1 - x0) / len(values)
    baseline = y1
    for index, value in enumerate(values):
        height = abs(value) / vmax * (y1 - y0)
        fill = (70, 130, 210) if value >= 0 else (210, 80, 70)
        xa = x0 + index * width + 4
        xb = x0 + (index + 1) * width - 4
        draw.rectangle((xa, baseline - height, xb, baseline), fill=fill)
        draw.text((xa, baseline + 8), labels[index][:14], fill=(0, 0, 0))
        draw.text((xa, baseline - height - 18), f"{value:.3g}", fill=(0, 0, 0))
    image.save(path)

