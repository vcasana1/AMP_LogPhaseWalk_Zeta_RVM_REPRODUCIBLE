#!/usr/bin/env python3
"""Rayleigh/Erlang radial audit and Re/Im component diagnostics."""

from __future__ import annotations

import math

import numpy as np

from amp_repro_config import CSV_DIR, DEFAULT_RVM_FILE, DEFAULT_ZERO_FILE, FIGURES_DIR, MAT_DIR, NPZ_DIR, TXT_DIR, ensure_directories
from amp_repro_utils import compute_objects, erf_vector, ks_distance_sorted, load_double_bin, write_csv, write_mat_v4, bar_plot


def normal_ks(z: np.ndarray) -> float:
    z = np.asarray(z, dtype=float)
    z = (z - z.mean()) / z.std()
    return ks_distance_sorted(z, lambda u: 0.5 * (1 + erf_vector(u / math.sqrt(2))))


def l2_cdf(x: np.ndarray, cdf) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    xmax = float(x[-1])
    grid = np.linspace(0, xmax, 5000)
    empirical = np.searchsorted(x, grid, side="right") / x.size
    model = np.clip(cdf(grid), 0, 1)
    return float(math.sqrt(np.trapezoid((empirical - model) ** 2, grid) / xmax))


def local_pairs(d: np.ndarray, lmax: int) -> np.ndarray:
    return np.concatenate([d[lag:] - d[:-lag] for lag in range(1, lmax + 1)])


def component_metrics(name: str, z: np.ndarray) -> list[float | str]:
    z = np.asarray(z, dtype=np.complex128)
    x = z.real
    y = z.imag
    xc = x - x.mean()
    yc = y - y.mean()
    zc = xc + 1j * yc
    vx = float(np.mean(xc * xc))
    vy = float(np.mean(yc * yc))
    cxy = float(np.mean(xc * yc))
    sigma = np.array([[vx, cxy], [cxy, vy]])
    eig = np.sort(np.linalg.eigvalsh(sigma))[::-1]
    eig_ratio = float(eig[0] / max(eig[1], np.finfo(float).eps))
    corr = float(cxy / math.sqrt(max(vx * vy, np.finfo(float).eps)))
    iso = (np.trace(sigma) / 2) * np.eye(2)
    iso_def = float(np.linalg.norm(sigma - iso, "fro") / max(np.linalg.norm(iso, "fro"), np.finfo(float).eps))
    circ = float(abs(np.mean(zc * zc)) / max(np.mean(np.abs(zc) ** 2), np.finfo(float).eps))
    radius = np.abs(zc)
    ray_sigma = math.sqrt(float(np.mean(radius * radius)) / 2)
    mu = float(np.mean(radius))
    theta = mu / 2
    rayleigh = lambda r: 1 - np.exp(-r * r / (2 * ray_sigma * ray_sigma))
    exponential = lambda r: 1 - np.exp(-r / mu)
    erlang2 = lambda r: 1 - np.exp(-r / theta) * (1 + r / theta)
    ks_ray = ks_distance_sorted(radius, rayleigh)
    ks_exp = ks_distance_sorted(radius, exponential)
    ks_erlang = ks_distance_sorted(radius, erlang2)
    winner = ["Rayleigh", "Exponential", "Erlang2"][int(np.argmin([ks_ray, ks_exp, ks_erlang]))]
    return [
        name,
        z.size,
        corr,
        vx / max(vy, np.finfo(float).eps),
        eig_ratio,
        circ,
        iso_def,
        normal_ks(x),
        normal_ks(y),
        float(np.mean(((x - x.mean()) / x.std()) ** 3)),
        float(np.mean(((y - y.mean()) / y.std()) ** 3)),
        float(np.mean(((x - x.mean()) / x.std()) ** 4) - 3),
        float(np.mean(((y - y.mean()) / y.std()) ** 4) - 3),
        ray_sigma,
        ks_ray,
        l2_cdf(radius, rayleigh),
        ks_exp,
        l2_cdf(radius, exponential),
        ks_erlang,
        l2_cdf(radius, erlang2),
        winner,
    ]


def main() -> None:
    ensure_directories()
    gamma_all = load_double_bin(DEFAULT_ZERO_FILE)
    rvm_all = load_double_bin(DEFAULT_RVM_FILE)
    objects = compute_objects(gamma_all, rvm_all)
    N = int(objects["N"][0])
    d = objects["residual_exact"]
    dlin = objects["residual_linear"]
    samples = [
        ("nearest_exact", np.diff(d)),
        ("nearest_linear", np.diff(dlin)),
    ]
    for lag in [1, 2, 3, 5, 10]:
        samples.append((f"lag{lag}_exact", d[lag:] - d[:-lag]))
    for lmax in [3, 5, 10]:
        samples.append((f"Lmax{lmax}_exact", local_pairs(d, lmax)))

    header = [
        "sample",
        "count",
        "corr",
        "varRatio",
        "eigRatio",
        "circCoeff",
        "isoDef",
        "KSNormRe",
        "KSNormIm",
        "skewRe",
        "skewIm",
        "kurtRe",
        "kurtIm",
        "sigmaRayleigh",
        "KSrayleigh",
        "L2rayleigh",
        "KSexponential",
        "L2exponential",
        "KSerlang2",
        "L2erlang2",
        "winner",
    ]
    rows = [component_metrics(name, values) for name, values in samples]
    write_csv(CSV_DIR / "rayleigh_erlang_component_audit.csv", header, np.asarray(rows, dtype=object))
    numeric = np.asarray([[value if isinstance(value, (int, float, np.integer, np.floating)) else 0 for value in row] for row in rows], dtype=float)
    np.savez_compressed(NPZ_DIR / "rayleigh_erlang_component_audit.npz", N=N, metrics=numeric)
    write_mat_v4(MAT_DIR / "rayleigh_erlang_component_audit.mat", {"N": np.array([N]), "metrics": numeric})

    labels = [row[0] for row in rows]
    ks_ray = np.asarray([row[14] for row in rows], dtype=float)
    ks_erlang = np.asarray([row[18] for row in rows], dtype=float)
    circ = np.asarray([row[5] for row in rows], dtype=float)
    bar_plot(FIGURES_DIR / "fig_rayleigh_ks_by_sample.png", labels, ks_ray, "Rayleigh KS by sample")
    bar_plot(FIGURES_DIR / "fig_erlang2_ks_by_sample.png", labels, ks_erlang, "Erlang-2 KS by sample")
    bar_plot(FIGURES_DIR / "fig_circularity_by_sample.png", labels, circ, "Circularity coefficient by sample")

    lines = ["Rayleigh/Erlang component audit", f"N = {N}", ""]
    lines.append(" ".join(header))
    for row in rows:
        lines.append(" ".join(str(value) for value in row))
    lines.extend(
        [
            "",
            "Interpretation:",
            "Rayleigh is the planar benchmark for the modulus of a nearly circular complex increment.",
            "Erlang-2 is retained as a one-dimensional radial control, not as a replacement model for the complex increment geometry.",
        ]
    )
    (TXT_DIR / "rayleigh_erlang_component_audit.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()

