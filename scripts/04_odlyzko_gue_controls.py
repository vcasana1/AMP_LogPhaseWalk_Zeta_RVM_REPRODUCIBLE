#!/usr/bin/env python3
"""Odlyzko-style GUE controls versus transformed residual laws."""

from __future__ import annotations

import math

import numpy as np

from amp_repro_config import CSV_DIR, DEFAULT_RVM_FILE, DEFAULT_ZERO_FILE, FIGURES_DIR, MAT_DIR, NPZ_DIR, TXT_DIR, ensure_directories
from amp_repro_utils import compute_objects, erf_vector, ks_distance_sorted, load_double_bin, write_csv, write_mat_v4, bar_plot


L_LIST = [3.0, 5.0, 10.0]
MODELS = ["Montgomery/GUE", "Rayleigh", "Exponential", "Erlang2"]


def empirical_l2(x: np.ndarray, cdf, xmax: float) -> float:
    grid = np.linspace(0, xmax, 5000)
    empirical = np.searchsorted(x, grid, side="right") / x.size
    model = np.clip(cdf(grid), 0, 1)
    return float(math.sqrt(np.trapezoid((empirical - model) ** 2, grid) / xmax))


def montgomery_pair_cdf(lmax: float):
    grid = np.linspace(0, lmax, 20001)
    r2 = np.ones_like(grid)
    mask = grid != 0
    r2[mask] = 1 - (np.sin(np.pi * grid[mask]) / (np.pi * grid[mask])) ** 2
    r2[~mask] = 0
    cumulative = np.zeros_like(grid)
    cumulative[1:] = np.cumsum((r2[1:] + r2[:-1]) * np.diff(grid) / 2)
    cdf = cumulative / cumulative[-1]
    return lambda u: np.interp(u, grid, cdf, left=0, right=1)


def gue_nearest_cdf(u: np.ndarray) -> np.ndarray:
    return erf_vector(2 * u / math.sqrt(math.pi)) - (4 * u / math.pi) * np.exp(-4 * u * u / math.pi)


def model_test(x: np.ndarray, xmax: float, nearest: bool) -> dict[str, float | str]:
    x = np.asarray(x, dtype=float)
    if nearest:
        x = x[np.isfinite(x) & (x > 0)]
    else:
        x = x[np.isfinite(x) & (x > 0) & (x <= xmax)]
    x.sort()
    mean = float(x.mean())
    sigma = math.sqrt(float(np.mean(x * x)) / 2)
    theta = mean / 2
    cdfs = {
        "Montgomery/GUE": gue_nearest_cdf if nearest else montgomery_pair_cdf(xmax),
        "Rayleigh": lambda u: 1 - np.exp(-(u * u) / (2 * sigma * sigma)),
        "Exponential": lambda u: 1 - np.exp(-u / mean),
        "Erlang2": lambda u: 1 - np.exp(-u / theta) * (1 + u / theta),
    }
    out: dict[str, float | str] = {
        "count": int(x.size),
        "mean": mean,
        "std": float(x.std(ddof=1)),
        "median": float(np.median(x)),
        "q90": float(np.quantile(x, 0.90)),
        "q95": float(np.quantile(x, 0.95)),
        "q99": float(np.quantile(x, 0.99)),
    }
    ks_values = {}
    l2_values = {}
    for name, cdf in cdfs.items():
        ks_values[name] = ks_distance_sorted(x, cdf)
        l2_values[name] = empirical_l2(x, cdf, xmax)
        out[f"KS_{name}"] = ks_values[name]
        out[f"L2_{name}"] = l2_values[name]
    out["winnerKS"] = min(ks_values, key=ks_values.get)
    out["winnerL2"] = min(l2_values, key=l2_values.get)
    return out


def zero_pairs(x: np.ndarray, lmax: float) -> np.ndarray:
    parts = []
    lag = 1
    while True:
        diff = x[lag:] - x[:-lag]
        keep = diff[diff <= lmax]
        if keep.size:
            parts.append(keep.astype(np.float64, copy=False))
        elif lag > lmax + 20:
            break
        lag += 1
        if lag > 250:
            break
    return np.concatenate(parts)


def index_pairs(y: np.ndarray, lmax: float) -> np.ndarray:
    parts = []
    for lag in range(1, math.ceil(lmax) + 1):
        dist = np.abs(y[lag:] - y[:-lag])
        parts.append(dist[(dist > 0) & np.isfinite(dist) & (dist <= lmax)].astype(np.float64, copy=False))
    return np.concatenate(parts)


def flatten_result(label: str, test: dict[str, float | str]) -> list[float | str]:
    return [
        label,
        test["count"],
        test["mean"],
        test["std"],
        test["median"],
        test["q90"],
        test["q95"],
        test["q99"],
        test["KS_Montgomery/GUE"],
        test["KS_Rayleigh"],
        test["KS_Exponential"],
        test["KS_Erlang2"],
        test["L2_Montgomery/GUE"],
        test["L2_Rayleigh"],
        test["L2_Exponential"],
        test["L2_Erlang2"],
        test["winnerKS"],
        test["winnerL2"],
    ]


def main() -> None:
    ensure_directories()
    gamma_all = load_double_bin(DEFAULT_ZERO_FILE)
    rvm_all = load_double_bin(DEFAULT_RVM_FILE)
    objects = compute_objects(gamma_all, rvm_all)
    N = int(objects["N"][0])
    gamma = gamma_all[:N]
    rvm = rvm_all[:N]
    d = objects["residual_exact"]
    delta = objects["delta"]
    unfolded = gamma / (2 * np.pi) * np.log(gamma / (2 * np.pi)) - gamma / (2 * np.pi) + 7 / 8

    rows = []
    nearest = {
        "nearest_zeros": model_test(np.diff(unfolded) / np.mean(np.diff(unfolded)), 20, True),
        "nearest_raw_delta": model_test(np.abs(np.diff(delta)) / np.mean(np.abs(np.diff(delta))), 50, True),
        "nearest_transformed": model_test(np.abs(np.diff(d)) / np.mean(np.abs(np.diff(d))), 50, True),
    }
    for label, result in nearest.items():
        rows.append(flatten_result(label, result))

    for lmax in L_LIST:
        zero_sample = zero_pairs(unfolded, lmax)
        raw_nn = float(np.mean(np.abs(np.diff(delta))))
        transformed_nn = float(np.mean(np.abs(np.diff(d))))
        raw_pairs = index_pairs(delta / raw_nn, lmax)
        transformed_pairs = index_pairs(d / transformed_nn, lmax)
        rows.append(flatten_result(f"pairs_L{int(lmax)}_zeros", model_test(zero_sample, lmax, False)))
        rows.append(flatten_result(f"pairs_L{int(lmax)}_raw_delta", model_test(raw_pairs, lmax, False)))
        rows.append(flatten_result(f"pairs_L{int(lmax)}_transformed", model_test(transformed_pairs, lmax, False)))

    header = [
        "sample",
        "count",
        "mean",
        "std",
        "median",
        "q90",
        "q95",
        "q99",
        "KS_Montgomery_GUE",
        "KS_Rayleigh",
        "KS_Exponential",
        "KS_Erlang2",
        "L2_Montgomery_GUE",
        "L2_Rayleigh",
        "L2_Exponential",
        "L2_Erlang2",
        "winnerKS",
        "winnerL2",
    ]
    write_csv(CSV_DIR / "odlyzko_gue_controls.csv", header, np.asarray(rows, dtype=object))
    numeric = np.asarray([[value if isinstance(value, (int, float, np.integer, np.floating)) else 0 for value in row] for row in rows], dtype=float)
    np.savez_compressed(NPZ_DIR / "odlyzko_gue_controls.npz", N=N, rows=numeric)
    write_mat_v4(MAT_DIR / "odlyzko_gue_controls.mat", {"N": np.array([N]), "rows": numeric})

    labels = [str(row[0]) for row in rows]
    rayleigh_ks = np.asarray([row[9] for row in rows], dtype=float)
    erlang_ks = np.asarray([row[11] for row in rows], dtype=float)
    bar_plot(FIGURES_DIR / "fig_odlyzko_rayleigh_ks.png", labels, rayleigh_ks, "Rayleigh KS in Odlyzko-style controls")
    bar_plot(FIGURES_DIR / "fig_odlyzko_erlang2_ks.png", labels, erlang_ks, "Erlang-2 KS in Odlyzko-style controls")

    lines = ["Odlyzko-style GUE controls", f"N = {N}", ""]
    lines.append(" ".join(header))
    for row in rows:
        lines.append(" ".join(str(value) for value in row))
    lines.extend(
        [
            "",
            "Interpretation:",
            "The unfolded zeros are checked against the standard GUE/Montgomery controls.",
            "The transformed residual is a different complex object; Rayleigh is a planar benchmark and Erlang-2 is retained only as a one-dimensional radial control.",
        ]
    )
    (TXT_DIR / "odlyzko_gue_controls.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()

