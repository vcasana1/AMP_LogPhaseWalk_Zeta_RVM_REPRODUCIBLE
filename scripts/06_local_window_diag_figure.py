#!/usr/bin/env python3
"""Generate the local window diagnostic figure with controlled layer order.

The figure compares random-walk-normalized window amplitudes for the zeta,
RVM, and zeta-RVM residual transformed terms.  The residual (green) is drawn
first and the zeta curve (red) is drawn last so that red remains visible when
the two curves overlap.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from amp_repro_config import DEFAULT_RVM_FILE, DEFAULT_ZERO_FILE, FIGURES_DIR, TXT_DIR, ensure_directories
from amp_repro_utils import compute_objects, load_double_bin


PAPER_DIR = Path("/Users/vcasana/Documents/AMP_/AMP REVIEW")
OUT_NAME = "fig_local_window_diag.png"
WINDOWS = [5, 10, 25, 100, 500, 1000]
PLOT_TERMS = 100_000
MARKERS = [10_324, 11_305, 12_357, 20_000, 59_000, 99_000]


def moving_window_q(step: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Return center indices and |window sum| / sqrt(window energy)."""
    values = np.asarray(step, dtype=np.complex128)
    if window < 1 or values.size < window:
        raise ValueError("invalid window size")
    csum = np.concatenate(([0j], np.cumsum(values)))
    esum = np.concatenate(([0.0], np.cumsum(np.abs(values) ** 2)))
    block = csum[window:] - csum[:-window]
    energy = np.sqrt(np.maximum(esum[window:] - esum[:-window], np.finfo(float).eps))
    q = np.abs(block) / energy
    centers = np.arange(0, q.size, dtype=np.float64) + 3 + (window - 1) / 2
    return centers, q


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill=(0, 0, 0), font=None) -> None:
    draw.text(xy, text, fill=fill, font=font)


def project(
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    box: tuple[int, int, int, int],
) -> list[tuple[int, int]]:
    x0, y0, x1, y1 = box
    xmin, xmax = xlim
    ymin, ymax = ylim
    px = x0 + (x - xmin) / (xmax - xmin) * (x1 - x0)
    py = y1 - (y - ymin) / (ymax - ymin) * (y1 - y0)
    return list(zip(px.astype(int), py.astype(int)))


def draw_axes(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    title: str,
    font,
    small_font,
) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, outline=(80, 80, 80), width=2)
    draw_text(draw, ((x0 + x1) // 2 - 30, y0 - 28), title, font=font)
    for frac in np.linspace(0, 1, 6):
        xx = int(x0 + frac * (x1 - x0))
        yy = int(y1 - frac * (y1 - y0))
        draw.line((xx, y0, xx, y1), fill=(225, 225, 225), width=1)
        draw.line((x0, yy, x1, yy), fill=(225, 225, 225), width=1)
        xtick = xlim[0] + frac * (xlim[1] - xlim[0])
        ytick = ylim[0] + frac * (ylim[1] - ylim[0])
        draw_text(draw, (xx - 12, y1 + 6), f"{xtick/1e4:.0f}", fill=(80, 80, 80), font=small_font)
        draw_text(draw, (x0 - 42, yy - 7), f"{ytick:.1f}", fill=(80, 80, 80), font=small_font)
    draw_text(draw, ((x0 + x1) // 2 - 8, y1 + 26), "k", font=small_font)
    draw_text(draw, (x0 - 55, y0 + 10), "randomExcess", font=small_font)
    draw_text(draw, (x1 - 35, y1 + 26), "x10^4", fill=(80, 80, 80), font=small_font)


def draw_legend(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], font) -> None:
    x0, y0, x1, _y1 = box
    lx = x1 - 145
    ly = y0 + 18
    draw.rectangle((lx - 12, ly - 12, lx + 125, ly + 74), fill=(255, 255, 255), outline=(80, 80, 80))
    entries = [("Zeta", (255, 0, 0)), ("RVM", (0, 130, 255)), ("Diff", (0, 150, 0))]
    for idx, (label, color) in enumerate(entries):
        yy = ly + idx * 24
        draw.line((lx, yy, lx + 34, yy), fill=color, width=3)
        draw_text(draw, (lx + 42, yy - 8), label, font=font)


def draw_marker(draw: ImageDraw.ImageDraw, box, xlim, ylim, xpos: float, style_idx: int) -> None:
    x0, y0, x1, y1 = box
    if xpos < xlim[0] or xpos > xlim[1]:
        return
    xx = int(x0 + (xpos - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0))
    patterns = [
        (10, 6),
        (2, 5),
        (16, 7),
        (2, 5),
        (16, 7),
        (2, 5),
    ]
    dash, gap = patterns[style_idx % len(patterns)]
    y = y0
    while y < y1:
        draw.line((xx, y, xx, min(y + dash, y1)), fill=(80, 80, 80), width=2)
        y += dash + gap


def draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    window: int,
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    font,
    small_font,
) -> None:
    xlim = (0.0, float(PLOT_TERMS))
    y_max = max(float(np.nanmax(values[1])) for values in series.values())
    y_max = max(2.0, min(y_max * 1.08, 16.0))
    ylim = (0.0, y_max)
    draw_axes(draw, box, xlim, ylim, f"W = {window}", font, small_font)
    for idx, marker in enumerate(MARKERS):
        draw_marker(draw, box, xlim, ylim, marker, idx)

    # Draw Diff first and Zeta last. This keeps red visible over green.
    order = [
        ("Diff", (0, 150, 0), 2),
        ("RVM", (0, 130, 255), 2),
        ("Zeta", (255, 0, 0), 3),
    ]
    for label, color, width in order:
        x, y = series[label]
        keep = x <= PLOT_TERMS
        points = project(x[keep], y[keep], xlim, ylim, box)
        if len(points) > 1:
            draw.line(points, fill=color, width=width)
    draw_legend(draw, box, small_font)


def main() -> None:
    ensure_directories()
    gamma_all = load_double_bin(DEFAULT_ZERO_FILE)
    rvm_all = load_double_bin(DEFAULT_RVM_FILE)
    obj = compute_objects(gamma_all, rvm_all)
    steps = {
        "Zeta": obj["zeta"],
        "RVM": obj["rvm_term"],
        "Diff": obj["residual_exact"],
    }

    image = Image.new("RGB", (1800, 1450), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("Arial.ttf", 18)
        small_font = ImageFont.truetype("Arial.ttf", 15)
        title_font = ImageFont.truetype("Arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    draw_text(draw, (620, 18), "|B_W| relative to random-window scale", font=title_font)
    boxes = [
        (70, 80, 855, 450),
        (970, 80, 1755, 450),
        (70, 540, 855, 910),
        (970, 540, 1755, 910),
        (70, 1000, 855, 1370),
        (970, 1000, 1755, 1370),
    ]

    summary_lines = [
        "Local window diagnostic figure",
        f"N = {int(obj['N'][0])}",
        f"Plotted terms = {PLOT_TERMS}",
        "Layer order = Diff first, RVM second, Zeta last",
        "This keeps the red zeta curve visible over the green residual curve.",
    ]
    for box, window in zip(boxes, WINDOWS):
        panel_series = {label: moving_window_q(step, window) for label, step in steps.items()}
        draw_panel(draw, box, window, panel_series, font, small_font)
        for label in ["Zeta", "RVM", "Diff"]:
            _x, q = panel_series[label]
            summary_lines.append(f"W={window} {label} maxQ={float(np.max(q)):.12g} meanQ={float(np.mean(q)):.12g}")

    figure_path = FIGURES_DIR / OUT_NAME
    paper_path = PAPER_DIR / OUT_NAME
    image.save(figure_path)
    image.save(paper_path)
    (TXT_DIR / "local_window_diag_figure.txt").write_text("\n".join(summary_lines) + "\n")
    print(f"Saved {figure_path}")
    print(f"Saved {paper_path}")
    print(f"Saved {TXT_DIR / 'local_window_diag_figure.txt'}")


if __name__ == "__main__":
    main()
