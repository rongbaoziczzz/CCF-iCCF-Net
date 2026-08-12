# -*- coding: utf-8 -*-
"""Render a code-faithful architecture figure for Unified CCF-iCCF-Net."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
IMAGE_PATH = ROOT / "数据" / "teaimage" / "0815experiment" / "1-1-1.bmp"
SPECTRUM_PATH = ROOT / "数据" / "光谱" / "2025.08.15" / "1-CK-1.xlsx"

C = {
    "ink": "#202A34",
    "muted": "#667482",
    "line": "#A9B7C5",
    "grid": "#DCE4EC",
    "panel": "#FAFCFD",
    "blue": "#2468A2",
    "blue2": "#6FA5D2",
    "blue_fill": "#EAF2FA",
    "teal": "#14826D",
    "teal2": "#62B7A5",
    "teal_fill": "#E8F5F1",
    "amber": "#D18713",
    "amber_fill": "#FFF3D2",
    "coral": "#BC554D",
    "coral_fill": "#FBEAE8",
    "gray_fill": "#F0F4F7",
    "white": "#FFFFFF",
}


def rounded(ax, x, y, w, h, text="", *, fc="white", ec=None, lw=1.0,
            fs=6.2, weight="normal", radius=0.28, ls="-", z=3,
            color=None, ha="center"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.10,rounding_size={radius}",
        facecolor=fc, edgecolor=ec or C["line"], linewidth=lw,
        linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.35
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs,
                color=color or C["ink"], weight=weight, linespacing=1.15,
                zorder=z + 2)
    return patch


def arrow(ax, a, b, *, color=None, lw=1.05, rad=0.0, ls="-", z=8,
          head=True):
    style = "-|>" if head else "-"
    p = FancyArrowPatch(
        a, b, arrowstyle=style, mutation_scale=8.5,
        connectionstyle=f"arc3,rad={rad}", linewidth=lw,
        linestyle=ls, color=color or C["ink"], zorder=z,
        shrinkA=1.2, shrinkB=1.2,
    )
    ax.add_patch(p)
    return p


def panel(ax, x, y, w, h, letter, title, accent):
    rounded(ax, x, y, w, h, fc=C["white"], ec="#C5D1DC", lw=1.0,
            radius=0.35, z=0)
    ax.text(x + 1.1, y + h - 1.0, letter, fontsize=11.5, weight="bold",
            color=accent, va="top")
    ax.text(x + 3.3, y + h - 1.05, title, fontsize=9.3, weight="bold",
            color=C["ink"], va="top")


def zone(ax, x, y, w, h, title, color, fill):
    rounded(ax, x, y, w, h, fc=fill, ec=color, lw=1.15, radius=0.38, z=1)
    ax.text(x + 0.7, y + h - 0.65, title, fontsize=7.2, weight="bold",
            color=color, va="top", zorder=5)


def feature_stack(ax, x, y, w, h, color, n=4, label=None, vertical=False):
    for k in range(n - 1, -1, -1):
        dx = 0.22 * k
        dy = 0.16 * k
        rect = Rectangle(
            (x + dx, y + dy), w, h,
            facecolor="white" if k else color,
            edgecolor=color, linewidth=0.75, alpha=0.28 if k else 0.78,
            zorder=4 + (n - k),
        )
        ax.add_patch(rect)
        if vertical and k == 0:
            for t in np.linspace(0.18, 0.82, 4):
                ax.plot([x + 0.15, x + w - 0.15], [y + h * t, y + h * t],
                        color="white", lw=0.55, alpha=0.8, zorder=9)
    if label:
        ax.text(x + w / 2 + 0.25, y - 0.35, label, ha="center", va="top",
                fontsize=5.5, color=C["muted"], zorder=10)


def mlp_nodes(ax, x, y, widths, color, labels=None, scale=0.22):
    xs = []
    cursor = x
    for i, count in enumerate(widths):
        shown = min(count, 5)
        yy = np.linspace(y - scale * (shown - 1), y + scale * (shown - 1), shown)
        for py in yy:
            ax.add_patch(Circle((cursor, py), scale * 0.38, facecolor="white",
                                edgecolor=color, linewidth=0.75, zorder=7))
        xs.append((cursor, yy))
        cursor += 1.25
    for (x1, ys1), (x2, ys2) in zip(xs[:-1], xs[1:]):
        for y1 in ys1:
            for y2 in ys2:
                ax.plot([x1, x2], [y1, y2], color=color, alpha=0.16,
                        lw=0.38, zorder=5)
    if labels:
        for (px, _), lab in zip(xs, labels):
            ax.text(px, y - 1.15, lab, ha="center", va="top", fontsize=5.0,
                    color=C["muted"])


def attention_icon(ax, x, y, color, cross=False, scale=1.0):
    left_y = [y + 1.2 * scale, y, y - 1.2 * scale]
    right_y = left_y if not cross else list(reversed(left_y))
    for py in left_y:
        ax.add_patch(Circle((x, py), 0.18 * scale, facecolor="white",
                            edgecolor=color, linewidth=0.9, zorder=8))
    for py in right_y:
        ax.add_patch(Circle((x + 2.2 * scale, py), 0.18 * scale,
                            facecolor=color, edgecolor=color, linewidth=0.9,
                            zorder=8))
    for i, py in enumerate(left_y):
        targets = right_y if not cross else [right_y[i], right_y[(i + 1) % 3]]
        for qy in targets:
            ax.plot([x + 0.2 * scale, x + 2.0 * scale], [py, qy],
                    color=color, alpha=0.38, lw=0.65, zorder=6)
    for k in range(4):
        ax.add_patch(Circle((x + 0.35 * k + 0.55, y + 1.85 * scale),
                            0.11 * scale, facecolor=color, edgecolor="none",
                            alpha=0.45 + 0.12 * k, zorder=9))


def gate_icon(ax, x, y, color, labels=("I", "S", "F"), scale=1.0):
    tri = Polygon(
        [[x, y + 1.25 * scale], [x, y - 1.25 * scale],
         [x + 2.0 * scale, y]],
        closed=True, facecolor="white", edgecolor=color, linewidth=1.0,
        zorder=7,
    )
    ax.add_patch(tri)
    for idx, label in enumerate(labels):
        py = y + (0.75 - idx * 0.75) * scale
        ax.text(x + 0.42 * scale, py, label, fontsize=4.6, color=color,
                ha="center", va="center", weight="bold", zorder=9)
    ax.text(x + 2.22 * scale, y, "Σ", fontsize=7.0, color=color,
            ha="left", va="center", weight="bold", zorder=9)


def load_leaf():
    image = Image.open(IMAGE_PATH).convert("RGB")
    pixels = np.asarray(image)
    foreground = np.any(pixels < 245, axis=2)
    if foreground.any():
        ys, xs = np.where(foreground)
        pad = max(8, int(0.04 * max(image.size)))
        image = image.crop((max(0, int(xs.min()) - pad),
                            max(0, int(ys.min()) - pad),
                            min(image.width, int(xs.max()) + pad),
                            min(image.height, int(ys.max()) + pad)))
    return np.asarray(image)


def load_spectrum():
    frame = pd.read_excel(SPECTRUM_PATH)
    refl = [col for col in frame.columns if "反射率" in str(col)]
    if refl:
        values = frame[refl].apply(pd.to_numeric, errors="coerce").mean(axis=1).to_numpy(float)
        wave = pd.to_numeric(frame.iloc[:, 0], errors="coerce").to_numpy(float)
    else:
        raw = pd.read_excel(SPECTRUM_PATH, header=None)
        wave = pd.to_numeric(raw.iloc[:, 0], errors="coerce").to_numpy(float)
        values = pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(float)
    valid = np.isfinite(wave) & np.isfinite(values)
    return wave[valid], values[valid]


def draw_inputs(ax):
    leaf = load_leaf()
    ax.imshow(leaf, extent=(2.7, 10.6, 50.0, 56.5), zorder=3, aspect="auto")
    rounded(ax, 2.3, 49.6, 8.7, 7.3, fc="none", ec=C["blue"], lw=1.0,
            radius=0.25, z=5)
    ax.text(6.65, 57.15, "RGB image", ha="center", va="bottom", fontsize=6.4,
            weight="bold", color=C["blue"])

    wave, values = load_spectrum()
    xx = 2.8 + 7.8 * (wave - wave.min()) / max(np.ptp(wave), 1e-8)
    yy = 43.8 + 3.2 * (values - values.min()) / max(np.ptp(values), 1e-8)
    rounded(ax, 2.3, 43.1, 8.7, 4.5, fc="#FCFEFF", ec=C["teal"], lw=1.0,
            radius=0.25, z=2)
    ax.plot(xx, yy, color=C["teal"], lw=1.15, zorder=6)
    ax.text(6.65, 42.75, "Reflectance  R(λ)", ha="center", va="top",
            fontsize=6.0, color=C["teal"], weight="bold")

    rounded(ax, 2.3, 38.8, 8.7, 2.7, "d ∈ {0,1}\ncold / hot",
            fc=C["gray_fill"], ec=C["muted"], fs=5.8, weight="bold")
    rounded(ax, 2.3, 34.8, 8.7, 2.6, "Weather vector  w ∈ ℝ⁴",
            fc=C["amber_fill"], ec=C["amber"], fs=5.8, weight="bold")
    vals = [0.25, 0.70, 0.42, 0.83]
    for i, val in enumerate(vals):
        ax.add_patch(Rectangle((2.9 + i * 1.75, 35.25), 1.25, 0.45,
                               facecolor=C["amber"], edgecolor="none",
                               alpha=0.25 + 0.65 * val, zorder=8))


def draw_overall(ax):
    draw_inputs(ax)
    ax.text(6.6, 59.1, "Domain inputs", ha="center", fontsize=7.2,
            color=C["ink"], weight="bold")

    zone(ax, 14.0, 47.6, 34.5, 11.4, "CCF expert  |  target-adaptive fusion", C["blue"], C["blue_fill"])
    feature_stack(ax, 16.0, 51.0, 3.6, 3.5, C["blue2"], label="2D CNN + CBAM")
    feature_stack(ax, 21.7, 52.0, 4.0, 1.7, C["teal2"], label="1D CNN + SE", vertical=True)
    mlp_nodes(ax, 28.0, 52.8, [1, 4, 3], C["muted"], ["1", "32", "16"], scale=0.20)
    arrow(ax, (31.1, 52.8), (33.0, 52.8), color=C["blue"])
    attention_icon(ax, 33.1, 52.8, C["blue"], cross=False, scale=0.82)
    ax.text(34.0, 56.0, "3 tokens · 4-head self-attention", fontsize=5.4,
            color=C["blue"], ha="center", weight="bold")
    gate_icon(ax, 39.5, 52.8, C["amber"], ("I", "S", "d"), scale=0.86)
    rounded(ax, 44.0, 50.2, 3.5, 5.2, "5 heads\nμCCF ∈ ℝ⁵",
            fc="white", ec=C["blue"], fs=5.7, weight="bold")
    arrow(ax, (41.7, 52.8), (44.0, 52.8), color=C["blue"])

    zone(ax, 14.0, 35.0, 34.5, 11.3, "iCCF expert  |  uncertainty-aware mixture of experts", C["teal"], C["teal_fill"])
    feature_stack(ax, 15.8, 38.3, 3.5, 3.5, C["blue2"], label="2D CNN")
    feature_stack(ax, 21.3, 39.2, 4.2, 1.7, C["teal2"], label="TCN d=1,2,4", vertical=True)
    attention_icon(ax, 27.5, 40.0, C["teal"], cross=True, scale=0.75)
    ax.text(28.35, 43.0, "2-token cross-attention", fontsize=5.3,
            color=C["teal"], ha="center", weight="bold")
    for j, lab in enumerate(("image", "spectral", "fusion")):
        rounded(ax, 33.0, 42.1 - 2.15 * j, 4.5, 1.55, lab,
                fc="white", ec=C["teal"], fs=5.0, weight="bold")
    gate_icon(ax, 38.7, 40.0, C["amber"], scale=0.78)
    rounded(ax, 43.0, 37.2, 4.5, 5.6, "5 × (μ, log σ²)\nπ-weighted mixture",
            fc="white", ec=C["teal"], fs=5.5, weight="bold")
    arrow(ax, (40.8, 40.0), (43.0, 40.0), color=C["teal"])

    # Input fan-out to both experts.
    for sy, ty, col in [(53.2, 53.5, C["blue"]), (45.2, 52.6, C["teal"]),
                        (40.1, 51.3, C["muted"])]:
        arrow(ax, (11.0, sy), (14.0, ty), color=col, lw=0.95)
    for sy, ty, col in [(53.2, 42.0, C["blue"]), (45.2, 40.0, C["teal"]),
                        (40.1, 37.2, C["muted"])]:
        arrow(ax, (11.0, sy), (14.0, ty), color=col, lw=0.95, rad=0.05)

    zone(ax, 51.0, 49.4, 15.0, 9.6, "Weather-conditioned caffeine head", C["amber"], C["amber_fill"])
    mlp_nodes(ax, 53.0, 54.1, [4, 5, 1], C["amber"], ["4", "16", "1"], scale=0.18)
    ax.text(55.3, 51.0, "LN · GELU · Dropout .15", fontsize=5.2,
            color=C["muted"], ha="center")
    ax.text(61.2, 54.0, "0.20 tanh(Δc)", fontsize=5.8, color=C["amber"],
            weight="bold", ha="center")
    ax.add_patch(Circle((64.3, 54.0), 0.55, facecolor="white",
                        edgecolor=C["amber"], linewidth=1.2, zorder=9))
    ax.text(64.3, 54.0, "+", ha="center", va="center", fontsize=8,
            color=C["amber"], weight="bold", zorder=10)
    ax.plot([11.0, 12.2, 12.2, 50.3, 50.3],
            [36.1, 36.1, 33.9, 33.9, 53.9],
            color=C["amber"], lw=1.0, zorder=7)
    arrow(ax, (50.3, 53.9), (51.0, 54.1), color=C["amber"], lw=1.0)
    arrow(ax, (59.4, 54.1), (63.7, 54.0), color=C["amber"])
    arrow(ax, (47.5, 52.8), (63.7, 54.0), color=C["blue"], rad=-0.05)

    zone(ax, 51.0, 35.0, 15.0, 12.8, "Fixed task router", C["coral"], C["coral_fill"])
    route_rows = [
        (44.7, "Amino", "CCF", C["blue"]),
        (42.7, "Caffeine", "CCF + weather", C["amber"]),
        (40.7, "Water", "iCCF", C["teal"]),
        (38.7, "Chlorophyll", "iCCF", C["teal"]),
        (36.7, "Polyphenols", "CCF", C["blue"]),
    ]
    for py, target, source, col in route_rows:
        ax.add_patch(Circle((52.6, py), 0.22, facecolor=col, edgecolor="white",
                            linewidth=0.5, zorder=9))
        ax.text(53.2, py, target, fontsize=5.25, color=C["ink"], va="center")
        ax.text(64.9, py, source, fontsize=5.0, color=col, ha="right",
                va="center", weight="bold")
    arrow(ax, (48.5, 40.0), (51.0, 40.4), color=C["teal"])
    arrow(ax, (48.5, 52.8), (51.0, 44.6), color=C["blue"], rad=0.08)
    arrow(ax, (64.3, 53.4), (65.1, 42.7), color=C["amber"], rad=0.12)

    zone(ax, 68.0, 42.2, 10.0, 9.3, "Bounded affine", C["coral"], C["coral_fill"])
    rounded(ax, 69.3, 46.4, 7.4, 2.5, "ŷ = μroute ⊙ (1+0.1 tanh s) + b",
            fc="white", ec=C["coral"], fs=5.2, weight="bold")
    ax.text(73.0, 44.3, "five direct predictions", fontsize=5.2,
            color=C["coral"], ha="center", weight="bold")
    arrow(ax, (66.0, 41.4), (68.0, 46.5), color=C["coral"], rad=-0.10)

    labels = ["Free amino acids", "Caffeine", "Water extract", "Chlorophyll", "Tea polyphenols"]
    ys = [56.0, 52.5, 49.0, 45.5, 42.0]
    for py, label in zip(ys, labels):
        rounded(ax, 81.0, py - 1.15, 10.8, 2.25, label,
                fc="white", ec=C["coral"], fs=5.6, weight="bold")
        arrow(ax, (78.0, 46.8), (81.0, py), color=C["coral"], lw=0.80,
              rad=0.08 * (py - 49.0) / 3.5)

    rounded(ax, 81.0, 36.4, 16.2, 3.2,
            "Derived after direct outputs\nphenol/amino = ŷpolyphenols / ŷamino",
            fc=C["gray_fill"], ec=C["muted"], fs=5.5, weight="bold")
    arrow(ax, (86.4, 40.9), (88.0, 39.6), color=C["muted"], lw=0.85)
    arrow(ax, (91.8, 54.9), (95.8, 38.0), color=C["muted"], lw=0.75, rad=0.14)

    rounded(ax, 68.0, 35.2, 10.0, 4.6,
            "OOF batch offset on 5 outputs\nŷbatch = ŷ + 0.5 Δbatch\nbefore ratio; not a neural layer",
            fc="white", ec=C["amber"], lw=1.0, fs=5.2, weight="bold", ls="--")
    arrow(ax, (73.0, 42.2), (73.0, 39.8), color=C["amber"], ls="--")
    arrow(ax, (78.0, 37.5), (81.0, 37.9), color=C["amber"], ls="--")


def draw_ccf_detail(ax):
    ax.text(3.0, 29.8, "Three encoders produce structured neural tensors", fontsize=6.5,
            color=C["blue"], weight="bold")
    # Image encoder lane.
    ax.text(3.0, 26.9, "IMAGE", fontsize=5.5, color=C["blue"], weight="bold")
    feature_stack(ax, 7.2, 25.5, 2.7, 2.7, C["blue2"], label="96×96")
    arrow(ax, (10.4, 26.8), (12.0, 26.8), color=C["blue"])
    feature_stack(ax, 12.1, 25.7, 2.0, 2.2, C["blue2"], n=3, label="Conv 3→12")
    arrow(ax, (14.7, 26.8), (16.2, 26.8), color=C["blue"])
    rounded(ax, 16.2, 25.3, 5.6, 3.0, "DW-Res-CBAM ×2\n12→24→48",
            fc=C["blue_fill"], ec=C["blue"], fs=5.2, weight="bold")
    arrow(ax, (17.0, 25.3), (21.0, 25.3), color=C["blue"], rad=0.30, lw=0.75)
    arrow(ax, (21.8, 26.8), (23.0, 26.8), color=C["blue"])
    rounded(ax, 23.0, 25.5, 4.6, 2.6, "GAP · FC\n48→32",
            fc="white", ec=C["blue"], fs=5.1, weight="bold")

    # Spectral encoder lane.
    ax.text(3.0, 21.0, "SPECTRUM", fontsize=5.5, color=C["teal"], weight="bold")
    xs = np.linspace(7.2, 10.0, 45)
    for k, off in enumerate((0.7, 0.0, -0.7)):
        yy = 21.0 + off + 0.28 * np.sin(xs * (1.7 + 0.25 * k))
        ax.plot(xs, yy, color=[C["teal"], C["teal2"], C["muted"]][k], lw=0.85)
    ax.text(8.6, 19.7, "SNV, d¹, d²", fontsize=5.0, color=C["muted"], ha="center")
    arrow(ax, (10.3, 21.0), (12.0, 21.0), color=C["teal"])
    feature_stack(ax, 12.1, 20.1, 2.0, 1.8, C["teal2"], n=3, label="Conv1D")
    arrow(ax, (14.7, 21.0), (16.2, 21.0), color=C["teal"])
    rounded(ax, 16.2, 19.5, 5.6, 3.0, "Residual-SE ×2\n12→24→48",
            fc=C["teal_fill"], ec=C["teal"], fs=5.2, weight="bold")
    arrow(ax, (17.0, 19.5), (21.0, 19.5), color=C["teal"], rad=0.30, lw=0.75)
    arrow(ax, (21.8, 21.0), (23.0, 21.0), color=C["teal"])
    rounded(ax, 23.0, 19.7, 4.6, 2.6, "GAP · FC\n48→32",
            fc="white", ec=C["teal"], fs=5.1, weight="bold")

    # Context lane.
    ax.text(3.0, 15.3, "DRYING", fontsize=5.5, color=C["muted"], weight="bold")
    ax.add_patch(Circle((8.0, 15.3), 0.55, facecolor=C["gray_fill"],
                        edgecolor=C["muted"], linewidth=1.0))
    ax.text(8.0, 15.3, "d", ha="center", va="center", fontsize=6.0,
            color=C["muted"], weight="bold")
    arrow(ax, (8.6, 15.3), (11.3, 15.3), color=C["muted"])
    mlp_nodes(ax, 12.0, 15.3, [1, 5, 4], C["muted"], ["1", "32", "16"], scale=0.18)

    # Fusion graph.
    rounded(ax, 29.2, 13.3, 5.0, 15.2, "", fc="#F7FAFC", ec=C["grid"], lw=0.8)
    ax.text(31.7, 27.8, "Linear projections", fontsize=5.4, color=C["muted"],
            ha="center", weight="bold")
    for py, lab, col in [(25.9, "zi 32→40", C["blue"]),
                         (21.0, "zs 32→40", C["teal"]),
                         (15.4, "zd 16→40", C["muted"])]:
        feature_stack(ax, 30.2, py - 0.8, 2.2, 1.5, col, n=2, label=lab, vertical=True)
    for a, b, col in [((27.6, 26.8), (29.2, 25.9), C["blue"]),
                      ((27.6, 21.0), (29.2, 21.0), C["teal"]),
                      ((15.1, 15.3), (29.2, 15.4), C["muted"])]:
        arrow(ax, a, b, color=col)

    arrow(ax, (34.2, 21.0), (35.5, 21.0), color=C["blue"])
    attention_icon(ax, 35.6, 21.0, C["blue"], scale=0.78)
    ax.text(36.45, 24.3, "4-head self-attention", fontsize=5.2,
            color=C["blue"], ha="center", weight="bold")
    rounded(ax, 39.3, 17.0, 7.2, 8.0, "", fc=C["amber_fill"], ec=C["amber"], lw=1.0)
    ax.text(42.9, 24.3, "Five target-specific gates", fontsize=5.3,
            color=C["amber"], ha="center", weight="bold")
    for j in range(5):
        yy = 22.9 - j * 1.25
        for k, col in enumerate((C["blue"], C["teal"], C["muted"])):
            ax.add_patch(Circle((40.2 + k * 0.65, yy), 0.12,
                                facecolor=col, edgecolor="none", alpha=0.85))
        ax.plot([42.1, 43.0], [yy, yy], color=C["amber"], lw=0.7)
        ax.add_patch(Circle((43.25, yy), 0.16, facecolor=C["amber"], edgecolor="none"))
        ax.text(44.0, yy, f"g{j+1} → h{j+1}", fontsize=4.7, color=C["ink"], va="center")
    arrow(ax, (37.9, 21.0), (39.3, 21.0), color=C["amber"])
    ax.text(39.4, 14.1, "ht: concat[weighted attention, mean token] → 80→40",
            fontsize=5.1, color=C["muted"], ha="left")


def draw_iccf_detail(ax):
    ax.text(52.0, 29.8, "Spectral context, cross-attention and probabilistic expert mixing",
            fontsize=6.5, color=C["teal"], weight="bold")

    # Dilated TCN mechanics.
    rounded(ax, 52.0, 20.5, 15.7, 7.8, "", fc=C["teal_fill"], ec=C["teal"], lw=1.0)
    ax.text(52.8, 27.5, "Spectral TCN", fontsize=6.0, color=C["teal"], weight="bold")
    xs = np.linspace(53.5, 65.8, 13)
    base_y = 22.0
    for px in xs:
        ax.add_patch(Circle((px, base_y), 0.10, facecolor=C["teal"], edgecolor="none"))
    for row, dilation in enumerate((1, 2, 4)):
        yy = base_y + 1.35 * (row + 1)
        for px in xs:
            ax.add_patch(Circle((px, yy), 0.10, facecolor=C["teal2"], edgecolor="none"))
        step = dilation
        for i in range(0, len(xs) - step):
            if i % max(step, 2) == 0:
                ax.plot([xs[i], xs[i + step]], [yy - 1.1, yy], color=C["teal"],
                        alpha=0.45, lw=0.65)
        ax.text(66.4, yy, f"d={dilation}", fontsize=4.8, color=C["teal"], va="center")
    ax.text(59.8, 20.9, "Conv 3→16→32  ·  residual SE  ·  GAP→32",
            fontsize=5.0, color=C["muted"], ha="center")

    # Modality dropout and cross attention.
    rounded(ax, 69.0, 20.5, 10.8, 7.8, "", fc="#F7FAFC", ec=C["grid"], lw=0.9)
    ax.text(74.4, 27.5, "Cross-modal tokens", fontsize=5.8, color=C["teal"],
            ha="center", weight="bold")
    feature_stack(ax, 70.0, 23.8, 2.0, 1.8, C["blue2"], n=2, label="image 32→40")
    feature_stack(ax, 76.6, 23.8, 2.0, 1.8, C["teal2"], n=2, label="TCN 32→40")
    attention_icon(ax, 72.5, 22.2, C["teal"], cross=True, scale=0.72)
    ax.text(74.1, 20.9, "4 heads · reversed K/V · dropout .10",
            fontsize=4.8, color=C["muted"], ha="center")
    ax.text(69.6, 26.5, "modality\ndropout .15", fontsize=4.7, color=C["coral"],
            ha="left", va="center", weight="bold")

    # Three experts.
    rounded(ax, 81.1, 20.5, 16.0, 7.8, "", fc=C["amber_fill"], ec=C["amber"], lw=1.0)
    ax.text(89.1, 27.5, "Target-wise three-expert mixture", fontsize=5.8,
            color=C["amber"], ha="center", weight="bold")
    ax.add_patch(Circle((80.35, 26.0), 0.25, facecolor=C["gray_fill"],
                        edgecolor=C["muted"], linewidth=0.8, zorder=9))
    ax.text(80.35, 26.0, "d", ha="center", va="center", fontsize=4.5,
            color=C["muted"], weight="bold", zorder=10)
    ax.text(80.35, 25.35, "MLP→16", ha="center", va="top", fontsize=4.2,
            color=C["muted"])
    arrow(ax, (80.62, 26.0), (81.1, 26.0), color=C["muted"], lw=0.8)
    expert_y = [25.6, 23.8, 22.0]
    for py, lab, dim, col in zip(expert_y, ("Image expert", "Spectral expert", "Fusion expert"),
                                 ("48→24→2", "48→24→2", "96→24→2"),
                                 (C["blue"], C["teal"], C["coral"])):
        rounded(ax, 82.0, py - 0.55, 5.4, 1.15, lab, fc="white", ec=col,
                fs=4.7, weight="bold")
        ax.text(88.0, py, dim, fontsize=4.7, color=C["muted"], va="center")
        ax.text(91.0, py, "μe", fontsize=5.0, color=col, va="center", weight="bold")
        ax.text(93.2, py, "log σ²e", fontsize=4.8, color=col, va="center", weight="bold")
    gate_icon(ax, 88.2, 20.9, C["amber"], scale=0.48)
    ax.text(94.5, 20.9, "πt = softmax(80→48→3)", fontsize=4.6,
            color=C["amber"], ha="center", weight="bold")

    # Probabilistic aggregation and routing note.
    rounded(ax, 52.0, 13.2, 27.8, 5.7, "", fc="white", ec=C["teal"], lw=1.0)
    ax.text(52.8, 18.1, "Heteroscedastic aggregation", fontsize=5.8,
            color=C["teal"], weight="bold")
    ax.text(54.0, 16.3, "μt = Σe πt,e μt,e", fontsize=7.0, color=C["ink"], weight="bold")
    ax.text(65.0, 16.3, "σ²t = Σe πt,e(σ²t,e + μ²t,e) − μ²t",
            fontsize=6.2, color=C["ink"], weight="bold")
    ax.text(54.0, 14.5, "five means + five log-variances; unified router retains uncertainty for water extract and chlorophyll",
            fontsize=5.0, color=C["muted"])

    rounded(ax, 81.1, 13.2, 16.0, 5.7,
            "Selected in unified model\nWater extract:  μiCCF, log σ²iCCF\nChlorophyll:     μiCCF, log σ²iCCF",
            fc=C["teal_fill"], ec=C["teal"], fs=5.3, weight="bold", ha="left")
    arrow(ax, (89.1, 20.5), (89.1, 18.9), color=C["teal"])


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(18, 9.6), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(9.3, 64)
    ax.axis("off")

    ax.text(2.0, 63.0, "Unified CCF–iCCF-Net: code-faithful dual-expert architecture",
            fontsize=15.5, weight="bold", color=C["ink"], va="top")
    ax.text(98.0, 62.8, "Image · spectrum · drying code · compressed weather",
            fontsize=7.6, color=C["muted"], ha="right", va="top")

    panel(ax, 1.2, 33.1, 97.6, 28.0, "A", "Unified forward architecture", C["blue"])
    draw_overall(ax)
    panel(ax, 1.2, 11.2, 47.8, 20.7, "B", "CCF expert — gated three-token fusion", C["blue"])
    draw_ccf_detail(ax)
    panel(ax, 50.0, 11.2, 48.8, 20.7, "C", "iCCF expert — TCN, cross-attention and uncertainty", C["teal"])
    draw_iccf_detail(ax)

    ax.text(
        2.0, 9.62,
        "Solid paths are neural operations; dashed amber paths are post-hoc calibration. "
        "BN, batch normalization; LN, layer normalization; GAP, global average pooling; "
        "SE, squeeze-excitation; CBAM, convolutional block attention module; TCN, temporal convolutional network. "
        "Cold/hot assays remain independent rows.",
        ha="left", va="bottom", fontsize=5.4, color=C["muted"], zorder=20,
    )

    outputs = {
        "png": OUT / "CCF-iCCF_实际网络结构图.png",
        "svg": OUT / "CCF-iCCF_实际网络结构图.svg",
        "pdf": OUT / "CCF-iCCF_实际网络结构图.pdf",
        "tiff": OUT / "CCF-iCCF_实际网络结构图.tiff",
        "png_600dpi": OUT / "CCF-iCCF_实际网络结构参考图_600dpi.png",
        "tiff_600dpi": OUT / "CCF-iCCF_实际网络结构参考图_600dpi.tiff",
    }
    fig.savefig(outputs["png"], dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(outputs["svg"], facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(outputs["pdf"], facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(outputs["tiff"], dpi=300, facecolor="white", bbox_inches="tight",
                pad_inches=0.05, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(outputs["png_600dpi"], dpi=600, facecolor="white",
                bbox_inches="tight", pad_inches=0.05)
    fig.savefig(outputs["tiff_600dpi"], dpi=600, facecolor="white",
                bbox_inches="tight", pad_inches=0.05,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    for path in outputs.values():
        print(path)


if __name__ == "__main__":
    main()
