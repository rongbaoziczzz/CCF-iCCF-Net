# -*- coding: utf-8 -*-
"""Render Figure 6 panels as independent, large-text publication figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image

from render_figure6_from_exports import (
    DATA_DIR,
    HERE,
    RESULT_DIR,
    HERO_TARGETS,
    ROUTE_COLORS,
    TARGET_COLORS,
    TARGET_ROUTE,
    TARGET_SHORT,
    TARGETS,
    normalized,
    smooth1d,
    smooth2d,
)


OUT = DATA_DIR / "Figure6_abc独立原始图"
WORK_ROOT = HERE.parents[1]
TREATMENT_TO_IMAGE_INDEX = {
    "CK": 1, "An": 2, "CA": 3, "AS": 4,
    "KH": 5, "KH+An": 6, "KH+CA": 7, "KH+AS": 8,
}


def configure_large_text() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 10.0,
        "axes.titlesize": 12.0,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })


def load_exports() -> dict[str, object]:
    packed = np.load(DATA_DIR / "checkpoint_attribution_arrays.npz", allow_pickle=True)
    selected = pd.read_csv(DATA_DIR / "representative_sample_metadata.csv")
    sample_id = str(selected["sample_id"].iloc[0])
    sample_ids = packed["sample_ids"].astype(str)
    return {
        "packed": packed,
        "wavelength": packed["wavelength"].astype(float),
        "spectral_attr": packed["fold_spectral_absolute_ig"].astype(float),
        "stability": packed["stability"].astype(float),
        "sample_id": sample_id,
        "sample_position": int(np.flatnonzero(sample_ids == sample_id)[0]),
        "selected": selected.set_index("target"),
        "spectrum": pd.read_csv(DATA_DIR / "representative_spectrum_and_attribution.csv"),
        "rgb": np.asarray(Image.open(DATA_DIR / "representative_rgb.png").convert("RGB"), dtype=float) / 255.0,
        "image_attr": {target: packed[f"image_ig_{target}"].astype(float) for target in HERO_TARGETS},
        "metrics": pd.read_csv(RESULT_DIR / "summary_metrics.csv").set_index("target"),
    }


def display_crop(rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    foreground = np.any(rgb < 0.965, axis=2)
    ys, xs = np.where(foreground)
    pad = 2
    top, bottom = max(0, ys.min() - pad), min(rgb.shape[0], ys.max() + pad + 1)
    left, right = max(0, xs.min() - pad), min(rgb.shape[1], xs.max() + pad + 1)
    return rgb[top:bottom, left:right], (top, bottom, left, right)


def load_original_aspect_image(
    sample_id: str,
    image_attr: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Map square model-input attributions back to the original BMP geometry."""
    source_id, replicate, _drying = sample_id.rsplit("-", 2)
    experiment, treatment = source_id.split("-", 1)
    image_index = TREATMENT_TO_IMAGE_INDEX[treatment]
    filename = f"{experiment}-{image_index}-{replicate}.bmp"
    path = next((WORK_ROOT / "数据" / "teaimage").rglob(filename))
    original_uint8 = np.asarray(Image.open(path).convert("RGB"))
    original = original_uint8.astype(float) / 255.0

    # Reproduce the exact pre-resize crop used by the trained model.
    model_foreground = np.any(original_uint8 < 245, axis=2)
    model_ys, model_xs = np.where(model_foreground)
    pad = max(8, int(0.04 * max(original_uint8.shape[:2])))
    model_left = max(0, int(model_xs.min()) - pad)
    model_right = min(original_uint8.shape[1], int(model_xs.max()) + pad + 1)
    model_top = max(0, int(model_ys.min()) - pad)
    model_bottom = min(original_uint8.shape[0], int(model_ys.max()) + pad + 1)

    # Center a square display window on the dark, chromatic leaf body. This
    # excludes the pale cyan background strip that otherwise shifts the leaf.
    pixels = original_uint8.astype(np.int16)
    brightness = pixels.mean(axis=2)
    chroma = np.ptp(pixels, axis=2)
    green_excess = pixels[:, :, 1] - np.maximum(pixels[:, :, 0], pixels[:, :, 2])
    display_foreground = (brightness < 210) & ((chroma > 15) | (green_excess > 5))
    valid_rows = np.where(display_foreground.sum(axis=1) > 0.005 * original_uint8.shape[1])[0]
    valid_cols = np.where(display_foreground.sum(axis=0) > 0.005 * original_uint8.shape[0])[0]
    if valid_rows.size == 0 or valid_cols.size == 0:
        raise ValueError(f"Unable to locate leaf body in {path}")
    center_y = 0.5 * (float(valid_rows.min()) + float(valid_rows.max()))
    center_x = 0.5 * (float(valid_cols.min()) + float(valid_cols.max()))
    body_size = max(valid_rows.max() - valid_rows.min() + 1, valid_cols.max() - valid_cols.min() + 1)
    side = min(int(body_size + 90), original_uint8.shape[0], original_uint8.shape[1])
    top = int(np.clip(round(center_y - side / 2), 0, original_uint8.shape[0] - side))
    left = int(np.clip(round(center_x - side / 2), 0, original_uint8.shape[1] - side))
    bottom, right = top + side, left + side

    mapped = {}
    model_size = (model_right - model_left, model_bottom - model_top)
    for target, values in image_attr.items():
        heat = normalized(smooth2d(values, sigma=2.0))
        heat_uint8 = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
        resized = np.asarray(
            Image.fromarray(heat_uint8).resize(model_size, Image.Resampling.BILINEAR),
            dtype=float,
        ) / 255.0
        canvas = np.zeros(original_uint8.shape[:2], dtype=float)
        canvas[model_top:model_bottom, model_left:model_right] = resized
        mapped[target] = canvas[top:bottom, left:right]
    return original[top:bottom, left:right], mapped


def panel_label(fig: plt.Figure, label: str) -> None:
    fig.text(0.012, 0.985, label, fontsize=14, fontweight="bold", ha="left", va="top")


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / f"{stem}.svg", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def render_panel_a(data: dict[str, object]) -> None:
    attr_cmap = LinearSegmentedColormap.from_list(
        "attr_large", ["#FFF8E7", "#F2A65A", "#B13F3F", "#4A172E"]
    )
    fig = plt.figure(figsize=(7.4, 6.2), facecolor="white")
    outer = fig.add_gridspec(2, 1, height_ratios=[0.88, 1.35], hspace=0.16,
                             left=0.09, right=0.965, top=0.94, bottom=0.14)
    image_grid = outer[0].subgridspec(1, 4, wspace=0.065)
    image_axes = [fig.add_subplot(image_grid[0, index]) for index in range(4)]

    display_rgb, mapped_image_attr = load_original_aspect_image(data["sample_id"], data["image_attr"])
    image_axes[0].imshow(display_rgb)
    image_axes[0].set_title("RGB input", fontsize=11.5, pad=5)
    for axis in image_axes:
        axis.set_xticks([]); axis.set_yticks([])
        axis.set_anchor("C")
        for spine in axis.spines.values():
            spine.set_visible(False)

    selected = data["selected"]
    for axis, target in zip(image_axes[1:], HERO_TARGETS):
        heat = mapped_image_attr[target]
        axis.imshow(display_rgb)
        axis.imshow(heat, cmap=attr_cmap, vmin=0, vmax=1,
                    alpha=np.where(heat > 0.12, 0.68 * heat, 0.0))
        row = selected.loc[target]
        axis.set_title(f"{TARGET_SHORT[target]} | {TARGET_ROUTE[target]}", fontsize=10.6,
                       color=TARGET_COLORS[target], fontweight="bold", pad=5)
        axis.text(0.5, -0.045, f"Obs. = {row['measured']:.3g}    Pred. = {row['predicted']:.3g}",
                  transform=axis.transAxes, ha="center", va="top", fontsize=8.4)
    image_axes[0].text(0.5, -0.045, data["sample_id"], transform=image_axes[0].transAxes,
                       ha="center", va="top", fontsize=8.4)

    spectral_grid = outer[1].subgridspec(4, 1, height_ratios=[1.55, 0.32, 0.32, 0.32], hspace=0.08)
    spectrum_axis = fig.add_subplot(spectral_grid[0])
    track_axes = [fig.add_subplot(spectral_grid[index], sharex=spectrum_axis) for index in range(1, 4)]
    wavelength = data["wavelength"]
    reflectance = data["spectrum"]["reflectance_percent"].to_numpy(float)
    spectrum_axis.plot(wavelength, reflectance, color="#273746", lw=1.45)
    spectrum_axis.fill_between(wavelength, reflectance.min(), reflectance,
                               color="#DCE5E8", alpha=0.60, linewidth=0)
    spectrum_axis.set_ylabel("Reflectance (%)", labelpad=7)
    spectrum_axis.set_xlim(wavelength.min(), wavelength.max())
    spectrum_axis.tick_params(labelbottom=False)
    spectrum_axis.grid(axis="y", color="#DFE6E8", lw=0.7)

    ensemble_mean = data["spectral_attr"].mean(axis=0)
    sample_position = data["sample_position"]
    for axis, target in zip(track_axes, HERO_TARGETS):
        target_idx = TARGETS.index(target)
        importance = normalized(smooth1d(ensemble_mean[target_idx, sample_position], sigma=5.0), percentile=100.0)
        color = TARGET_COLORS[target]
        axis.fill_between(wavelength, 0, importance, color=color, alpha=0.82, linewidth=0)
        axis.plot(wavelength, importance, color=color, lw=0.9)
        axis.text(-0.017, 0.48, TARGET_SHORT[target], transform=axis.transAxes, ha="right",
                  va="center", color=color, fontsize=10.5, fontweight="bold")
        axis.set_ylim(0, 1.05); axis.set_yticks([])
        axis.spines["left"].set_visible(False); axis.spines["bottom"].set_visible(False)
        axis.tick_params(axis="x", length=0, labelbottom=False)
    track_axes[-1].spines["bottom"].set_visible(True)
    track_axes[-1].tick_params(axis="x", length=4, labelbottom=True)
    track_axes[-1].set_xlim(400, 1000)
    track_axes[-1].set_xticks(np.arange(400, 1001, 100))
    track_axes[-1].set_xlabel("Wavelength (nm)", labelpad=6)
    panel_label(fig, "a")
    save_all(fig, "Figure6a_local_paired_attribution_large_text")


def render_panel_b(data: dict[str, object]) -> None:
    atlas_cmap = LinearSegmentedColormap.from_list(
        "atlas_large", ["#F7FAFA", "#C9E2DF", "#6AAFA8", "#176B73"]
    )
    fig = plt.figure(figsize=(7.2, 4.65), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[3.15, 1.05], wspace=0.16,
                            left=0.24, right=0.97, top=0.88, bottom=0.18)
    atlas_axis = fig.add_subplot(grid[0])
    rp_axis = fig.add_subplot(grid[1], sharey=atlas_axis)
    wavelength = data["wavelength"]
    population = np.median(data["spectral_attr"], axis=(0, 2))
    population = smooth1d(population, sigma=5.0, axis=1)
    population = population / np.maximum(population.max(axis=1, keepdims=True), 1e-12)
    atlas_axis.imshow(population, aspect="auto", interpolation="nearest", cmap=atlas_cmap,
                      vmin=0, vmax=1,
                      extent=[wavelength.min(), wavelength.max(), len(TARGETS) - 0.5, -0.5])
    atlas_axis.set_yticks(np.arange(len(TARGETS)))
    atlas_axis.set_yticklabels([f"{TARGET_SHORT[target]} | {TARGET_ROUTE[target]}" for target in TARGETS])
    atlas_axis.set_xlabel("Wavelength (nm)", labelpad=8)
    atlas_axis.set_xlim(400, 1000)
    atlas_axis.set_xticks(np.arange(400, 1001, 100))
    atlas_axis.set_title("Median spectral |IG| (row-normalized)", loc="left", fontsize=12.5, pad=10)

    rp = np.array([data["metrics"].loc[target, "Rp"] for target in TARGETS], dtype=float)
    for y, target, value in zip(np.arange(len(TARGETS)), TARGETS, rp):
        rp_axis.plot([0, value], [y, y], color=ROUTE_COLORS[TARGET_ROUTE[target]],
                     lw=9.0, solid_capstyle="butt")
        rp_axis.text(min(value + 0.035, 0.94), y, f"{value:.2f}",
                     va="center", ha="left", fontsize=10.2)
    rp_axis.set_xlim(0, 1.0); rp_axis.set_xticks([0, 0.5, 1.0])
    rp_axis.set_xlabel("Rp", labelpad=8)
    rp_axis.tick_params(axis="y", left=False, labelleft=False)
    rp_axis.spines["left"].set_visible(False)
    panel_label(fig, "b")
    save_all(fig, "Figure6b_population_spectral_attribution_large_text")


def render_panel_c(data: dict[str, object]) -> None:
    fig = plt.figure(figsize=(7.0, 4.8), facecolor="white")
    axis = fig.add_subplot(111)
    fig.subplots_adjust(left=0.16, right=0.93, top=0.86, bottom=0.18)
    rng = np.random.default_rng(24)
    stability = data["stability"]
    for y, target in enumerate(TARGETS):
        values = stability[y]
        bin_edges = np.linspace(0.0, 1.0, 51)
        density, _ = np.histogram(values, bins=bin_edges, density=True)
        density = smooth1d(density.astype(float), sigma=1.5)
        density = density / max(float(density.max()), 1e-12)
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        axis.fill_between(centers, y, y - 0.31 * density,
                          color=TARGET_COLORS[target], alpha=0.24, linewidth=0)
        jitter = rng.uniform(0.045, 0.19, size=len(values))
        axis.scatter(values, y + jitter, s=14, color=TARGET_COLORS[target],
                     alpha=0.38, linewidth=0, rasterized=True)
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        axis.plot([q1, q3], [y, y], color="#25313A", lw=4.2, solid_capstyle="butt")
        axis.plot(median, y, marker="o", ms=6.5, color="white",
                  markeredgecolor="#25313A", markeredgewidth=1.2, zorder=5)
        axis.text(1.018, y, f"{median:.2f}", va="center", ha="left", fontsize=10.2)
    axis.set_yticks(np.arange(len(TARGETS)))
    axis.set_yticklabels([TARGET_SHORT[target] for target in TARGETS])
    axis.set_xlim(0, 1.08); axis.set_xticks([0, 0.5, 1.0])
    axis.invert_yaxis()
    axis.set_xlabel("Mean pairwise cosine similarity", labelpad=9)
    axis.set_title("Cross-checkpoint attribution stability", loc="left", fontsize=12.5, pad=11)
    axis.grid(axis="x", color="#DFE6E8", lw=0.75)
    panel_label(fig, "c")
    save_all(fig, "Figure6c_attribution_stability_large_text")


def main() -> None:
    configure_large_text()
    data = load_exports()
    render_panel_a(data)
    render_panel_b(data)
    render_panel_c(data)
    print(f"saved independent panels to {OUT}")


if __name__ == "__main__":
    main()
