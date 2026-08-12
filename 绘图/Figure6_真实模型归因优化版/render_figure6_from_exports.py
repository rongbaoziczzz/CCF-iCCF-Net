# -*- coding: utf-8 -*-
"""Render Figure 6 from checkpoint-derived arrays without importing PyTorch."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpecFromSubplotSpec
import numpy as np
import pandas as pd
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_DIR = HERE / "Figure6_400_1000nm新权重"
RESULT_DIR = ROOT / "Unified-CCF-iCCF-Net_400_1000nm"
TARGETS = ["free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols"]
TARGET_SHORT = {
    "free_amino_acids": "FAA", "caffeine": "CAF", "water_extract": "WE",
    "chlorophyll": "CHL", "tea_polyphenols": "TP",
}
TARGET_ROUTE = {
    "free_amino_acids": "CCF", "caffeine": "CCF + weather", "water_extract": "iCCF",
    "chlorophyll": "iCCF", "tea_polyphenols": "CCF",
}
TARGET_COLORS = {
    "free_amino_acids": "#2A9D8F", "caffeine": "#D97732", "water_extract": "#7A6FA8",
    "chlorophyll": "#3A6EA5", "tea_polyphenols": "#B05A67",
}
ROUTE_COLORS = {"CCF": "#2A9D8F", "CCF + weather": "#D97732", "iCCF": "#3A6EA5"}
HERO_TARGETS = ["free_amino_acids", "caffeine", "chlorophyll"]


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.6,
        "axes.titlesize": 7.2,
        "axes.labelsize": 6.6,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * np.square(x / sigma))
    return kernel / kernel.sum()


def smooth1d(values: np.ndarray, sigma: float, axis: int = -1) -> np.ndarray:
    kernel = gaussian_kernel(sigma)
    return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), axis, values)


def smooth2d(values: np.ndarray, sigma: float) -> np.ndarray:
    return smooth1d(smooth1d(values, sigma, axis=0), sigma, axis=1)


def normalized(values: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    values = np.maximum(np.asarray(values, float), 0.0)
    scale = float(np.percentile(values, percentile))
    return np.clip(values / max(scale, 1e-12), 0.0, 1.0)


def add_panel_label(fig: plt.Figure, axes: list[plt.Axes], label: str) -> None:
    boxes = [axis.get_position() for axis in axes]
    fig.text(min(box.x0 for box in boxes) - 0.018, max(box.y1 for box in boxes) + 0.012,
             label, fontsize=8.5, fontweight="bold", ha="left", va="bottom")


def main() -> None:
    configure_style()
    packed = np.load(DATA_DIR / "checkpoint_attribution_arrays.npz", allow_pickle=True)
    wavelength = packed["wavelength"].astype(float)
    spectral_attr = packed["fold_spectral_absolute_ig"].astype(float)
    stability = packed["stability"].astype(float)
    sample_ids = packed["sample_ids"].astype(str)
    selected = pd.read_csv(DATA_DIR / "representative_sample_metadata.csv")
    sample_id = str(selected["sample_id"].iloc[0])
    sample_position = int(np.flatnonzero(sample_ids == sample_id)[0])
    selected = selected.set_index("target")
    spectrum_frame = pd.read_csv(DATA_DIR / "representative_spectrum_and_attribution.csv")
    rgb = np.asarray(Image.open(DATA_DIR / "representative_rgb.png").convert("RGB"), dtype=float) / 255.0
    image_attr = {target: packed[f"image_ig_{target}"].astype(float) for target in HERO_TARGETS}
    metrics = pd.read_csv(RESULT_DIR / "summary_metrics.csv").set_index("target")

    attr_cmap = LinearSegmentedColormap.from_list("attr", ["#FFF8E7", "#F2A65A", "#B13F3F", "#4A172E"])
    atlas_cmap = LinearSegmentedColormap.from_list("atlas", ["#F7FAFA", "#C9E2DF", "#6AAFA8", "#176B73"])
    fig = plt.figure(figsize=(7.2, 5.65), facecolor="white")
    outer = fig.add_gridspec(2, 2, width_ratios=[1.72, 1.0], height_ratios=[1.0, 0.95], wspace=0.28, hspace=0.35)

    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[:, 0], height_ratios=[0.72, 1.22], hspace=0.10)
    gs_images = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_a[0], wspace=0.055)
    axes_images = [fig.add_subplot(gs_images[0, index]) for index in range(4)]
    foreground = np.any(rgb < 0.965, axis=2)
    ys, xs = np.where(foreground)
    pad = 2
    top, bottom = max(0, ys.min() - pad), min(rgb.shape[0], ys.max() + pad + 1)
    left, right = max(0, xs.min() - pad), min(rgb.shape[1], xs.max() + pad + 1)
    display_rgb = rgb[top:bottom, left:right]
    axes_images[0].imshow(display_rgb)
    axes_images[0].set_title("RGB input", pad=3)
    for axis in axes_images:
        axis.set_xticks([]); axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    for axis, target in zip(axes_images[1:], HERO_TARGETS):
        heat = normalized(smooth2d(image_attr[target], sigma=2.0))[top:bottom, left:right]
        axis.imshow(display_rgb)
        axis.imshow(heat, cmap=attr_cmap, vmin=0, vmax=1,
                    alpha=np.where(heat > 0.12, 0.68 * heat, 0.0))
        row = selected.loc[target]
        axis.set_title(f"{TARGET_SHORT[target]}  |  {TARGET_ROUTE[target]}", pad=3,
                       color=TARGET_COLORS[target], fontweight="bold")
        axis.text(0.5, -0.035, f"y={row['measured']:.3g}   ŷ={row['predicted']:.3g}",
                  transform=axis.transAxes, ha="center", va="top", fontsize=5.4)
    axes_images[0].text(0.5, -0.035, sample_id, transform=axes_images[0].transAxes,
                        ha="center", va="top", fontsize=5.4)

    gs_spec = GridSpecFromSubplotSpec(4, 1, subplot_spec=gs_a[1],
                                      height_ratios=[1.35, 0.32, 0.32, 0.32], hspace=0.08)
    ax_spectrum = fig.add_subplot(gs_spec[0])
    track_axes = [fig.add_subplot(gs_spec[index], sharex=ax_spectrum) for index in range(1, 4)]
    reflectance = spectrum_frame["reflectance_percent"].to_numpy(float)
    ax_spectrum.plot(wavelength, reflectance, color="#273746", lw=1.0)
    ax_spectrum.fill_between(wavelength, reflectance.min(), reflectance, color="#DCE5E8", alpha=0.55, linewidth=0)
    ax_spectrum.set_ylabel("Reflectance (%)")
    ax_spectrum.tick_params(labelbottom=False)
    ax_spectrum.set_xlim(wavelength.min(), wavelength.max())
    ax_spectrum.grid(axis="y", color="#E4E9EB", lw=0.45)
    ensemble_mean = spectral_attr.mean(axis=0)
    for axis, target in zip(track_axes, HERO_TARGETS):
        target_idx = TARGETS.index(target)
        importance = normalized(smooth1d(ensemble_mean[target_idx, sample_position], sigma=5.0), percentile=100.0)
        color = TARGET_COLORS[target]
        axis.fill_between(wavelength, 0, importance, color=color, alpha=0.80, linewidth=0)
        axis.plot(wavelength, importance, color=color, lw=0.55)
        axis.text(-0.012, 0.48, TARGET_SHORT[target], transform=axis.transAxes, ha="right",
                  va="center", color=color, fontweight="bold")
        axis.set_ylim(0, 1.05); axis.set_yticks([])
        axis.spines["left"].set_visible(False); axis.spines["bottom"].set_visible(False)
        axis.tick_params(axis="x", length=0, labelbottom=False)
    track_axes[-1].set_xlabel("Wavelength (nm)")
    track_axes[-1].set_xlim(400, 1000)
    track_axes[-1].set_xticks(np.arange(400, 1001, 100))
    track_axes[-1].spines["bottom"].set_visible(True)
    track_axes[-1].tick_params(axis="x", length=2.5, labelbottom=True)
    axes_a = axes_images + [ax_spectrum] + track_axes

    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.75, 0.55], wspace=0.10)
    ax_atlas = fig.add_subplot(gs_b[0])
    ax_rp = fig.add_subplot(gs_b[1], sharey=ax_atlas)
    population = np.median(spectral_attr, axis=(0, 2))
    population = smooth1d(population, sigma=5.0, axis=1)
    population = population / np.maximum(population.max(axis=1, keepdims=True), 1e-12)
    ax_atlas.imshow(population, aspect="auto", interpolation="nearest", cmap=atlas_cmap, vmin=0, vmax=1,
                    extent=[wavelength.min(), wavelength.max(), len(TARGETS) - 0.5, -0.5])
    ax_atlas.set_yticks(np.arange(len(TARGETS)))
    ax_atlas.set_yticklabels([f"{TARGET_SHORT[target]} · {TARGET_ROUTE[target]}" for target in TARGETS])
    ax_atlas.set_xlabel("Wavelength (nm)")
    ax_atlas.set_xlim(400, 1000)
    ax_atlas.set_xticks(np.arange(400, 1001, 100))
    ax_atlas.set_title("Median spectral |IG| (row-normalized)", loc="left", pad=5)
    rp = np.array([metrics.loc[target, "Rp"] for target in TARGETS], dtype=float)
    colors = [ROUTE_COLORS[TARGET_ROUTE[target]] for target in TARGETS]
    for y, value, color in zip(np.arange(len(TARGETS)), rp, colors):
        ax_rp.plot([0, value], [y, y], color=color, lw=5.2, solid_capstyle="butt")
        ax_rp.text(min(value + 0.025, 0.95), y, f"{value:.2f}", va="center", ha="left", fontsize=5.5)
    ax_rp.set_xlim(0, 1.0); ax_rp.set_xticks([0, 0.5, 1.0]); ax_rp.set_xlabel("Rp")
    ax_rp.tick_params(axis="y", left=False, labelleft=False)
    ax_rp.spines["left"].set_visible(False)
    axes_b = [ax_atlas, ax_rp]

    ax_stability = fig.add_subplot(outer[1, 1])
    rng = np.random.default_rng(24)
    for y, target in enumerate(TARGETS):
        values = stability[y]
        bin_edges = np.linspace(0.0, 1.0, 51)
        density, _ = np.histogram(values, bins=bin_edges, density=True)
        density = smooth1d(density.astype(float), sigma=1.5)
        density = density / max(float(density.max()), 1e-12)
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        ax_stability.fill_between(centers, y, y - 0.30 * density, color=TARGET_COLORS[target], alpha=0.22, linewidth=0)
        jitter = rng.uniform(0.035, 0.18, size=len(values))
        ax_stability.scatter(values, y + jitter, s=5.0, color=TARGET_COLORS[target], alpha=0.32, linewidth=0, rasterized=True)
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        ax_stability.plot([q1, q3], [y, y], color="#25313A", lw=2.5, solid_capstyle="butt")
        ax_stability.plot(median, y, marker="o", ms=3.2, color="white",
                          markeredgecolor="#25313A", markeredgewidth=0.65, zorder=5)
        ax_stability.text(1.015, y, f"{median:.2f}", va="center", ha="left", fontsize=5.5, color="#25313A")
    ax_stability.set_yticks(np.arange(len(TARGETS)))
    ax_stability.set_yticklabels([TARGET_SHORT[target] for target in TARGETS])
    ax_stability.set_xlim(0, 1.08); ax_stability.set_xticks([0, 0.5, 1.0])
    ax_stability.invert_yaxis()
    ax_stability.set_xlabel("Mean pairwise cosine similarity")
    ax_stability.set_title("Cross-checkpoint attribution stability", loc="left", pad=5)
    ax_stability.grid(axis="x", color="#E4E9EB", lw=0.45)
    axes_c = [ax_stability]

    fig.subplots_adjust(left=0.075, right=0.975, top=0.955, bottom=0.085)
    add_panel_label(fig, axes_a, "a")
    add_panel_label(fig, axes_b, "b")
    add_panel_label(fig, axes_c, "c")

    outputs = {
        "png": {"dpi": 600},
        "tiff": {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}},
        "svg": {},
        "pdf": {},
    }
    for suffix, kwargs in outputs.items():
        fig.savefig(DATA_DIR / f"Figure6_checkpoint_attribution.{suffix}", bbox_inches="tight",
                    facecolor="white", **kwargs)
    plt.close(fig)
    print(f"rendered Figure 6 to {DATA_DIR}")


if __name__ == "__main__":
    main()
