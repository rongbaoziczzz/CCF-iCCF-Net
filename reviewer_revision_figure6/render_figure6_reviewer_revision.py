# -*- coding: utf-8 -*-
"""Render reviewer-revised Figure 6 with feature bars and tissue-valid attribution audit."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

TARGETS = ["free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols"]
SHORT = {"free_amino_acids": "FAA", "caffeine": "CAF", "water_extract": "WE", "chlorophyll": "CHL", "tea_polyphenols": "TP"}
LABELS = {"free_amino_acids": "Free amino acids", "caffeine": "Caffeine", "water_extract": "Water extract", "chlorophyll": "Chlorophyll", "tea_polyphenols": "Tea polyphenols"}
COLORS = {"free_amino_acids": "#218C81", "caffeine": "#D97728", "water_extract": "#4E79A7", "chlorophyll": "#356AA0", "tea_polyphenols": "#7A5CA8"}
ROUTES = {"free_amino_acids": "CCF", "caffeine": "CCF + weather", "water_extract": "iCCF", "chlorophyll": "iCCF", "tea_polyphenols": "CCF"}
BANDS = {
    "free_amino_acids": [(760, 1000)],
    "caffeine": [(780, 1000)],
    "water_extract": [(850, 1000)],
    "chlorophyll": [(510, 610), (640, 760)],
    "tea_polyphenols": [(500, 660), (760, 1000)],
}
HERO = ["free_amino_acids", "caffeine", "chlorophyll"]


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
    })


def normalized(values, percentile=99.0):
    values = np.maximum(np.asarray(values, float), 0.0)
    scale = np.percentile(values, percentile)
    if scale <= 1e-12:
        return np.zeros_like(values)
    return np.clip(values / scale, 0, 1)


def panel_label(ax, label):
    ax.text(-0.08, 1.08, label, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="left")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attribution-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    source = args.attribution_dir.resolve()
    model_dir = args.model_dir.resolve()
    output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=True)
    style()

    packed = np.load(source / "checkpoint_attribution_arrays.npz", allow_pickle=True)
    wavelength = packed["wavelength"].astype(float)
    spectral = packed["fold_spectral_absolute_ig"].astype(float)
    image_attr = {target: packed[f"image_ig_{target}"].astype(float) for target in HERO}
    rgb = np.asarray(Image.open(source / "representative_rgb.png").convert("RGB"), dtype=float) / 255.0
    tissue = np.asarray(Image.open(source / "representative_tissue_mask.png").convert("L"), dtype=float) / 255.0
    metadata = pd.read_csv(source / "representative_sample_metadata.csv").set_index("target")
    stability = pd.read_csv(source / "spectral_attribution_stability.csv")
    tissue_audit = pd.read_csv(source / "image_attribution_tissue_audit.csv").set_index("target")
    metrics = pd.read_csv(model_dir / "summary_metrics.csv").set_index("target")
    compliance = pd.read_csv(source / "spectral_band_compliance_audit.csv").set_index("target")

    heat_cmap = LinearSegmentedColormap.from_list(
        "feature_heat", [(0.0, "#FFF7BC"), (0.45, "#F28E50"), (1.0, "#7F1D3A")]
    )
    norm = Normalize(0, 1)

    fig = plt.figure(figsize=(7.25, 8.15))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.85, 3.0, 1.45], left=0.075, right=0.965, top=0.975, bottom=0.075, hspace=0.36)

    # a: spatial attribution with a shared feature bar.
    grid_a = outer[0].subgridspec(2, 5, height_ratios=[0.48, 1], width_ratios=[1, 1, 1, 1, 0.08], hspace=0.12, wspace=0.10)
    title_ax = fig.add_subplot(grid_a[0, :4]); title_ax.axis("off"); panel_label(title_ax, "a")
    title_ax.text(0, 0.78, "Tissue-constrained image attribution", fontsize=9.0, fontweight="bold", color="#243038")
    title_ax.text(0, 0.18, "Greyed pixels were excluded from model input; the white contour marks the valid tea-tissue boundary.", fontsize=6.3, color="#5B686E")
    axes_img = [fig.add_subplot(grid_a[1, i]) for i in range(4)]
    axes_img[0].imshow(rgb)
    axes_img[0].contour(tissue, levels=[0.5], colors="white", linewidths=0.7)
    axes_img[0].set_title("RGB input\n(valid-tissue contour)", pad=2, fontweight="bold", fontsize=6.8)
    for axis, target in zip(axes_img[1:], HERO):
        heat = normalized(gaussian_filter(image_attr[target], sigma=1.5)) * tissue
        invalid = np.zeros((*tissue.shape, 4), dtype=float)
        invalid[..., :3] = 0.55
        invalid[..., 3] = 0.28 * (1.0 - tissue)
        axis.imshow(rgb)
        axis.imshow(invalid)
        axis.imshow(heat, cmap=heat_cmap, norm=norm, alpha=np.clip(0.78 * heat, 0, 0.78))
        axis.contour(tissue, levels=[0.5], colors="white", linewidths=0.7)
        row = metadata.loc[target]
        axis.set_title(f"{SHORT[target]} | {ROUTES[target]}\nObs. {row['measured']:.3g}  Pred. {row['predicted']:.3g}", pad=2, color=COLORS[target], fontweight="bold", fontsize=6.8)
    for axis in axes_img:
        axis.set_xticks([]); axis.set_yticks([])
        for spine in axis.spines.values(): spine.set_visible(False)
    cax = fig.add_subplot(grid_a[1, 4])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=heat_cmap), cax=cax)
    cb.set_ticks([0, 0.5, 1.0]); cb.set_ticklabels(["0", "0.5", "1"])
    cb.set_label("Normalized absolute IG", fontsize=6.5, labelpad=4)
    cb.ax.tick_params(labelsize=6.0, length=2)

    # b: target-specific spectral attribution curves.
    grid_b = outer[1].subgridspec(6, 1, height_ratios=[0.25, 1, 1, 1, 1, 1], hspace=0.10)
    title_b = fig.add_subplot(grid_b[0]); title_b.axis("off"); panel_label(title_b, "b")
    title_b.text(0, 0.72, "Population spectral attribution within literature-supported target bands", fontsize=9.0, fontweight="bold", color="#243038")
    title_b.text(0, 0.05, "Curves are median absolute Integrated Gradients across 64 held-out records and four checkpoints; shaded areas are the prespecified training intervals.", fontsize=6.3, color="#5B686E")
    population = np.median(spectral, axis=(0, 2))
    for index, target in enumerate(TARGETS):
        axis = fig.add_subplot(grid_b[index + 1])
        values = gaussian_filter1d(population[index], sigma=4.0)
        values = values / max(values.max(), 1e-12)
        for low, high in BANDS[target]:
            axis.axvspan(low, high, color=COLORS[target], alpha=0.075, linewidth=0)
        axis.fill_between(wavelength, values, color=COLORS[target], alpha=0.28, linewidth=0)
        axis.plot(wavelength, values, color=COLORS[target], linewidth=1.1)
        peak = float(compliance.loc[target, "peak_nm"])
        axis.axvline(peak, color=COLORS[target], linewidth=0.75, linestyle=(0, (2, 2)))
        band_text = ", ".join([f"{low}-{high} nm" for low, high in BANDS[target]])
        axis.text(0.006, 0.78, f"{SHORT[target]} | {LABELS[target]}", transform=axis.transAxes, color=COLORS[target], fontweight="bold", va="top")
        axis.text(0.995, 0.78, f"Peak {peak:.0f} nm | $R_p$ {metrics.loc[target, 'Rp']:.3f}\nBands: {band_text}", transform=axis.transAxes, ha="right", va="top", fontsize=5.8, color="#39464C")
        axis.set_xlim(400, 1000); axis.set_ylim(0, 1.08); axis.set_yticks([0, 1]); axis.grid(axis="x", color="#DDE3E6", linewidth=0.4)
        axis.spines["left"].set_color("#879399"); axis.spines["bottom"].set_color("#879399")
        if index < len(TARGETS) - 1:
            axis.tick_params(labelbottom=False)
        else:
            axis.set_xlabel("Wavelength (nm)")
        if index == 2:
            axis.set_ylabel("Within-target normalized absolute IG")

    # c and d: stability and shadow audit.
    grid_cd = outer[2].subgridspec(1, 2, width_ratios=[1.45, 0.85], wspace=0.36)
    ax_c = fig.add_subplot(grid_cd[0]); panel_label(ax_c, "c")
    ax_c.set_title("Cross-checkpoint spectral attribution stability", loc="left", pad=7, fontweight="bold", color="#243038")
    positions = np.arange(len(TARGETS))[::-1]
    arrays = [stability.loc[stability["target"] == target, "mean_pairwise_cosine_similarity"].to_numpy(float) for target in TARGETS]
    violins = ax_c.violinplot(arrays, positions=positions, vert=False, widths=0.72, showextrema=False)
    for body, target in zip(violins["bodies"], TARGETS):
        body.set_facecolor(COLORS[target]); body.set_edgecolor(COLORS[target]); body.set_alpha(0.20)
    rng = np.random.default_rng(42)
    for pos, target, values in zip(positions, TARGETS, arrays):
        jitter = rng.normal(0, 0.055, size=len(values))
        ax_c.scatter(values, pos + jitter, s=6, color=COLORS[target], alpha=0.32, linewidth=0)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        ax_c.plot([q1, q3], [pos, pos], color=COLORS[target], linewidth=3.0, solid_capstyle="round")
        ax_c.scatter([median], [pos], s=18, facecolor="white", edgecolor=COLORS[target], linewidth=0.9, zorder=4)
        ax_c.text(1.015, pos, f"{median:.2f}", transform=ax_c.get_yaxis_transform(), va="center", fontsize=6.0, color="#39464C")
    ax_c.set_yticks(positions, [SHORT[t] for t in TARGETS]); ax_c.set_xlim(0, 1); ax_c.set_xlabel("Mean pairwise cosine similarity")
    ax_c.grid(axis="x", color="#DDE3E6", linewidth=0.45); ax_c.spines["left"].set_visible(False); ax_c.tick_params(axis="y", length=0)

    ax_d = fig.add_subplot(grid_cd[1]); panel_label(ax_d, "d")
    ax_d.set_title("Image attribution inside valid tissue", loc="left", pad=7, fontweight="bold", color="#243038")
    tissue_targets = HERO
    fractions = np.array([tissue_audit.loc[t, "attribution_inside_tissue_fraction"] * 100 for t in tissue_targets])
    bars = ax_d.barh(np.arange(3)[::-1], fractions, color=[COLORS[t] for t in tissue_targets], height=0.48)
    ax_d.set_yticks(np.arange(3)[::-1], [SHORT[t] for t in tissue_targets]); ax_d.set_xlim(0, 100); ax_d.set_xlabel("Attribution within tissue (%)")
    ax_d.axvline(95, color="#59666C", linestyle=(0, (2, 2)), linewidth=0.8)
    ax_d.text(95, 2.45, "95% audit line", ha="center", va="bottom", fontsize=5.7, color="#59666C")
    for bar, value in zip(bars, fractions):
        ax_d.text(value - 1.5, bar.get_y() + bar.get_height()/2, f"{value:.1f}%", ha="right", va="center", color="white", fontweight="bold", fontsize=6.2)
    ax_d.grid(axis="x", color="#DDE3E6", linewidth=0.45); ax_d.spines["left"].set_visible(False); ax_d.tick_params(axis="y", length=0)

    fig.text(0.075, 0.018, "Absolute Integrated Gradients provide associative, not causal, explanations. Spectral windows were prespecified from literature and selected using training-only experiment-fold validation; prediction labels were not used for wavelength selection.", fontsize=5.8, color="#566168", ha="left")

    stem = output / "Figure6_reviewer_revised"
    common = {"bbox_inches": "tight", "pad_inches": 0.05, "facecolor": "white"}
    fig.savefig(stem.with_suffix(".svg"), **common)
    fig.savefig(stem.with_suffix(".pdf"), **common)
    fig.savefig(stem.with_suffix(".png"), dpi=600, **common)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"}, **common)
    plt.close(fig)
    print(stem)


if __name__ == "__main__":
    main()



