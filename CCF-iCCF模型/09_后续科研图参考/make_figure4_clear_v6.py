from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

import make_figure4_dense_v5 as dense


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "绘图" / "CCF-iCCF_Figure4_single_optimization"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.5,
        "axes.labelsize": 5.9,
        "xtick.labelsize": 5.1,
        "ytick.labelsize": 5.1,
        "legend.fontsize": 5.2,
        "axes.linewidth": 0.62,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = dense.INK
MUTED = dense.MUTED
GRID = dense.GRID
CCF = dense.CCF
ICCF = dense.ICCF
IMAGE = dense.IMAGE
SPECTRA = dense.SPECTRA
FUSION = dense.FUSION
WEATHER = dense.WEATHER

TARGETS = dense.TARGETS
SHORT = dense.SHORT
TARGET_COLORS = dense.TARGET_COLORS

TARGET_NAMES = {
    "free_amino_acids": "Free amino acids",
    "caffeine": "Caffeine",
    "water_extract": "Water extract",
    "chlorophyll": "Chlorophyll",
    "tea_polyphenols": "Tea polyphenols",
    "phenol_amino_ratio": "Phenol/amino-acid ratio",
}
SPECIALISTS = {
    "free_amino_acids": ("CCF specialist", CCF),
    "caffeine": ("weather CCF", WEATHER),
    "water_extract": ("iCCF mixture", ICCF),
    "chlorophyll": ("iCCF mixture", ICCF),
    "tea_polyphenols": ("CCF, stability-selected", CCF),
}


def panel_letter(ax, label, x=-0.015, y=1.02):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


def draw_gate_profiles(fig, slot, gates, show_heading=True):
    if show_heading:
        inner = slot.subgridspec(2, 5, height_ratios=[0.22, 1.0], hspace=0.04, wspace=0.34)
        header = fig.add_subplot(inner[0, :])
        header.axis("off")
        header.set_xlim(0, 1)
        header.set_ylim(0, 1)
        panel_letter(header, "b", y=0.70)
        header.text(0.04, 0.72, "Target-specific modality weights",
                    ha="left", va="center", fontsize=5.8, color=INK, fontweight="bold")
        plot_row = 1
    else:
        inner = slot.subgridspec(1, 5, wspace=0.34)
        bounds = slot.get_position(fig)
        fig.text(bounds.x0 - 0.012, bounds.y1 + 0.004, "b", ha="left", va="bottom",
                 fontsize=8.0, fontweight="bold", color=INK)
        plot_row = 0

    gate_columns = ["image_bypass", "spectral_bypass", "cross_attention_fusion"]
    gate_colors = [IMAGE, SPECTRA, FUSION]
    direct_targets = TARGETS[:-1]
    for index, target in enumerate(direct_targets):
        ax = fig.add_subplot(inner[plot_row, index])
        values = gates.loc[target, gate_columns].to_numpy(float)
        bars = ax.bar(np.arange(3), values, width=0.66, color=gate_colors,
                      edgecolor="white", linewidth=0.45, zorder=3)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.018, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=4.9, color=INK, fontweight="bold")
        specialist, specialist_color = SPECIALISTS[target]
        ax.text(0.5, 1.085, SHORT[target], transform=ax.transAxes,
                ha="center", va="bottom", color=specialist_color,
                fontsize=5.3, fontweight="bold", clip_on=False)
        ax.text(0.5, 1.018, specialist, transform=ax.transAxes,
                ha="center", va="bottom", color=specialist_color,
                fontsize=4.8, fontweight="bold", clip_on=False)
        ax.set_xticks(range(3), ["Image", "Spectra", "Fusion"])
        ax.set_ylim(0, 0.56)
        ax.set_yticks([0, 0.25, 0.50])
        ax.grid(axis="y", color=GRID, lw=0.45)
        ax.set_axisbelow(True)
        ax.tick_params(length=1.8, width=0.5, color="#879196", pad=1)
        ax.spines["left"].set_color("#9AA4A9")
        ax.spines["bottom"].set_color("#9AA4A9")
        if index == 0:
            ax.set_ylabel("mean gate weight", labelpad=2)
        else:
            ax.set_yticklabels([])


def draw_scatter_atlas(fig, slot, unified, metrics, show_heading=True):
    if show_heading:
        inner = slot.subgridspec(3, 3, height_ratios=[0.075, 1.0, 1.0], hspace=0.24, wspace=0.27)
        header = fig.add_subplot(inner[0, :])
        header.axis("off")
        header.set_xlim(0, 1)
        header.set_ylim(0, 1)
        panel_letter(header, "c", y=0.72)
        header.text(0.02, 0.48, "Observed versus predicted values",
                    ha="left", va="center", fontsize=5.8, color=INK, fontweight="bold")
        row_offset = 1
    else:
        inner = slot.subgridspec(2, 3, hspace=0.24, wspace=0.27)
        bounds = slot.get_position(fig)
        fig.text(bounds.x0 - 0.012, bounds.y1 + 0.004, "c", ha="left", va="bottom",
                 fontsize=8.0, fontweight="bold", color=INK)
        row_offset = 0

    positions = [
        (row_offset, 0),
        (row_offset, 1),
        (row_offset, 2),
        (row_offset + 1, 0),
        (row_offset + 1, 1),
        (row_offset + 1, 2),
    ]
    for target, (row, col) in zip(TARGETS, positions):
        ax = fig.add_subplot(inner[row, col])
        data = unified[unified.target == target]
        lower = float(min(data.measured.min(), data.predicted.min()))
        upper = float(max(data.measured.max(), data.predicted.max()))
        margin = max((upper - lower) * 0.08, 1e-6)
        lower -= margin
        upper += margin
        color = TARGET_COLORS[target]

        ax.plot([lower, upper], [lower, upper], color="#98A4A9", lw=0.75,
                ls=(0, (3, 2)), zorder=1)
        ax.scatter(data.measured, data.predicted, s=18, fc=mpl.colors.to_rgba(color, 0.62),
                   ec="white", lw=0.42, zorder=3)
        ax.text(0.03, 0.96, f"{SHORT[target]} | {TARGET_NAMES[target]}",
                transform=ax.transAxes, ha="left", va="top", fontsize=5.2,
                color=color, fontweight="bold")
        row_metrics = metrics.loc[target]
        ax.text(0.97, 0.06, f"$R_p$ {row_metrics.Rp:.3f}  |  nMAE {row_metrics.nMAE:.3f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=4.5,
                color=color, fontweight="bold")
        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_box_aspect(0.90)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(length=2.0, width=0.52, color="#879196", pad=1)
        ax.spines["left"].set_color("#9AA4A9")
        ax.spines["bottom"].set_color("#9AA4A9")
        if row == row_offset + 1:
            ax.set_xlabel("measured", labelpad=1)
        if col == 0:
            ax.set_ylabel("predicted", labelpad=1)


def draw():
    gates, _, unified = dense.previous.load_data()
    metrics = dense.output_metrics(unified)

    fig = plt.figure(figsize=(6.35, 7.55))
    gs = fig.add_gridspec(
        3,
        1,
        left=0.085,
        right=0.985,
        bottom=0.055,
        top=0.980,
        hspace=0.25,
        height_ratios=[0.78, 1.22, 2.75],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    dense.previous.draw_panel_a(ax_a)
    for annotation in list(ax_a.texts):
        if annotation.get_text() in {
            "modalities",
            "target-specialized experts",
            "direct outputs",
        } or annotation.get_text().startswith("ribbon widths are schematic"):
            annotation.remove()
    ax_a.set_ylim(0.12, 0.90)
    draw_gate_profiles(fig, gs[1, 0], gates)
    draw_scatter_atlas(fig, gs[2, 0], unified, metrics)

    stem = OUT / "Figure4_clear_gate_scatter_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


if __name__ == "__main__":
    draw()
    print(OUT)
