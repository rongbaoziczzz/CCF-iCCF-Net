from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import make_figure4_refined_v4 as previous


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "绘图" / "CCF-iCCF_Figure4_single_optimization"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.2,
        "axes.labelsize": 5.6,
        "xtick.labelsize": 4.7,
        "ytick.labelsize": 4.7,
        "legend.fontsize": 5.0,
        "axes.linewidth": 0.58,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = previous.INK
MUTED = previous.MUTED
GRID = previous.GRID
CCF = previous.CCF
ICCF = previous.ICCF
IMAGE = previous.IMAGE
SPECTRA = previous.SPECTRA
FUSION = previous.FUSION
WEATHER = previous.WEATHER
PALE = previous.PALE

TARGETS = [
    "free_amino_acids",
    "caffeine",
    "water_extract",
    "chlorophyll",
    "tea_polyphenols",
    "phenol_amino_ratio",
]
SHORT = previous.SHORT

SELECTED = {
    "free_amino_acids": "original CCF",
    "caffeine": "weather CCF",
    "water_extract": "iCCF",
    "chlorophyll": "iCCF",
    "tea_polyphenols": "original CCF",
}
EXPERT_COLORS = {"original CCF": CCF, "weather CCF": WEATHER, "iCCF": ICCF}
TARGET_COLORS = {
    "free_amino_acids": CCF,
    "caffeine": WEATHER,
    "water_extract": ICCF,
    "chlorophyll": ICCF,
    "tea_polyphenols": CCF,
    "phenol_amino_ratio": FUSION,
}


def panel_letter(ax, label, x=-0.02, y=1.025):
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


def output_metrics(unified):
    rows = []
    for target in TARGETS:
        data = unified[unified.target == target]
        scale = float(data.measured.std())
        rows.append(
            {
                "target": target,
                "Rp": float(np.corrcoef(data.predicted, data.measured)[0, 1]),
                "nMAE": float(np.abs(data.predicted - data.measured).mean() / scale),
                "n": len(data),
            }
        )
    return pd.DataFrame(rows).set_index("target")


def draw_route_ledger(ax, gates, expert_rp, ratio_metrics):
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.35, 6.85)
    ax.axis("off")
    panel_letter(ax, "b", x=-0.015, y=1.01)

    gate_columns = ["image_bypass", "spectral_bypass", "cross_attention_fusion"]
    gate_x = [0.165, 0.220, 0.275]
    gate_colors = [IMAGE, SPECTRA, FUSION]
    expert_order = ["original CCF", "weather CCF", "iCCF"]
    expert_x = [0.575, 0.675, 0.775]

    ax.text(0.015, 6.55, "target", ha="left", va="center", fontsize=5.1, color=MUTED)
    ax.text(0.220, 6.68, "iCCF target-mean gate", ha="center", va="center", fontsize=5.1, color=MUTED)
    for x, label, color in zip(gate_x, ["I", "S", "F"], gate_colors):
        ax.text(x, 6.36, label, ha="center", va="center", fontsize=4.7, color=color, fontweight="bold")
    ax.text(0.405, 6.55, "deployed specialist", ha="center", va="center", fontsize=5.1, color=MUTED)
    ax.text(0.675, 6.68, "expert-only diagnostic $R_p$", ha="center", va="center", fontsize=5.1, color=MUTED)
    for x, label, color in zip(expert_x, ["CCF", "weather", "iCCF"], [CCF, WEATHER, ICCF]):
        ax.text(x, 6.36, label, ha="center", va="center", fontsize=4.6, color=color, fontweight="bold")
    ax.text(0.885, 6.55, "route evidence", ha="left", va="center", fontsize=5.1, color=MUTED)

    rp_pivot = expert_rp.pivot(index="target", columns="expert", values="Rp")
    y_positions = np.arange(5.5, -0.5, -1.0)
    for boundary in np.arange(0, 7):
        ax.plot([0.005, 0.985], [boundary, boundary], color=GRID, lw=0.48, zorder=0)

    for target, y in zip(TARGETS, y_positions):
        label = SHORT[target]
        ax.text(0.015, y, label, ha="left", va="center", fontsize=5.3,
                color=TARGET_COLORS[target], fontweight="bold")

        if target != "phenol_amino_ratio":
            values = gates.loc[target, gate_columns].to_numpy(float)
            dominant = int(np.argmax(values))
            for idx, (x, value, color) in enumerate(zip(gate_x, values, gate_colors)):
                edge = INK if idx == dominant else "white"
                width = 1.0 if idx == dominant else 0.4
                ax.scatter(x, y, s=24 + 120 * value, fc=color, ec=edge, lw=width, zorder=3)
                ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=3.9,
                        color="white", fontweight="bold", zorder=4)

            selected = SELECTED[target]
            selected_color = EXPERT_COLORS[selected]
            ax.plot([0.355, 0.370], [y, y], color=selected_color, lw=3.0, solid_capstyle="butt")
            ax.text(0.380, y, selected.replace("original ", ""), ha="left", va="center",
                    fontsize=4.9, color=selected_color, fontweight="bold")

            for expert, x in zip(expert_order, expert_x):
                value = float(rp_pivot.loc[target, expert])
                color = EXPERT_COLORS[expert]
                is_selected = expert == selected
                alpha = 0.92 if is_selected else 0.12 + 0.28 * max(value, 0)
                face = color if is_selected else mpl.colors.to_rgba(color, alpha)
                text_color = "white" if is_selected else INK
                rect = Rectangle(
                    (x - 0.036, y - 0.27),
                    0.072,
                    0.54,
                    fc=face,
                    ec=color,
                    lw=1.0 if is_selected else 0.48,
                )
                ax.add_patch(rect)
                ax.text(x, y, f"{value:.3f}", ha="center", va="center", fontsize=4.1,
                        color=text_color, fontweight="bold" if is_selected else "normal")

            if target == "caffeine":
                note = "Δ$R_p$ +.098 | ΔMAE +2.3%"
                note_color = WEATHER
            elif target == "tea_polyphenols":
                note = "stability-selected CCF"
                note_color = MUTED
            else:
                note = ""
                note_color = MUTED
            ax.text(0.885, y, note, ha="left", va="center", fontsize=4.3,
                    color=note_color, fontweight="bold" if target == "caffeine" else "normal")
        else:
            for x in gate_x:
                ax.text(x, y, "–", ha="center", va="center", fontsize=5.6, color="#AAB3B7")
            ax.plot([0.355, 0.370], [y, y], color=FUSION, lw=3.0, solid_capstyle="butt")
            ax.text(0.380, y, "derived", ha="left", va="center", fontsize=4.9,
                    color=FUSION, fontweight="bold")
            ax.text(0.675, y, r"$\widehat{TP}/\widehat{FAA}$", ha="center", va="center",
                    fontsize=6.2, color=FUSION, fontweight="bold")
            ax.text(0.885, y, f"$R_p$ {ratio_metrics['Rp']:.3f}; closure {ratio_metrics['closure']:.1e}",
                    ha="left", va="center", fontsize=4.5, color=FUSION, fontweight="bold")

    ax.text(
        0.985,
        -0.18,
        "gate entries are target means; outlined gate = row maximum; filled Rp cell = deployed specialist",
        ha="right",
        va="center",
        fontsize=4.5,
        color=MUTED,
    )


def draw_calibration_atlas(fig, slot, unified, metrics, ratio_metrics):
    inner = slot.subgridspec(3, 3, height_ratios=[0.16, 1.0, 1.0], hspace=0.38, wspace=0.34)
    legend_ax = fig.add_subplot(inner[0, :])
    legend_ax.axis("off")
    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)
    panel_letter(legend_ax, "c", x=-0.015, y=0.75)

    experiment_colors = {1: "#C6D0D5", 2: "#98ADB7", 3: "#638B9C", 4: CCF}
    experiment_markers = {1: "o", 2: "s", 3: "^", 4: "D"}
    handles = [
        plt.Line2D([], [], marker=experiment_markers[e], ls="", mfc=experiment_colors[e],
                   mec="white", mew=0.4, ms=4.2, label=f"E{e}")
        for e in [1, 2, 3, 4]
    ]
    legend_ax.legend(handles=handles, ncol=4, loc="center", columnspacing=0.9, handletextpad=0.35)
    legend_ax.text(0.99, 0.50, "n = 64 per target; cold/hot remain independent records",
                   ha="right", va="center", fontsize=4.6, color=MUTED)

    positions = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
    for target, (row, col) in zip(TARGETS, positions):
        ax = fig.add_subplot(inner[row, col])
        data = unified[unified.target == target]
        lower = float(min(data.measured.min(), data.predicted.min()))
        upper = float(max(data.measured.max(), data.predicted.max()))
        margin = max((upper - lower) * 0.08, 1e-6)
        lower -= margin
        upper += margin
        ax.plot([lower, upper], [lower, upper], color="#9AA4A9", lw=0.65, ls=(0, (3, 2)), zorder=1)
        for experiment in [1, 2, 3, 4]:
            subset = data[data.experiment == experiment]
            ax.scatter(
                subset.measured,
                subset.predicted,
                s=11,
                marker=experiment_markers[experiment],
                fc=experiment_colors[experiment],
                ec="white",
                lw=0.35,
                alpha=0.92,
                zorder=3,
            )
        color = TARGET_COLORS[target]
        ax.text(0.03, 0.96, SHORT[target], transform=ax.transAxes, ha="left", va="top",
                fontsize=5.3, color=color, fontweight="bold")
        row_metrics = metrics.loc[target]
        ax.text(
            0.97,
            0.06,
            f"$R_p$ {row_metrics.Rp:.3f}  |  nMAE {row_metrics.nMAE:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=4.1,
            color=color,
            fontweight="bold",
        )
        if target == "phenol_amino_ratio":
            ax.text(
                0.03,
                0.78,
                f"derived TP/FAA; closure {ratio_metrics['closure']:.1e}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=3.9,
                color=FUSION,
            )
        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_box_aspect(0.72)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(length=1.8, width=0.5, color="#879196", pad=1)
        ax.spines["left"].set_color("#9AA4A9")
        ax.spines["bottom"].set_color("#9AA4A9")
        if row == 2:
            ax.set_xlabel("measured", labelpad=1)
        if col == 0:
            ax.set_ylabel("predicted", labelpad=1)


def draw():
    gates, experts, unified = previous.load_data()
    expert_rp = previous.expert_rp_table(experts)
    _, _, _, ratio_metrics = previous.ratio_summary(unified)
    metrics = output_metrics(unified)

    fig = plt.figure(figsize=(7.2, 6.35))
    gs = fig.add_gridspec(
        3,
        1,
        left=0.075,
        right=0.985,
        bottom=0.060,
        top=0.975,
        hspace=0.34,
        height_ratios=[1.15, 0.95, 1.85],
    )

    previous.draw_panel_a(fig.add_subplot(gs[0, 0]))
    draw_route_ledger(fig.add_subplot(gs[1, 0]), gates, expert_rp, ratio_metrics)
    draw_calibration_atlas(fig, gs[2, 0], unified, metrics, ratio_metrics)

    fig.text(
        0.50,
        0.018,
        "Cold and hot measurements are independent records pooled without averaging; internal routing summaries are descriptive.",
        ha="center",
        fontsize=4.8,
        color=MUTED,
    )

    stem = OUT / "Figure4_dense_routing_calibration_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
    print(OUT)
