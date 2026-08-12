from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import make_figure5_rebuilt_v4 as previous


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "CCF-iCCF模型" / "02_统一模型结果"
OUT = ROOT / "绘图" / "CCF-iCCF_Figure5_single_optimization"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.4,
        "axes.labelsize": 6.0,
        "axes.titlesize": 5.8,
        "xtick.labelsize": 5.1,
        "ytick.labelsize": 5.2,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#27353B"
MUTED = "#697980"
AXIS = "#96A4AA"
GRID = "#E0E6E8"
TEAL = "#3E9789"
BLUE = "#356C8C"
VIOLET = "#7668A5"
GOLD = "#C8912E"
CORAL = "#C65C56"
GREY = "#AAB5BA"
EXPERIMENT_COLORS = [BLUE, TEAL, VIOLET, GOLD]

TARGETS = previous.TARGETS
SHORT = previous.SHORT
TARGET_LABELS = {
    "free_amino_acids": "Free amino acids",
    "caffeine": "Caffeine",
    "water_extract": "Water extract",
    "chlorophyll": "Chlorophyll",
    "tea_polyphenols": "Tea polyphenols",
    "phenol_amino_ratio": "Phenol/amino-acid ratio",
}


def style_metric_axis(ax, y_positions, xgrid=False):
    for y in y_positions:
        ax.axhline(y, color=GRID, lw=0.45, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=2.1, width=0.55, color=AXIS, pad=1.5)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.4)
        ax.set_axisbelow(True)


def value_text(ax, x, y, value, color, signed=False, decimals=2):
    label = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
    ax.text(x, y + 0.20, label, ha="center", va="bottom", fontsize=4.5,
            color=color, fontweight="bold")


def draw_fingerprint(fig, slot, summary, oof_summary, folds, uncertainty):
    sub = slot.subgridspec(1, 5, width_ratios=[1.0, 1.0, 1.55, 1.05, 1.1], wspace=0.43)
    y = np.arange(len(TARGETS))[::-1]
    labels = [TARGET_LABELS[target] for target in TARGETS]

    axes = [fig.add_subplot(sub[0, index]) for index in range(5)]
    for index, ax in enumerate(axes):
        ax.set_ylim(-0.60, 5.60)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if index == 0 else [])
        style_metric_axis(ax, y)

    test_values = summary.loc[TARGETS, "Rp"].to_numpy(float)
    ax = axes[0]
    ax.scatter(test_values, y, s=29, fc=TEAL, ec="white", lw=0.45, zorder=3)
    for yi, value in zip(y, test_values):
        value_text(ax, value, yi, value, TEAL)
    ax.set_xlim(0.40, 0.95)
    ax.set_xticks([0.5, 0.7, 0.9])
    ax.set_title("Exploratory\nrepeated-3 $R_p$", pad=7, fontweight="bold", color=INK)

    oof_values = oof_summary.loc[TARGETS, "OOF_Rp"].to_numpy(float)
    ax = axes[1]
    ax.axvline(0, color=AXIS, lw=0.65, ls=(0, (3, 2)))
    colors = [CORAL if value < 0 else BLUE for value in oof_values]
    ax.scatter(oof_values, y, s=29, c=colors, ec="white", lw=0.45, zorder=3)
    for yi, value, color in zip(y, oof_values, colors):
        value_text(ax, value, yi, value, color)
    ax.set_xlim(-0.32, 0.58)
    ax.set_xticks([-0.2, 0.2, 0.5])
    ax.set_title("Internal pooled\nOOF $R_p$", pad=7, fontweight="bold", color=INK)

    ax = axes[2]
    ax.axvline(0, color=AXIS, lw=0.65, ls=(0, (3, 2)))
    for yi, target in zip(y, TARGETS):
        values = folds.loc[target, [1, 2, 3, 4]].to_numpy(float)
        minimum, maximum = float(values.min()), float(values.max())
        ax.plot([minimum, maximum], [yi, yi], color=GREY, lw=1.2,
                solid_capstyle="round", zorder=1)
        if minimum < 0:
            ax.plot([minimum, min(0, maximum)], [yi, yi], color=CORAL, lw=1.35,
                    solid_capstyle="round", zorder=2)
        point_colors = [CORAL if value < 0 else GREY for value in values]
        ax.scatter(values, np.full(4, yi), s=17, c=point_colors, ec="white", lw=0.35, zorder=3)
        median = float(np.median(values))
        ax.scatter(median, yi, s=24, marker="D", fc=INK, ec="white", lw=0.4, zorder=4)
        ax.text(0.99, yi + 0.20, f"range {maximum - minimum:.2f}", ha="right",
                va="bottom", fontsize=4.3, color=CORAL if minimum < 0 else MUTED,
                fontweight="bold" if minimum < 0 else "normal")
    ax.set_xlim(-0.60, 1.02)
    ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
    ax.set_title("LOEO folds\nmin–max and median", pad=7, fontweight="bold", color=INK)

    calibration_delta = (
        summary.loc[TARGETS, "Rp"]
        - summary.loc[TARGETS, "base_Rp_before_batch_calibration"]
    ).to_numpy(float)
    ax = axes[3]
    ax.axvline(0, color=AXIS, lw=0.65)
    for yi, value in zip(y, calibration_delta):
        display_value = 0.0 if abs(value) < 0.0005 else value
        color = MUTED if display_value == 0 else TEAL if display_value > 0 else CORAL
        ax.plot([0, display_value], [yi, yi], color=color, lw=1.2, zorder=1)
        ax.scatter(display_value, yi, s=27, fc=color, ec="white", lw=0.4, zorder=3)
        value_text(ax, display_value, yi, display_value, color,
                   signed=display_value != 0, decimals=3)
    ax.set_xlim(-0.032, 0.078)
    ax.set_xticks([-0.02, 0.02, 0.06])
    ax.set_title("Batch calibration\n" + r"$\Delta R_p$", pad=7, fontweight="bold", color=INK)

    ax = axes[4]
    ax.axvline(0, color=AXIS, lw=0.65, ls=(0, (3, 2)))
    for yi, target in zip(y, TARGETS):
        value = uncertainty.get(target, np.nan)
        if np.isfinite(value):
            color = VIOLET if value > 0 else CORAL
            ax.scatter(value, yi, s=28, fc=color, ec="white", lw=0.4, zorder=3)
            value_text(ax, value, yi, value, color, signed=True)
        else:
            ax.text(0.0, yi, "n/a", ha="center", va="center", fontsize=4.7,
                    color=MUTED, fontstyle="italic")
    ax.set_xlim(-0.34, 0.18)
    ax.set_xticks([-0.3, 0.0, 0.15])
    ax.set_title("Uncertainty–error\n" + r"Spearman $\rho$", pad=7, fontweight="bold", color=INK)


def draw():
    summary = pd.read_csv(RESULT / "summary_metrics.csv").set_index("target").loc[TARGETS]
    oof = pd.read_csv(RESULT / "oof_predictions.csv")
    oof_summary, fold_long = previous.derive_oof(oof)
    fold_matrix = fold_long.pivot(index="target", columns="experiment", values="fold_Rp").loc[
        TARGETS, [1, 2, 3, 4]
    ]

    predictions = pd.read_csv(RESULT / "predictions.csv")
    uncertainty = {}
    for target, data in predictions.groupby("target"):
        data = data.copy()
        data["absolute_error"] = (data.predicted - data.measured).abs()
        valid = data[["predictive_std", "absolute_error"]].dropna()
        uncertainty[target] = (
            valid.predictive_std.corr(valid.absolute_error, method="spearman")
            if len(valid) >= 3
            else np.nan
        )

    fig = plt.figure(figsize=(7.2, 6.25))
    outer = fig.add_gridspec(
        2,
        7,
        left=0.17,
        right=0.98,
        bottom=0.075,
        top=0.90,
        height_ratios=[1.05, 0.90],
        hspace=0.42,
        wspace=0.68,
    )

    fig.text(0.045, 0.965, "a", ha="left", va="top", fontsize=8.0,
             fontweight="bold", color=INK)
    fig.text(0.075, 0.965, "Target-wise reliability fingerprint", ha="left", va="top",
             fontsize=6.5, fontweight="bold", color=INK)
    draw_fingerprint(fig, outer[0, :], summary, oof_summary, fold_matrix, uncertainty)

    ax_b = fig.add_subplot(outer[1, :3])
    fold_median = fold_matrix.median(axis=1)
    negative_folds = (fold_matrix < 0).sum(axis=1)
    low, high = -0.34, 0.83
    ax_b.plot([low, high], [low, high], color=AXIS, lw=0.75, ls=(0, (3, 2)), zorder=1)
    ax_b.axvline(0, color=GRID, lw=0.6)
    ax_b.axhline(0, color=GRID, lw=0.6)
    negative_colors = {0: TEAL, 1: GOLD, 2: CORAL, 3: CORAL, 4: CORAL}
    offsets = {
        "FAA": (0.025, 0.020),
        "CAF": (0.025, -0.045),
        "WE": (0.025, -0.045),
        "CHL": (0.025, 0.020),
        "TP": (-0.100, 0.025),
        "P/A": (-0.120, -0.050),
    }
    for target in TARGETS:
        x = float(fold_median.loc[target])
        y = float(oof_summary.loc[target, "OOF_Rp"])
        count = int(negative_folds.loc[target])
        color = negative_colors[count]
        ax_b.scatter(x, y, s=37, fc=color, ec="white", lw=0.55, zorder=3)
        dx, dy = offsets[SHORT[target]]
        ax_b.text(x + dx, y + dy, SHORT[target], fontsize=5.0, color=INK,
                  fontweight="bold")
    ax_b.set_xlim(low, high)
    ax_b.set_ylim(low, high)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set_xlabel("Median LOEO-fold $R_p$")
    ax_b.set_ylabel("Internal pooled OOF $R_p$")
    ax_b.set_title("b   Cross-experiment stability map", loc="left", pad=5,
                   fontsize=6.1, fontweight="bold", color=INK)
    ax_b.spines["left"].set_color(AXIS)
    ax_b.spines["bottom"].set_color(AXIS)
    ax_b.tick_params(length=2.2, width=0.55, color=AXIS, pad=1.5)
    ax_b.grid(color=GRID, lw=0.4)
    ax_b.set_axisbelow(True)
    legend = [
        Line2D([], [], marker="o", ls="", mfc=TEAL, mec="white", ms=4.2, label="0 negative folds"),
        Line2D([], [], marker="o", ls="", mfc=GOLD, mec="white", ms=4.2, label="1 negative fold"),
        Line2D([], [], marker="o", ls="", mfc=CORAL, mec="white", ms=4.2, label="3 negative folds"),
    ]
    ax_b.legend(handles=legend, loc="upper left", frameon=False, fontsize=4.5,
                handletextpad=0.3, borderaxespad=0.2)

    ax_c = fig.add_subplot(outer[1, 3:])
    for experiment, color in zip([1, 2, 3, 4], EXPERIMENT_COLORS):
        history = pd.read_csv(RESULT / f"training_history_exp{experiment}.csv")
        gap = history.validation_loss - history.train_loss
        ax_c.plot(history.epoch, gap, color=color, lw=1.25, zorder=2)
        ax_c.scatter(history.epoch.iloc[0], gap.iloc[0], s=23, fc="white", ec=color,
                     lw=0.9, zorder=3)
        ax_c.text(history.epoch.iloc[-1] + 0.42, gap.iloc[-1],
                  f"E{experiment}  {gap.iloc[-1]:.2f}", ha="left", va="center",
                  fontsize=4.9, color=color, fontweight="bold")
    ax_c.axhline(0, color=AXIS, lw=0.65)
    ax_c.axvline(1, color=AXIS, lw=0.65, ls=(0, (3, 2)))
    ax_c.text(1.35, 0.525, "selected checkpoint", ha="left", va="top",
              fontsize=4.6, color=MUTED)
    ax_c.set_xlim(0.5, 25.8)
    ax_c.set_ylim(0.0, 0.55)
    ax_c.set_xlabel("Epoch")
    ax_c.set_ylabel("Validation loss - training loss")
    ax_c.set_title("c   Optimization divergence after early stopping", loc="left", pad=5,
                   fontsize=6.1, fontweight="bold", color=INK)
    ax_c.spines["left"].set_color(AXIS)
    ax_c.spines["bottom"].set_color(AXIS)
    ax_c.tick_params(length=2.2, width=0.55, color=AXIS, pad=1.5)
    ax_c.grid(axis="y", color=GRID, lw=0.45)
    ax_c.set_axisbelow(True)

    stem = OUT / "Figure5_reliability_fingerprint_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    draw()
