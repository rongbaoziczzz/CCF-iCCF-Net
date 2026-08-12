from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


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
        "axes.labelsize": 6.1,
        "axes.titlesize": 6.2,
        "xtick.labelsize": 5.3,
        "ytick.labelsize": 5.3,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#26343A"
MUTED = "#66777F"
AXIS = "#94A2A8"
GRID = "#DEE5E7"
FOLD = "#AAB5BA"
TEAL = "#3F9A8B"
BLUE = "#376D8E"
VIOLET = "#7667A5"
GOLD = "#C6922F"
CORAL = "#C65B56"
EXPERIMENT_COLORS = [BLUE, TEAL, VIOLET, GOLD]

TARGETS = [
    "free_amino_acids",
    "caffeine",
    "water_extract",
    "chlorophyll",
    "tea_polyphenols",
    "phenol_amino_ratio",
]
SHORT = {
    "free_amino_acids": "FAA",
    "caffeine": "CAF",
    "water_extract": "WE",
    "chlorophyll": "CHL",
    "tea_polyphenols": "TP",
    "phenol_amino_ratio": "P/A",
}
NAMES = {
    "free_amino_acids": "Free amino acids",
    "caffeine": "Caffeine",
    "water_extract": "Water extract",
    "chlorophyll": "Chlorophyll",
    "tea_polyphenols": "Tea polyphenols",
    "phenol_amino_ratio": "Phenol/amino-acid ratio",
}


def rp(measured, predicted):
    measured = np.asarray(measured, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if measured.size < 3 or np.std(measured) == 0 or np.std(predicted) == 0:
        return np.nan
    return float(np.corrcoef(measured, predicted)[0, 1])


def derive_oof(oof):
    summary_rows = []
    fold_rows = []
    for target in TARGETS[:-1]:
        data = oof[oof.target == target]
        summary_rows.append((target, rp(data.measured, data.predicted)))
        for experiment, fold in data.groupby("experiment"):
            fold_rows.append((target, int(experiment), rp(fold.measured, fold.predicted)))

    faa = oof[oof.target == "free_amino_acids"][
        ["sample_id", "experiment", "measured", "predicted"]
    ].rename(columns={"measured": "faa_m", "predicted": "faa_p"})
    tp = oof[oof.target == "tea_polyphenols"][
        ["sample_id", "experiment", "measured", "predicted"]
    ].rename(columns={"measured": "tp_m", "predicted": "tp_p"})
    ratio = faa.merge(tp, on=["sample_id", "experiment"], how="inner")
    ratio["measured"] = ratio.tp_m / ratio.faa_m
    ratio["predicted"] = ratio.tp_p / ratio.faa_p
    summary_rows.append(("phenol_amino_ratio", rp(ratio.measured, ratio.predicted)))
    for experiment, fold in ratio.groupby("experiment"):
        fold_rows.append(
            ("phenol_amino_ratio", int(experiment), rp(fold.measured, fold.predicted))
        )
    return (
        pd.DataFrame(summary_rows, columns=["target", "OOF_Rp"]).set_index("target"),
        pd.DataFrame(fold_rows, columns=["target", "experiment", "fold_Rp"]),
    )


def style_axis(ax, grid_axis=None):
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=2.2, width=0.55, color=AXIS, pad=1.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def panel_text(fig, x, y, letter, title):
    fig.text(x, y, letter, ha="left", va="top", fontsize=8.0, fontweight="bold", color=INK)
    fig.text(x + 0.028, y, title, ha="left", va="top", fontsize=6.3,
             fontweight="bold", color=INK)


def draw_target_evidence(ax, target, folds, oof_value, test_value, show_ylabels):
    values = folds.loc[target, [1, 2, 3, 4]].to_numpy(float)
    y_exp = np.array([4.0, 3.0, 2.0, 1.0])

    ax.axvline(0, color=AXIS, lw=0.65, ls=(0, (3, 2)), zorder=0)
    for y, value in zip(y_exp, values):
        color = CORAL if value < 0 else FOLD
        ax.plot([0, value], [y, y], color=color, lw=1.15, solid_capstyle="round", zorder=1)
        ax.scatter(value, y, s=25, fc=color, ec="white", lw=0.45, zorder=3)
        if value < 0:
            ax.text(value - 0.035, y, f"{value:.2f}", ha="right", va="center",
                    fontsize=4.6, color=CORAL, fontweight="bold")

    ax.plot([oof_value, test_value], [0, 0], color="#A8B4B9", lw=1.35, zorder=1)
    ax.scatter(oof_value, 0, s=27, marker="D", fc=INK, ec="white", lw=0.45, zorder=4)
    ax.scatter(test_value, 0, s=40, marker="o", fc="white", ec=TEAL, lw=1.2, zorder=4)
    ax.text(oof_value, -0.30, f"{oof_value:.2f}", ha="center", va="top", fontsize=4.5, color=INK)
    ax.text(test_value, 0.29, f"{test_value:.2f}", ha="center", va="bottom",
            fontsize=4.5, color=TEAL, fontweight="bold")

    ax.set_xlim(-0.65, 1.02)
    ax.set_ylim(-0.62, 4.65)
    ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([4, 3, 2, 1, 0])
    if show_ylabels:
        ax.set_yticklabels(["E1", "E2", "E3", "E4", "OOF / test"])
    else:
        ax.set_yticklabels([])
    ax.set_title(f"{SHORT[target]} | {NAMES[target]}", loc="left", pad=3.5,
                 fontsize=5.7, fontweight="bold", color=INK)
    style_axis(ax)


def draw():
    summary = pd.read_csv(RESULT / "summary_metrics.csv").set_index("target").loc[TARGETS]
    oof = pd.read_csv(RESULT / "oof_predictions.csv")
    oof_summary, fold_long = derive_oof(oof)
    fold_matrix = fold_long.pivot(index="target", columns="experiment", values="fold_Rp").loc[
        TARGETS, [1, 2, 3, 4]
    ]

    fig = plt.figure(figsize=(7.2, 6.55))
    outer = fig.add_gridspec(
        2,
        6,
        left=0.075,
        right=0.975,
        bottom=0.075,
        top=0.925,
        height_ratios=[1.55, 0.95],
        hspace=0.28,
        wspace=0.65,
    )

    panel_text(fig, 0.042, 0.972, "a", "Cross-experiment evidence by target")
    top = outer[0, :].subgridspec(2, 3, hspace=0.34, wspace=0.26)
    for index, target in enumerate(TARGETS):
        ax = fig.add_subplot(top[index // 3, index % 3])
        draw_target_evidence(
            ax,
            target,
            fold_matrix,
            float(oof_summary.loc[target, "OOF_Rp"]),
            float(summary.loc[target, "Rp"]),
            show_ylabels=index % 3 == 0,
        )
        if index // 3 == 1:
            ax.set_xlabel("$R_p$", labelpad=1)
        else:
            ax.set_xticklabels([])

    legend_handles = [
        Line2D([], [], marker="o", ls="", mfc=FOLD, mec="white", ms=4.2, label="LOEO fold"),
        Line2D([], [], marker="o", ls="", mfc=CORAL, mec="white", ms=4.2, label="negative fold"),
        Line2D([], [], marker="D", ls="", mfc=INK, mec="white", ms=4.1, label="internal OOF"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=TEAL, mew=1.0, ms=4.8,
               label="exploratory repeated-3"),
    ]
    fig.legend(legend_handles, [h.get_label() for h in legend_handles], ncol=4,
               loc="upper right", bbox_to_anchor=(0.975, 0.982), frameon=False,
               handletextpad=0.35, columnspacing=0.85, fontsize=5.1)

    ax_b = fig.add_subplot(outer[1, :2])
    low, high = -0.35, 0.97
    ax_b.plot([low, high], [low, high], color=AXIS, lw=0.75, ls=(0, (3, 2)), zorder=1)
    label_offsets = {
        "FAA": (0.025, 0.015),
        "CAF": (0.025, -0.040),
        "WE": (0.025, 0.020),
        "CHL": (0.025, -0.035),
        "TP": (0.025, 0.020),
        "P/A": (-0.115, 0.020),
    }
    for target in TARGETS:
        x = float(oof_summary.loc[target, "OOF_Rp"])
        y = float(summary.loc[target, "Rp"])
        label = SHORT[target]
        ax_b.scatter(x, y, s=31, fc=TEAL, ec="white", lw=0.55, zorder=3)
        dx, dy = label_offsets[label]
        ax_b.text(x + dx, y + dy, label, fontsize=5.0, color=INK, fontweight="bold")
    ax_b.set_xlim(low, high)
    ax_b.set_ylim(low, high)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set_xlabel("Internal OOF $R_p$")
    ax_b.set_ylabel("Exploratory repeated-3 $R_p$")
    ax_b.set_title("b   OOF–test concordance", loc="left", pad=5, fontweight="bold", color=INK)
    style_axis(ax_b, "both")

    ax_c = fig.add_subplot(outer[1, 2:])
    for experiment, color in zip([1, 2, 3, 4], EXPERIMENT_COLORS):
        history = pd.read_csv(RESULT / f"training_history_exp{experiment}.csv")
        gap = history.validation_loss - history.train_loss
        ax_c.plot(history.epoch, gap, color=color, lw=1.25, zorder=2)
        ax_c.scatter(history.epoch.iloc[0], gap.iloc[0], s=23, fc="white", ec=color,
                     lw=0.9, zorder=3)
        ax_c.text(history.epoch.iloc[-1] + 0.45, gap.iloc[-1],
                  f"E{experiment}  {gap.iloc[-1]:.2f}", ha="left", va="center",
                  fontsize=5.0, color=color, fontweight="bold")
    ax_c.axhline(0, color=AXIS, lw=0.65)
    ax_c.axvline(1, color=AXIS, lw=0.65, ls=(0, (3, 2)))
    ax_c.text(1.35, 0.525, "restored checkpoint", ha="left", va="top",
              fontsize=4.7, color=MUTED)
    ax_c.set_xlim(0.5, 25.8)
    ax_c.set_ylim(0.0, 0.55)
    ax_c.set_xlabel("Epoch")
    ax_c.set_ylabel("Validation loss - training loss")
    ax_c.set_title("c   Early-stopping loss gap", loc="left", pad=5,
                   fontweight="bold", color=INK)
    style_axis(ax_c, "y")

    stem = OUT / "Figure5_rebuilt_generalization_evidence_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    draw()
