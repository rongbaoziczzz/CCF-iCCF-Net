from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

import make_figure3_revised_v5 as prev


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "绘图" / "CCF-iCCF_Figure3_single_optimization"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.3,
        "axes.titlesize": 6.7,
        "axes.labelsize": 6.2,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.1,
        "axes.linewidth": 0.62,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#2E353A"
OURS = "#245D78"
IMAGE = "#D29A37"
SPECTRA = "#4B9789"
NEUTRALS = ["#C9CFD2", "#ADB6BA", "#929DA2", "#707E84"]
REMAINDER = "#E1E5E7"
GRID = "#DDE3E5"
MUTED = "#77848A"

TARGETS = prev.TARGETS
TARGET_SHORT = prev.TARGET_SHORT
TARGET_LONG = prev.TARGET_LONG
METHODS = prev.METHODS


def letter(ax, label, x=-0.10, y=1.035):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color=INK,
    )


def style(ax, grid=None):
    ax.tick_params(length=2.2, width=0.55, color="#879196", pad=2)
    ax.spines["left"].set_color("#9AA4A9")
    ax.spines["bottom"].set_color("#9AA4A9")
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def save(fig):
    stem = OUT / "Figure3_refined_winshare_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw():
    comp, modality, unified, classical, ranks, win_rates = prev.build_data()

    fig = plt.figure(figsize=(7.2, 5.10))
    gs = fig.add_gridspec(
        2,
        6,
        left=0.075,
        right=0.985,
        bottom=0.110,
        top=0.950,
        hspace=0.44,
        wspace=0.64,
        height_ratios=[0.90, 1.12],
    )

    # a: compact five-model rank trajectory, excluding the internal experts.
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(TARGETS))
    baseline_markers = ["o", "s", "^", "v"]
    for idx, (method, col) in enumerate(METHODS):
        y = ranks.loc[TARGETS, col].to_numpy(float)
        if method == "CCF-iCCF":
            ax.plot(
                x,
                y,
                color=OURS,
                lw=1.9,
                marker="D",
                ms=4.7,
                mfc=OURS,
                mec="white",
                mew=0.45,
                zorder=5,
            )
            for xi, yi, value, target in zip(x, y, comp.loc[TARGETS, col], TARGETS):
                if target != "phenol_amino_ratio":
                    ax.text(
                        xi,
                        yi - 0.16,
                        f"{value:.3f}",
                        ha="center",
                        va="top",
                        fontsize=4.8,
                        color=OURS,
                        fontweight="bold",
                    )
        else:
            color = NEUTRALS[idx]
            ax.plot(
                x,
                y,
                color=color,
                lw=0.86,
                marker=baseline_markers[idx],
                ms=3.1,
                mfc="white",
                mec=color,
                mew=0.65,
                zorder=2,
            )

    for idx, (method, col) in enumerate(METHODS):
        rank = ranks.loc["phenol_amino_ratio", col]
        color = OURS if method == "CCF-iCCF" else NEUTRALS[idx]
        endpoint = "CCF-iCCF  0.875" if method == "CCF-iCCF" else method
        ax.text(
            5.10,
            rank,
            endpoint,
            ha="left",
            va="center",
            fontsize=4.8,
            color=color,
            fontweight="bold" if method == "CCF-iCCF" else "normal",
        )

    ours_col = "unified_CCF_iCCF_Net"
    ax.text(
        0.99,
        1.025,
        f"CCF-iCCF: mean rank {ranks[ours_col].mean():.2f}  |  rank 1 in {int((ranks[ours_col] == 1).sum())}/6 targets",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.2,
        color=OURS,
        fontweight="bold",
    )
    ax.set_xlim(-0.35, 5.75)
    ax.set_ylim(5.22, 0.78)
    ax.set_xticks(x, TARGET_SHORT)
    ax.set_yticks(range(1, 6), [f"rank {i}" for i in range(1, 6)])
    ax.set_ylabel("rank among five models")
    letter(ax, "a", x=-0.06, y=1.025)
    style(ax, "y")

    # b: image-only, spectra-only and complete-model modality ladder.
    ax = fig.add_subplot(gs[1, :2])
    yy = np.arange(len(TARGETS))[::-1]
    for yi, target in zip(yy, TARGETS):
        image = modality.loc[target, "image_only_CCF_Net"]
        spectra = modality.loc[target, "spectra_only_CCF_Net"]
        complete = modality.loc[target, "current_unified_CCF_iCCF_Net"]
        gain = complete - max(image, spectra)
        ax.plot(
            [min(image, spectra, complete), max(image, spectra, complete)],
            [yi, yi],
            color="#D3D9DB",
            lw=1.35,
            solid_capstyle="round",
        )
        ax.scatter(image, yi, s=22, marker="s", fc=IMAGE, ec="white", lw=0.4, zorder=3)
        ax.scatter(spectra, yi, s=22, marker="o", fc=SPECTRA, ec="white", lw=0.4, zorder=3)
        ax.scatter(complete, yi, s=30, marker="D", fc=OURS, ec="white", lw=0.4, zorder=4)
        ax.text(
            complete + 0.035,
            yi,
            f"{gain:+.3f}",
            ha="left",
            va="center",
            fontsize=4.8,
            color=OURS,
            fontweight="bold",
        )
    ax.set_yticks(yy, TARGET_LONG)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("$R_p$   |   labels: CCF-iCCF - best single modality")
    handles = [
        plt.Line2D([], [], marker="s", ls="", mfc=IMAGE, mec="white", ms=4, label="image only"),
        plt.Line2D([], [], marker="o", ls="", mfc=SPECTRA, mec="white", ms=4, label="spectra only"),
        plt.Line2D([], [], marker="D", ls="", mfc=OURS, mec="white", ms=4, label="CCF-iCCF"),
    ]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=0.65)
    letter(ax, "b", x=-0.15)
    style(ax, "x")

    # c: pooled normalized absolute-error empirical distributions.
    ax = fig.add_subplot(gs[1, 2:4])
    frames = []
    baseline_mapping = [
        ("PLSR", "PLSR"),
        ("SVR-Linear", "Linear SVR"),
        ("KNN", "KNN"),
        ("Bayesian-GPR", "Bayesian GPR"),
    ]
    for raw, display in baseline_mapping:
        data = classical[classical.algorithm == raw].copy()
        data["method"] = display
        frames.append(data[["target", "measured", "predicted", "method"]])
    ours = unified[["target", "measured", "predicted"]].copy()
    ours["method"] = "CCF-iCCF"
    frames.append(ours)
    errors = pd.concat(frames, ignore_index=True)
    scales = errors.groupby("target").measured.std()
    errors["normalized_abs_error"] = errors.apply(
        lambda row: abs(row.predicted - row.measured) / scales.loc[row.target], axis=1
    )
    line_colors = {
        "PLSR": NEUTRALS[0],
        "Linear SVR": NEUTRALS[1],
        "KNN": NEUTRALS[2],
        "Bayesian GPR": NEUTRALS[3],
        "CCF-iCCF": OURS,
    }
    for method in ["PLSR", "Linear SVR", "KNN", "Bayesian GPR", "CCF-iCCF"]:
        values = np.sort(errors.loc[errors.method == method, "normalized_abs_error"].dropna().to_numpy())
        probability = np.arange(1, len(values) + 1) / len(values)
        ax.plot(
            values,
            probability,
            color=line_colors[method],
            lw=1.55 if method == "CCF-iCCF" else 0.82,
            label=method,
        )
    ax.set_xlim(0, 2.35)
    ax.set_ylim(0, 1)
    ax.set_xlabel("normalized absolute error")
    ax.set_ylabel("empirical cumulative probability")
    ax.legend(ncol=2, loc="lower right", columnspacing=0.65)
    ax.text(
        0.02,
        0.96,
        "n = 384 predictions per method",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=4.7,
        color=MUTED,
    )
    letter(ax, "c", x=-0.14)
    style(ax)

    # d: direct 100% win-share bars; means summarize four paired baseline comparisons.
    ax = fig.add_subplot(gs[1, 4:])
    mean_win = win_rates.groupby("target").win_rate.mean().reindex(TARGETS)
    yy = np.arange(len(TARGETS))[::-1]
    for yi, target in zip(yy, TARGETS):
        ours_pct = float(mean_win.loc[target] * 100)
        baseline_pct = 100 - ours_pct
        ax.barh(yi, ours_pct, height=0.58, color=OURS, edgecolor="white", linewidth=0.55, zorder=2)
        ax.barh(
            yi,
            baseline_pct,
            left=ours_pct,
            height=0.58,
            color=REMAINDER,
            edgecolor="white",
            linewidth=0.55,
            zorder=2,
        )
        ax.text(
            ours_pct / 2,
            yi,
            f"{ours_pct:.1f}%",
            ha="center",
            va="center",
            fontsize=5.0,
            color="white",
            fontweight="bold",
            zorder=4,
        )
        ax.text(
            ours_pct + baseline_pct / 2,
            yi,
            f"{baseline_pct:.1f}%",
            ha="center",
            va="center",
            fontsize=4.8,
            color="#647075",
            zorder=4,
        )
    ax.axvline(50, color="#5F6B70", lw=0.72, ls=(0, (3, 2)), zorder=5)
    ax.set_yticks(yy, TARGET_SHORT)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100"])
    ax.set_xlabel("mean share of paired records (%)")
    ax.set_ylim(-0.52, 5.52)
    legend_handles = [
        Patch(facecolor=OURS, edgecolor="none", label="CCF-iCCF lower error"),
        Patch(facecolor=REMAINDER, edgecolor="none", label="classical model lower error"),
    ]
    ax.legend(
        handles=legend_handles,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.08),
        columnspacing=0.8,
        handlelength=1.1,
    )
    ax.text(
        0.0,
        1.015,
        "mean of four paired comparisons; n = 64 each; exact ties split equally",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=4.4,
        color=MUTED,
    )
    letter(ax, "d", x=-0.15, y=1.035)
    style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.text(
        0.50,
        0.025,
        "Cold and hot measurements are independent records and are pooled without averaging.",
        ha="center",
        fontsize=5.0,
        color=MUTED,
    )
    save(fig)


if __name__ == "__main__":
    draw()
    print(OUT)
