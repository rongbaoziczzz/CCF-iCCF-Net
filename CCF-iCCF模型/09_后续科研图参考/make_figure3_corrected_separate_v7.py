from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

import make_figure3_revised_v5 as source


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "绘图" / "CCF-iCCF_Figure3_separate_original_panels"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.4,
        "axes.labelsize": 6.3,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "legend.fontsize": 5.2,
        "axes.linewidth": 0.65,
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

TARGETS = source.TARGETS
TARGET_SHORT = source.TARGET_SHORT
TARGET_LONG = source.TARGET_LONG
METHODS = source.METHODS


def style_axes(ax, grid=None):
    ax.tick_params(length=2.2, width=0.55, color="#879196", pad=2)
    ax.spines["left"].set_color("#9AA4A9")
    ax.spines["bottom"].set_color("#9AA4A9")
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def panel_letter(ax, label, x=-0.11, y=1.035):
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


def save_original(fig, stem_name):
    stem = OUT / stem_name
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)


def make_error_frame(unified, classical):
    frames = []
    mappings = [
        ("PLSR", "PLSR"),
        ("SVR-Linear", "Linear SVR"),
        ("KNN", "KNN"),
        ("Bayesian-GPR", "Bayesian GPR"),
    ]
    for raw, display in mappings:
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
    return errors


def draw_panel_a(ax, comp, ranks, add_letter=True):
    x = np.arange(len(TARGETS))
    baseline_markers = ["o", "s", "^", "v"]

    for idx, (method, column) in enumerate(METHODS):
        y = ranks.loc[TARGETS, column].to_numpy(float)
        if method == "CCF-iCCF":
            ax.plot(
                x,
                y,
                color=OURS,
                lw=1.95,
                marker="D",
                ms=4.8,
                mfc=OURS,
                mec="white",
                mew=0.5,
                zorder=5,
            )
            for xi, yi, value, target in zip(x, y, comp.loc[TARGETS, column], TARGETS):
                if target != "phenol_amino_ratio":
                    ax.text(
                        xi,
                        yi - 0.13,
                        f"{value:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=5.0,
                        color=OURS,
                        fontweight="bold",
                    )
        else:
            color = NEUTRALS[idx]
            ax.plot(
                x,
                y,
                color=color,
                lw=0.88,
                marker=baseline_markers[idx],
                ms=3.2,
                mfc="white",
                mec=color,
                mew=0.65,
                zorder=2,
            )

    for idx, (method, column) in enumerate(METHODS):
        rank = ranks.loc["phenol_amino_ratio", column]
        color = OURS if method == "CCF-iCCF" else NEUTRALS[idx]
        endpoint = "CCF-iCCF  0.875" if method == "CCF-iCCF" else method
        ax.text(
            5.10,
            rank,
            endpoint,
            ha="left",
            va="center",
            fontsize=4.9,
            color=color,
            fontweight="bold" if method == "CCF-iCCF" else "normal",
        )

    ours_column = "unified_CCF_iCCF_Net"
    ax.text(
        0.99,
        1.025,
        f"CCF-iCCF: mean rank {ranks[ours_column].mean():.2f}  |  rank 1 in {int((ranks[ours_column] == 1).sum())}/6 targets",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.3,
        color=OURS,
        fontweight="bold",
    )
    ax.set_xlim(-0.35, 5.75)
    ax.set_ylim(5.22, 0.55)
    ax.set_xticks(x, TARGET_SHORT)
    ax.set_yticks(range(1, 6), [f"rank {i}" for i in range(1, 6)])
    ax.set_ylabel("rank among five models")
    if add_letter:
        panel_letter(ax, "a", x=-0.065, y=1.025)
    style_axes(ax, "y")


def draw_panel_b(ax, modality, add_letter=True):
    yy = np.arange(len(TARGETS))[::-1]
    for yi, target in zip(yy, TARGETS):
        image = float(modality.loc[target, "image_only_CCF_Net"])
        spectra = float(modality.loc[target, "spectra_only_CCF_Net"])
        complete = float(modality.loc[target, "current_unified_CCF_iCCF_Net"])
        gain = complete - max(image, spectra)

        ax.plot(
            [min(image, spectra, complete), max(image, spectra, complete)],
            [yi, yi],
            color="#D3D9DB",
            lw=1.35,
            solid_capstyle="round",
            zorder=1,
        )

        # A symmetric vertical dodge reveals nearly coincident spectra and complete-model values.
        close_pair = abs(complete - spectra) < 0.025
        spectra_y = yi + 0.075 if close_pair else yi
        complete_y = yi - 0.075 if close_pair else yi
        if close_pair:
            ax.plot([spectra, spectra], [yi, spectra_y], color="#C6CFD2", lw=0.55, zorder=1)
            ax.plot([complete, complete], [yi, complete_y], color="#C6CFD2", lw=0.55, zorder=1)

        ax.scatter(image, yi, s=23, marker="s", fc=IMAGE, ec="white", lw=0.45, zorder=3)
        ax.scatter(spectra, spectra_y, s=24, marker="o", fc=SPECTRA, ec="white", lw=0.55, zorder=4)
        ax.scatter(complete, complete_y, s=31, marker="D", fc=OURS, ec="white", lw=0.55, zorder=5)
        ax.text(
            complete + 0.038,
            complete_y,
            rf"$\Delta$ {gain:+.3f}",
            ha="left",
            va="center",
            fontsize=4.8,
            color=OURS,
            fontweight="bold",
        )

    ax.set_yticks(yy, TARGET_LONG)
    ax.set_xlim(0, 1.08)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("$R_p$")
    handles = [
        plt.Line2D([], [], marker="s", ls="", mfc=IMAGE, mec="white", ms=4.2, label="image only"),
        plt.Line2D([], [], marker="o", ls="", mfc=SPECTRA, mec="white", ms=4.2, label="spectra only"),
        plt.Line2D([], [], marker="D", ls="", mfc=OURS, mec="white", ms=4.2, label="CCF-iCCF"),
    ]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=0.65)
    if add_letter:
        panel_letter(ax, "b", x=-0.16)
    style_axes(ax, "x")


def draw_panel_c(ax, errors, add_letter=True):
    methods = ["PLSR", "Linear SVR", "KNN", "Bayesian GPR", "CCF-iCCF"]
    colors = {
        "PLSR": NEUTRALS[0],
        "Linear SVR": NEUTRALS[1],
        "KNN": NEUTRALS[2],
        "Bayesian GPR": NEUTRALS[3],
        "CCF-iCCF": OURS,
    }
    line_styles = {
        "PLSR": "-",
        "Linear SVR": (0, (4, 1.6)),
        "KNN": (0, (1.2, 1.4)),
        "Bayesian GPR": (0, (5, 1.5, 1.2, 1.5)),
        "CCF-iCCF": "-",
    }
    for method in methods:
        values = np.sort(errors.loc[errors.method == method, "normalized_abs_error"].dropna().to_numpy())
        probability = np.arange(1, len(values) + 1) / len(values)
        ax.step(
            values,
            probability,
            where="post",
            color=colors[method],
            ls=line_styles[method],
            lw=1.6 if method == "CCF-iCCF" else 0.85,
            label=method,
        )
    ax.set_xlim(0, 2.35)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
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
        fontsize=4.8,
        color=MUTED,
    )
    if add_letter:
        panel_letter(ax, "c", x=-0.14)
    style_axes(ax)


def draw_panel_d(ax, win_rates, add_letter=True, wide=False):
    mean_win = win_rates.groupby("target").win_rate.mean().reindex(TARGETS)
    yy = np.arange(len(TARGETS))[::-1]
    for yi, target in zip(yy, TARGETS):
        ours_pct = float(mean_win.loc[target] * 100)
        comparator_pct = 100 - ours_pct
        ax.barh(yi, ours_pct, height=0.58, color=OURS, edgecolor="white", linewidth=0.55, zorder=2)
        ax.barh(
            yi,
            comparator_pct,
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
            fontsize=5.1,
            color="white",
            fontweight="bold",
            zorder=4,
        )
        ax.text(
            ours_pct + comparator_pct / 2,
            yi,
            f"{comparator_pct:.1f}%",
            ha="center",
            va="center",
            fontsize=4.9,
            color="#647075",
            zorder=4,
        )

    ax.axvline(50, color="#5F6B70", lw=0.72, ls=(0, (3, 2)), zorder=5)
    ax.set_yticks(yy, TARGET_SHORT)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100"])
    ax.set_xlabel("mean share of paired records (%)")
    ax.set_ylim(-0.52, 5.52)
    handles = [
        Patch(facecolor=OURS, edgecolor="none", label="CCF-iCCF lower error"),
        Patch(facecolor=REMAINDER, edgecolor="none", label="classical comparator lower error"),
    ]
    ax.legend(
        handles=handles,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.22 if wide else 1.10),
        columnspacing=0.75,
        handlelength=1.05,
    )
    note = (
        "mean of four paired comparisons; n = 64 each; exact ties split equally"
        if wide
        else "mean of four paired comparisons; n = 64 each\nexact ties split equally"
    )
    ax.text(
        0.0,
        1.012,
        note,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=4.4,
        linespacing=1.1,
        color=MUTED,
    )
    if add_letter:
        panel_letter(ax, "d", x=-0.15, y=1.035)
    style_axes(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def draw_standalone_panels(comp, modality, errors, ranks, win_rates):
    fig = plt.figure(figsize=(7.2, 2.35))
    ax = fig.add_axes([0.08, 0.22, 0.84, 0.63])
    draw_panel_a(ax, comp, ranks)
    save_original(fig, "Figure3a_rank_trajectories_original_600dpi")

    fig = plt.figure(figsize=(3.55, 3.25))
    ax = fig.add_axes([0.31, 0.18, 0.64, 0.67])
    draw_panel_b(ax, modality)
    save_original(fig, "Figure3b_modality_ladder_original_600dpi")

    fig = plt.figure(figsize=(3.55, 3.25))
    ax = fig.add_axes([0.20, 0.18, 0.75, 0.70])
    draw_panel_c(ax, errors)
    save_original(fig, "Figure3c_normalized_error_ecdf_original_600dpi")

    fig = plt.figure(figsize=(7.2, 2.35))
    ax = fig.add_axes([0.08, 0.20, 0.84, 0.56])
    draw_panel_d(ax, win_rates, add_letter=False, wide=True)
    fig.text(0.025, 0.89, "d", ha="left", va="top", fontsize=8.0, fontweight="bold", color=INK)
    save_original(fig, "Figure3d_paired_win_share_original_600dpi")


def draw_corrected_composite(comp, modality, errors, ranks, win_rates):
    fig = plt.figure(figsize=(7.2, 5.10))
    gs = fig.add_gridspec(
        2,
        6,
        left=0.100,
        right=0.985,
        bottom=0.110,
        top=0.950,
        hspace=0.44,
        wspace=0.64,
        height_ratios=[0.90, 1.12],
    )
    draw_panel_a(fig.add_subplot(gs[0, :]), comp, ranks)
    draw_panel_b(fig.add_subplot(gs[1, :2]), modality)
    draw_panel_c(fig.add_subplot(gs[1, 2:4]), errors)
    draw_panel_d(fig.add_subplot(gs[1, 4:]), win_rates)
    fig.text(
        0.50,
        0.025,
        "Cold and hot measurements are independent records and are pooled without averaging.",
        ha="center",
        fontsize=5.0,
        color=MUTED,
    )
    save_original(fig, "Figure3_corrected_composite_original_600dpi")


def main():
    comp, modality, unified, classical, ranks, win_rates = source.build_data()
    errors = make_error_frame(unified, classical)
    draw_standalone_panels(comp, modality, errors, ranks, win_rates)
    draw_corrected_composite(comp, modality, errors, ranks, win_rates)
    print(OUT)


if __name__ == "__main__":
    main()
