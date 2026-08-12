from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

import make_figure5_routing_benefit_synthesis_v6 as previous


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "CCF-iCCF模型"
RESULT = MODEL / "02_统一模型结果"
CLASSICAL = MODEL / "05_对比实验" / "经典模型_同输入"
OUT = ROOT / "绘图" / "CCF-iCCF_Figure5_single_optimization"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.3,
        "axes.labelsize": 5.9,
        "axes.titlesize": 5.8,
        "xtick.labelsize": 5.0,
        "ytick.labelsize": 5.1,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = previous.INK
MUTED = previous.MUTED
AXIS = previous.AXIS
GRID = previous.GRID
IMAGE = previous.IMAGE
SPECTRA = previous.SPECTRA
FUSION = previous.FUSION
CCF = previous.CCF
WEATHER = previous.WEATHER
ICCF = previous.ICCF
DERIVED = previous.DERIVED

TARGETS = previous.TARGETS
DIRECT_TARGETS = previous.DIRECT_TARGETS
SHORT = previous.SHORT
LONG = previous.LONG
EXPERT = previous.EXPERT


def style(ax, grid=None):
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=2.1, width=0.55, color=AXIS, pad=1.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def panel_label(ax, letter, x=-0.12, y=1.05):
    ax.text(x, y, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.0, fontweight="bold", color=INK, clip_on=False)


def build_classical_record_benefit(unified, comparison):
    classical_predictions = pd.read_csv(CLASSICAL / "predictions.csv")
    columns = {
        "PLSR": "PLSR",
        "SVR_Linear": "SVR-Linear",
        "KNN": "KNN",
        "Bayesian_GPR": "Bayesian-GPR",
    }
    rows = []
    best_algorithms = {}
    for target in TARGETS:
        scores = {column: float(comparison.loc[target, column]) for column in columns}
        score_column = max(scores, key=scores.get)
        algorithm = columns[score_column]
        best_algorithms[target] = algorithm
        reference = classical_predictions[
            (classical_predictions.target == target)
            & (classical_predictions.algorithm == algorithm)
        ][["sample_id", "predicted"]].rename(columns={"predicted": "classical_predicted"})
        data = unified[unified.target == target].merge(reference, on="sample_id")
        scale = float(data.measured.std())
        unified_error = (data.predicted - data.measured).abs() / scale
        classical_error = (data.classical_predicted - data.measured).abs() / scale
        reduction = classical_error - unified_error
        rows.append(
            {
                "target": target,
                "best_algorithm": algorithm,
                "share_improved": float(np.mean(reduction > 0)),
                "median_reduction": float(np.median(reduction)),
            }
        )
    return pd.DataFrame(rows).set_index("target"), best_algorithms


def draw():
    gates = pd.read_csv(previous.GATE_FILE).set_index("target")
    modality = pd.read_csv(RESULT / "modality_ablation_comparison_rp.csv").set_index("target")
    comparison = pd.read_csv(RESULT / "model_comparison_rp.csv").set_index("target")
    unified = pd.read_csv(RESULT / "predictions.csv")
    paired_single, best_single = previous.build_paired_errors(modality)
    classical_benefit, best_classical = build_classical_record_benefit(unified, comparison)

    single_share = paired_single.groupby("target").error_reduction.apply(lambda values: np.mean(values > 0))
    delta_single = modality.loc[TARGETS, "delta_current_vs_best_single"]
    delta_classical = comparison.loc[TARGETS, "delta_unified_vs_best_classical"]

    diagnostics = []
    for target, data in unified.groupby("target"):
        measured = data.measured.to_numpy(float)
        predicted = data.predicted.to_numpy(float)
        slope, _ = np.polyfit(measured, predicted, 1)
        scale = float(np.std(measured, ddof=1))
        normalized_bias = float(np.mean(predicted - measured) / scale)
        nmae = float(np.mean(np.abs(predicted - measured)) / scale)
        rp = float(np.corrcoef(measured, predicted)[0, 1])
        diagnostics.append((target, slope, normalized_bias, nmae, rp))
    diagnostics = pd.DataFrame(
        diagnostics, columns=["target", "slope", "normalized_bias", "nMAE", "Rp"]
    ).set_index("target").loc[TARGETS]

    fig = plt.figure(figsize=(7.2, 6.35))
    outer = fig.add_gridspec(
        2,
        5,
        left=0.15,
        right=0.985,
        bottom=0.085,
        top=0.915,
        height_ratios=[1.12, 0.88],
        hspace=0.48,
        wspace=0.75,
    )

    # Panel a: aligned mechanism-to-outcome evidence chain.
    chain = outer[0, :].subgridspec(1, 4, width_ratios=[1.75, 0.95, 1.42, 1.52], wspace=0.37)
    y = np.arange(len(TARGETS))[::-1]
    row_labels = [LONG[target] for target in TARGETS]

    ax_gate = fig.add_subplot(chain[0, 0])
    left = np.zeros(len(TARGETS))
    for column, label, color in [
        ("image_bypass", "image", IMAGE),
        ("spectral_bypass", "spectra", SPECTRA),
        ("cross_attention_fusion", "fusion", FUSION),
    ]:
        values = np.array([
            float(gates.loc[target, column]) if target in DIRECT_TARGETS else 0.0
            for target in TARGETS
        ])
        ax_gate.barh(y, values, left=left, height=0.52, color=color, edgecolor="white",
                     linewidth=0.45, label=label, zorder=2)
        left += values
    ax_gate.text(0.50, y[-1], "derived TP / FAA", ha="center", va="center",
                 fontsize=4.8, color=DERIVED, fontweight="bold")
    ax_gate.plot([0.12, 0.88], [y[-1], y[-1]], color=DERIVED, lw=0.75,
                 ls=(0, (3, 2)), zorder=1)
    ax_gate.set_yticks(y, row_labels)
    ax_gate.set_xlim(0, 1.0)
    ax_gate.set_xticks([0, 0.5, 1.0])
    ax_gate.set_xlabel("target-mean gate weight")
    ax_gate.set_title("Routing composition", loc="left", pad=5, fontweight="bold", color=INK)
    panel_label(ax_gate, "a", x=-0.48, y=1.15)
    style(ax_gate, "x")
    gate_legend = [
        Patch(facecolor=IMAGE, label="image"),
        Patch(facecolor=SPECTRA, label="spectra"),
        Patch(facecolor=FUSION, label="fusion"),
    ]
    ax_gate.legend(handles=gate_legend, ncol=3, loc="lower left",
                   bbox_to_anchor=(0.0, 1.03), frameon=False, fontsize=4.7,
                   handlelength=0.9, columnspacing=0.6)

    ax_expert = fig.add_subplot(chain[0, 1])
    ax_expert.set_xlim(0, 1)
    ax_expert.set_ylim(-0.55, 5.55)
    ax_expert.axis("off")
    ax_expert.set_title("Deployed expert", loc="center", pad=5, fontweight="bold", color=INK)
    for yi, target in zip(y, TARGETS):
        expert_name, color, marker = EXPERT[target]
        ax_expert.scatter(0.18, yi, s=29, marker=marker, fc=color, ec="white", lw=0.45)
        ax_expert.text(0.32, yi, expert_name, ha="left", va="center", fontsize=4.8,
                       color=color, fontweight="bold")

    ax_gain = fig.add_subplot(chain[0, 2])
    for yi, target in zip(y, TARGETS):
        single = float(delta_single.loc[target])
        classical = float(delta_classical.loc[target])
        _, color, _ = EXPERT[target]
        ax_gain.plot([single, classical], [yi, yi], color=GRID, lw=1.15, zorder=1)
        ax_gain.scatter(single, yi, s=26, fc=color, ec="white", lw=0.45, zorder=3)
        edge = "#C65C56" if classical < 0 else color
        ax_gain.scatter(classical, yi, s=31, fc="white", ec=edge, lw=1.0, zorder=3)
        if classical < 0:
            ax_gain.text(classical, yi + 0.22, f"{classical:+.3f}", ha="center",
                         va="bottom", fontsize=4.2, color=edge, fontweight="bold")
    ax_gain.axvline(0, color=AXIS, lw=0.65, ls=(0, (3, 2)))
    ax_gain.set_ylim(-0.55, 5.55)
    ax_gain.set_yticks(y)
    ax_gain.set_xlim(-0.025, 0.30)
    ax_gain.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax_gain.set_yticklabels([])
    ax_gain.set_xlabel(r"target-level $\Delta R_p$")
    ax_gain.set_title("Correlation gain", loc="left", pad=5, fontweight="bold", color=INK)
    style(ax_gain, "x")

    ax_share = fig.add_subplot(chain[0, 3])
    for yi, target in zip(y, TARGETS):
        single = float(single_share.loc[target] * 100)
        classical = float(classical_benefit.loc[target, "share_improved"] * 100)
        _, color, _ = EXPERT[target]
        ax_share.plot([single, classical], [yi, yi], color=GRID, lw=1.15, zorder=1)
        ax_share.scatter(single, yi, s=26, fc=color, ec="white", lw=0.45, zorder=3)
        ax_share.scatter(classical, yi, s=31, fc="white", ec=color, lw=1.0, zorder=3)
        ax_share.text(single, yi + 0.20, f"{single:.0f}", ha="center", va="bottom",
                      fontsize=4.1, color=color)
        ax_share.text(classical, yi - 0.20, f"{classical:.0f}", ha="center", va="top",
                      fontsize=4.1, color=color)
    ax_share.axvline(50, color=AXIS, lw=0.65, ls=(0, (3, 2)))
    ax_share.set_ylim(-0.55, 5.55)
    ax_share.set_yticks(y)
    ax_share.set_xlim(40, 90)
    ax_share.set_xticks([50, 70, 90])
    ax_share.set_yticklabels([])
    ax_share.set_xlabel("records with lower error (%)")
    ax_share.set_title("Record-level benefit", loc="left", pad=5,
                       fontweight="bold", color=INK)
    style(ax_share, "x")

    outcome_legend = [
        Line2D([], [], marker="o", ls="", mfc=INK, mec="white", ms=4.2,
               label="vs best single modality"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4.2,
               label="vs best classical model"),
    ]
    fig.legend(handles=outcome_legend, ncol=2, loc="upper right",
               bbox_to_anchor=(0.985, 0.973), frameon=False, fontsize=4.8,
               handletextpad=0.3, columnspacing=0.8)
    fig.text(0.057, 0.972, "Mechanism-to-outcome evidence chain", ha="left", va="top",
             fontsize=6.4, fontweight="bold", color=INK)

    # Panel b: whether fusion emphasis aligns with multimodal synergy.
    ax_b = fig.add_subplot(outer[1, :2])
    fusion_weights = gates.loc[DIRECT_TARGETS, "cross_attention_fusion"]
    gains = delta_single.loc[DIRECT_TARGETS]
    label_offsets = {
        "FAA": (-0.004, 0.014, "center"),
        "CAF": (-0.004, 0.014, "right"),
        "WE": (-0.002, 0.014, "center"),
        "CHL": (0.005, 0.014, "left"),
        "TP": (0.005, 0.012, "left"),
    }
    for target in DIRECT_TARGETS:
        x = float(fusion_weights.loc[target])
        y_value = float(gains.loc[target])
        _, color, marker = EXPERT[target]
        ax_b.scatter(x, y_value, s=37, marker=marker, fc=color, ec="white", lw=0.55)
        dx, dy, alignment = label_offsets[SHORT[target]]
        ax_b.text(x + dx, y_value + dy, SHORT[target], ha=alignment, fontsize=4.9,
                  color=color, fontweight="bold")
    fit = np.polyfit(fusion_weights.to_numpy(float), gains.to_numpy(float), 1)
    line_x = np.linspace(0.33, 0.49, 100)
    ax_b.plot(line_x, fit[0] * line_x + fit[1], color=AXIS, lw=0.8, ls=(0, (3, 2)))
    rho = float(fusion_weights.corr(gains, method="spearman"))
    ax_b.text(0.03, 0.96, rf"descriptive Spearman $\rho$ = {rho:.2f}; n = 5",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=4.5, color=MUTED)
    ax_b.set_xlim(0.325, 0.495)
    ax_b.set_ylim(-0.015, 0.305)
    ax_b.set_xlabel("mean fusion gate weight")
    ax_b.set_ylabel(r"$\Delta R_p$ vs best single modality")
    ax_b.set_title("Fusion emphasis and multimodal synergy", loc="left", pad=5,
                   fontweight="bold", color=INK)
    panel_label(ax_b, "b", x=-0.16)
    style(ax_b, "both")

    # Panel c: distinguish range compression from global bias.
    ax_c = fig.add_subplot(outer[1, 2:])
    ax_c.axvline(1.0, color=AXIS, lw=0.7, ls=(0, (3, 2)))
    ax_c.axhline(0.0, color=AXIS, lw=0.7, ls=(0, (3, 2)))
    diagnostic_offsets = {
        "FAA": (0.020, -0.025),
        "CAF": (0.020, 0.015),
        "WE": (0.020, 0.015),
        "CHL": (-0.070, 0.018),
        "TP": (0.020, -0.025),
        "P/A": (0.020, 0.015),
    }
    for target in TARGETS:
        row = diagnostics.loc[target]
        _, color, marker = EXPERT[target]
        size = 30 + 95 * float(row.nMAE)
        ax_c.scatter(row.slope, row.normalized_bias, s=size, marker=marker, fc=color,
                     ec="white", lw=0.6, zorder=3)
        dx, dy = diagnostic_offsets[SHORT[target]]
        ax_c.text(row.slope + dx, row.normalized_bias + dy, SHORT[target], fontsize=4.9,
                  color=color, fontweight="bold")
    ax_c.scatter(1.0, 0.0, s=32, marker="*", fc="white", ec=AXIS, lw=0.8, zorder=4)
    ax_c.text(0.99, 0.022, "ideal", ha="right", va="bottom", fontsize=4.4, color=MUTED)
    ax_c.set_xlim(0.20, 1.05)
    ax_c.set_ylim(-0.28, 0.15)
    ax_c.set_xlabel("prediction calibration slope")
    ax_c.set_ylabel("normalized mean bias")
    ax_c.set_title("Prediction error phenotype", loc="left", pad=5,
                   fontweight="bold", color=INK)
    panel_label(ax_c, "c", x=-0.12)
    style(ax_c, "both")
    size_handles = [
        ax_c.scatter([], [], s=30 + 95 * value, fc="white", ec=AXIS, lw=0.7,
                     label=f"{value:.1f}")
        for value in [0.4, 0.5, 0.6]
    ]
    ax_c.legend(handles=size_handles, title="nMAE", ncol=3, loc="lower right",
                frameon=False, fontsize=4.4, title_fontsize=4.5,
                handletextpad=0.15, columnspacing=0.35)

    stem = OUT / "Figure5_integrated_mechanism_outcome_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    draw()
