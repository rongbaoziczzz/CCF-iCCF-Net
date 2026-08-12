from __future__ import annotations

from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

import make_figure5_routing_benefit_synthesis_v6 as previous
import make_figure5_integrated_evidence_v7 as integrated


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
        "font.size": 7.2,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.8,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "axes.linewidth": 0.80,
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
NEGATIVE = "#C65C56"
PALE = "#F5F7F7"

TARGETS = previous.TARGETS
DIRECT_TARGETS = previous.DIRECT_TARGETS
SHORT = previous.SHORT
LONG = previous.LONG
EXPERT = previous.EXPERT


def panel_label(ax, letter, x=-0.06, y=1.02):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


def style_axis(ax, grid=None):
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=2.6, width=0.70, color=AXIS, pad=2.0)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.55)
        ax.set_axisbelow(True)


def build_classical_paired_errors(unified, comparison):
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
        score_column = max(columns, key=lambda column: float(comparison.loc[target, column]))
        algorithm = columns[score_column]
        best_algorithms[target] = algorithm
        reference = classical_predictions[
            (classical_predictions.target == target)
            & (classical_predictions.algorithm == algorithm)
        ][["sample_id", "predicted"]].rename(columns={"predicted": "reference_predicted"})
        data = unified[unified.target == target].merge(reference, on="sample_id")
        scale = float(data.measured.std())
        model_error = (data.predicted - data.measured).abs() / scale
        reference_error = (data.reference_predicted - data.measured).abs() / scale
        rows.append(
            pd.DataFrame(
                {
                    "sample_id": data.sample_id,
                    "target": target,
                    "error_reduction": reference_error - model_error,
                }
            )
        )
    return pd.concat(rows, ignore_index=True), best_algorithms


def diagnostic_table(unified):
    rows = []
    for target, data in unified.groupby("target"):
        measured = data.measured.to_numpy(float)
        predicted = data.predicted.to_numpy(float)
        slope, _ = np.polyfit(measured, predicted, 1)
        scale = float(np.std(measured, ddof=1))
        rows.append(
            {
                "target": target,
                "slope": float(slope),
                "normalized_bias": float(np.mean(predicted - measured) / scale),
                "nMAE": float(np.mean(np.abs(predicted - measured)) / scale),
                "Rp": float(np.corrcoef(measured, predicted)[0, 1]),
            }
        )
    return pd.DataFrame(rows).set_index("target").loc[TARGETS]


def radial_unit(point):
    x, y = point
    length = math.hypot(x, y)
    return np.array([x / length, y / length], dtype=float)


def draw_gain_needles(ax, center, target, delta_single, delta_classical):
    direction = np.array([1.0, 0.0]) if center[0] >= -0.1 else np.array([-1.0, 0.0])
    perpendicular = np.array([-direction[1], direction[0]])
    comparisons = [
        (float(delta_single), -0.055, True),
        (float(delta_classical), 0.055, False),
    ]
    for delta, lateral, filled in comparisons:
        start = np.array(center) + direction * 0.500 + perpendicular * lateral
        signed_direction = direction if delta >= 0 else -direction
        extension = 0.055 + 0.28 * min(abs(delta) / 0.28, 1.0)
        end = start + signed_direction * extension
        color = EXPERT[target][1] if delta >= 0 else NEGATIVE
        ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=1.25, zorder=4)
        ax.scatter(
            end[0],
            end[1],
            s=28,
            fc=color if filled else "white",
            ec=color,
            lw=1.05,
            zorder=5,
        )
        label_point = end + direction * 0.035 + perpendicular * (-0.075 if filled else 0.075)
        ax.text(
            label_point[0],
            label_point[1],
            f"{delta:+.3f}",
            ha="left" if direction[0] > 0 else "right",
            va="center",
            fontsize=5.3,
            color=color,
            fontweight="bold" if delta < 0 else "normal",
            zorder=6,
        )


def draw_target_glyph(ax, center, target, gates, diagnostics, delta_single, delta_classical):
    expert_name, expert_color, _ = EXPERT[target]
    x, y = center
    if target in DIRECT_TARGETS:
        row = gates.loc[target]
        segments = [
            (float(row.image_bypass), IMAGE),
            (float(row.spectral_bypass), SPECTRA),
            (float(row.cross_attention_fusion), FUSION),
        ]
        theta = 92.0
        for weight, color in segments:
            end = theta - 360.0 * weight
            ax.add_patch(
                Wedge(
                    center,
                    0.465,
                    end,
                    theta,
                    width=0.106,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.9,
                    zorder=3,
                )
            )
            theta = end
        ax.add_patch(Circle(center, 0.324, fc=expert_color, ec="white", lw=1.0, zorder=3))
        core_text_color = "white"
    else:
        ax.add_patch(
            Circle(
                center,
                0.465,
                fc="white",
                ec=DERIVED,
                lw=1.50,
                ls=(0, (3, 2)),
                zorder=3,
            )
        )
        ax.add_patch(Circle(center, 0.324, fc="#EFEAF7", ec="white", lw=1.0, zorder=3))
        core_text_color = DERIVED

    ax.text(x, y + 0.052, SHORT[target], ha="center", va="center", fontsize=6.8,
            color=core_text_color, fontweight="bold", zorder=5)
    ax.text(x, y - 0.085, rf"$R_p$ {diagnostics.loc[target, 'Rp']:.3f}", ha="center",
            va="center", fontsize=5.0, color=core_text_color, zorder=5)
    if target not in DIRECT_TARGETS:
        ax.text(x, y - 0.205, "derived", ha="center", va="center", fontsize=4.5,
                color=DERIVED, fontweight="bold", zorder=5)
    draw_gain_needles(ax, center, target, delta_single.loc[target], delta_classical.loc[target])

def draw_atlas(ax, gates, diagnostics, delta_single, delta_classical):
    positions = {
        "caffeine": (0.0, 1.25),
        "free_amino_acids": (-1.78, 0.58),
        "tea_polyphenols": (-1.78, -0.58),
        "water_extract": (1.78, 0.58),
        "chlorophyll": (1.78, -0.58),
        "phenol_amino_ratio": (0.55, -1.05),
    }

    # Fixed expert routes from the shared representation to five direct targets.
    for target in DIRECT_TARGETS:
        end = np.array(positions[target]) - radial_unit(positions[target]) * 0.52
        color = EXPERT[target][1]
        ax.add_patch(
            FancyArrowPatch(
                (0.0, 0.0),
                end,
                arrowstyle="-",
                connectionstyle="arc3,rad=0.03",
                lw=1.55,
                color=mpl.colors.to_rgba(color, 0.42),
                zorder=1,
            )
        )

    # P/A is algebraically derived from the two directly predicted source targets.
    derived_center = np.array(positions["phenol_amino_ratio"], dtype=float)
    for source, curvature in [("free_amino_acids", -0.16), ("tea_polyphenols", 0.12)]:
        source_center = np.array(positions[source], dtype=float)
        direction = derived_center - source_center
        direction = direction / np.linalg.norm(direction)
        start = source_center + direction * 0.48
        end = derived_center - direction * 0.52
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=8,
                connectionstyle=f"arc3,rad={curvature}",
                lw=1.15,
                linestyle=(0, (3, 2)),
                color=mpl.colors.to_rgba(DERIVED, 0.72),
                zorder=1,
            )
        )

    # Central multimodal representation. The ring is functional, not decorative.
    for theta1, theta2, color in [(90, 210, IMAGE), (210, 330, SPECTRA), (330, 450, FUSION)]:
        ax.add_patch(Wedge((0, 0), 0.67, theta1, theta2, width=0.078,
                           fc=color, ec="white", lw=0.9, zorder=2))
    ax.add_patch(Circle((0, 0), 0.53, fc=PALE, ec=AXIS, lw=1.15, zorder=2))
    ax.text(0, 0.115, "CCF-iCCF", ha="center", va="center", fontsize=7.8,
            fontweight="bold", color=INK, zorder=3)
    ax.text(0, -0.075, "shared representation", ha="center", va="center",
            fontsize=5.2, color=MUTED, zorder=3)
    ax.text(0, -0.205, "fixed target routing", ha="center", va="center",
            fontsize=5.0, color=MUTED, zorder=3)

    for target in TARGETS:
        draw_target_glyph(
            ax,
            positions[target],
            target,
            gates,
            diagnostics,
            delta_single,
            delta_classical,
        )

    # Spatial expert-family labels replace a repeated legend and establish a stable reading order.
    family_labels = [
        (-1.78, 1.08, "CCF expert", CCF),
        (1.78, 1.08, "iCCF expert", ICCF),
        (-0.70, 1.58, "weather CCF", WEATHER),
    ]
    for x, y, label, color in family_labels:
        ax.text(x, y, label, ha="center", va="center", fontsize=5.8,
                color=color, fontweight="bold")
    ax.plot([-2.17, -1.39], [0.99, 0.99], color=mpl.colors.to_rgba(CCF, 0.42), lw=1.0)
    ax.plot([1.39, 2.17], [0.99, 0.99], color=mpl.colors.to_rgba(ICCF, 0.42), lw=1.0)

    modality_handles = [
        Line2D([], [], marker="o", ls="", mfc=IMAGE, mec="none", ms=5.5, label="image gate"),
        Line2D([], [], marker="o", ls="", mfc=SPECTRA, mec="none", ms=5.5, label="spectra gate"),
        Line2D([], [], marker="o", ls="", mfc=FUSION, mec="none", ms=5.5, label="fusion gate"),
    ]
    comparison_handles = [
        Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=5.1,
               label=r"$\Delta R_p$ vs best single modality"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5.1,
               label=r"$\Delta R_p$ vs best classical model"),
    ]
    first = ax.legend(handles=modality_handles, ncol=3, loc="upper left",
                      bbox_to_anchor=(0.00, 1.025), frameon=False, fontsize=5.8,
                      handletextpad=0.30, columnspacing=0.75)
    ax.add_artist(first)
    second = ax.legend(handles=comparison_handles, ncol=2, loc="upper right",
                       bbox_to_anchor=(1.00, 1.025), frameon=False, fontsize=5.8,
                       handletextpad=0.35, columnspacing=0.85)
    ax.add_artist(second)
    fusion_weight = gates.loc[DIRECT_TARGETS, "cross_attention_fusion"]
    rho = float(fusion_weight.corr(delta_single.loc[DIRECT_TARGETS], method="spearman"))
    ax.text(0.99, 0.01, rf"fusion weight vs gain: Spearman $\rho$ = {rho:.2f}; n = 5; descriptive",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.5, color=MUTED)
    ax.set_xlim(-2.725, 2.725)
    ax.set_ylim(-1.75, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Integrated target atlas", loc="left", y=1.10, pad=0,
                 fontweight="bold", color=INK)
    panel_label(ax, "a", x=-0.06, y=1.105)


def density_profile(values, grid):
    values = np.asarray(values, dtype=float)
    kde = gaussian_kde(values, bw_method=0.30)
    density = kde(grid)
    density[(grid < values.min()) | (grid > values.max())] = 0.0
    if density.max() > 0:
        density = density / density.max()
    return density


def draw_record_distributions(ax, paired_single, paired_classical):
    x_grid = np.linspace(-1.8, 1.8, 480)
    y_positions = np.arange(len(TARGETS))[::-1]
    amplitude = 0.38
    for yi, target in zip(y_positions, TARGETS):
        color = EXPERT[target][1]
        single = paired_single.loc[paired_single.target == target, "error_reduction"].to_numpy(float)
        classical = paired_classical.loc[paired_classical.target == target, "error_reduction"].to_numpy(float)
        density_single = density_profile(single, x_grid)
        density_classical = density_profile(classical, x_grid)

        ax.fill_between(x_grid, yi, yi + amplitude * density_single,
                        fc=mpl.colors.to_rgba(color, 0.32), ec="none", zorder=2)
        ax.plot(x_grid, yi + amplitude * density_single, color=color, lw=1.15, zorder=3)
        ax.fill_between(x_grid, yi, yi - amplitude * density_classical,
                        fc="white", ec="none", zorder=2)
        ax.plot(x_grid, yi - amplitude * density_classical, color=color, lw=1.15,
                ls=(0, (2.2, 1.6)), zorder=3)

        for value in single:
            ax.plot([value, value], [yi + 0.012, yi + 0.050], color=color,
                    lw=0.40, alpha=0.24, zorder=1)
        for value in classical:
            ax.plot([value, value], [yi - 0.012, yi - 0.050], color=color,
                    lw=0.40, alpha=0.24, zorder=1)

        median_single = float(np.median(single))
        median_classical = float(np.median(classical))
        ax.scatter(median_single, yi + 0.05, s=24, marker="D", fc=color,
                   ec="white", lw=0.6, zorder=4)
        ax.scatter(median_classical, yi - 0.05, s=24, marker="D", fc="white",
                   ec=color, lw=0.9, zorder=4)
        share_single = float(np.mean(single > 0) * 100)
        share_classical = float(np.mean(classical > 0) * 100)
        ax.text(1.87, yi, f"{share_single:2.0f}  |  {share_classical:2.0f}",
                ha="left", va="center", fontsize=5.8, color=color, fontweight="bold")
        ax.axhline(yi, color=GRID, lw=0.52, zorder=0)

    ax.axvline(0, color=AXIS, lw=0.95, ls=(0, (3, 2)), zorder=1)
    ax.text(2.10, 5.43, "records improved (%)\nS  |  C", ha="right", va="bottom",
            fontsize=5.2, color=MUTED, linespacing=1.05)
    ax.set_yticks(y_positions, [SHORT[target] for target in TARGETS])
    ax.set_xlim(-1.82, 2.22)
    ax.set_ylim(-0.52, 5.53)
    ax.set_xticks([-1.5, -0.75, 0, 0.75, 1.5])
    ax.set_xlabel("normalized absolute-error reduction\n(positive favors CCF-iCCF)")
    ax.set_title("Record-level generalization beyond\nboth comparator families",
                 loc="left", pad=40, fontweight="bold", color=INK)
    panel_label(ax, "b", x=-0.12, y=1.18)
    style_axis(ax)
    handles = [
        Line2D([], [], color=INK, lw=2.2, label="S  best single modality"),
        Line2D([], [], color=INK, lw=1.1, ls=(0, (2.2, 1.6)),
               label="C  best classical model"),
        Line2D([], [], marker="D", ls="", mfc=INK, mec="white", ms=4.8,
               label="median; n = 64 per target"),
    ]
    ax.legend(handles=handles, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.005),
              frameon=False, fontsize=5.4, handlelength=1.6, handletextpad=0.40,
              columnspacing=0.75)


def draw_calibration_displacement(ax, diagnostics):
    y_positions = np.arange(len(TARGETS))[::-1]
    bias_scale = 1.15
    for yi, target in zip(y_positions, TARGETS):
        row = diagnostics.loc[target]
        color = EXPERT[target][1]
        observed_y = yi + bias_scale * float(row.normalized_bias)
        ax.plot([0.20, 1.0], [yi, yi], color=GRID, lw=0.55, zorder=0)
        ax.plot([row.slope, 1.0], [observed_y, yi], color=mpl.colors.to_rgba(color, 0.56),
                lw=1.35, zorder=1)
        ax.scatter(1.0, yi, s=20, marker="+", color=AXIS, lw=1.0, zorder=2)
        size = 34 + 130 * float(row.nMAE)
        ax.scatter(row.slope, observed_y, s=size, fc=color, ec="white", lw=0.85, zorder=3)
        ax.text(row.slope, observed_y + 0.23, f"{row.normalized_bias:+.2f}",
                ha="center", va="bottom", fontsize=5.2, color=color)
        ax.text(1.035, yi, f"{row.Rp:.3f}", ha="left", va="center",
                fontsize=5.8, color=color, fontweight="bold")

    ax.axvline(1.0, color=AXIS, lw=0.95, ls=(0, (3, 2)), zorder=0)
    ax.text(1.035, 5.45, r"$R_p$", ha="left", va="bottom", fontsize=5.8,
            color=MUTED, fontweight="bold")
    ax.text(1.0, -0.52, "ideal", ha="center", va="top", fontsize=5.2, color=MUTED)
    ax.set_yticks(y_positions, [SHORT[target] for target in TARGETS])
    ax.set_xlim(0.18, 1.13)
    ax.set_ylim(-0.55, 5.55)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("calibration slope")
    ax.set_title("Residual calibration", loc="left", pad=29,
                 fontweight="bold", color=INK)
    panel_label(ax, "c", x=-0.20, y=1.15)
    style_axis(ax)
    ax.text(0.01, 1.005, "vertical offset = normalized bias",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=5.2, color=MUTED)
    size_handles = [
        ax.scatter([], [], s=34 + 130 * value, fc="white", ec=AXIS, lw=0.85,
                   label=f"{value:.1f}")
        for value in [0.4, 0.5, 0.6]
    ]
    ax.legend(handles=size_handles, title="nMAE", ncol=3, loc="center right",
              bbox_to_anchor=(0.98, 1.145), frameon=False, fontsize=5.1,
              title_fontsize=5.2, handletextpad=0.12, columnspacing=0.30)


def draw():
    gates = pd.read_csv(previous.GATE_FILE).set_index("target")
    modality = pd.read_csv(RESULT / "modality_ablation_comparison_rp.csv").set_index("target")
    comparison = pd.read_csv(RESULT / "model_comparison_rp.csv").set_index("target")
    unified = pd.read_csv(RESULT / "predictions.csv")
    paired_single, _ = previous.build_paired_errors(modality)
    paired_classical, _ = build_classical_paired_errors(unified, comparison)
    diagnostics = diagnostic_table(unified)
    delta_single = modality.loc[TARGETS, "delta_current_vs_best_single"]
    delta_classical = comparison.loc[TARGETS, "delta_unified_vs_best_classical"]

    fig = plt.figure(figsize=(6.6, 8.8))
    outer = fig.add_gridspec(
        2,
        1,
        left=0.130,
        right=0.980,
        bottom=0.065,
        top=0.940,
        height_ratios=[1.00, 1.00],
        hspace=0.12,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[1, 0])

    draw_atlas(ax_a, gates, diagnostics, delta_single, delta_classical)
    draw_record_distributions(ax_b, paired_single, paired_classical)

    stem = OUT / "Figure5_target_diagnostic_atlas_portrait_1p5_to_2_reference_600dpi"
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
    print(stem)


if __name__ == "__main__":
    draw()
