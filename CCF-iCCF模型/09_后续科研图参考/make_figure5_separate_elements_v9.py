from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
import numpy as np
import pandas as pd

import make_figure5_target_diagnostic_atlas_v8 as source


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "CCF-iCCF模型"
RESULT = MODEL / "02_统一模型结果"
OUT = ROOT / "绘图" / "CCF-iCCF_Figure5_separate_elements"
OUT.mkdir(parents=True, exist_ok=True)


def scale_typography(ax, factor=1.22):
    for text in ax.texts:
        text.set_fontsize(text.get_fontsize() * factor)
    ax.title.set_fontsize(ax.title.get_fontsize() * factor)
    ax.xaxis.label.set_fontsize(ax.xaxis.label.get_fontsize() * factor)
    ax.yaxis.label.set_fontsize(ax.yaxis.label.get_fontsize() * factor)
    for text in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        text.set_fontsize(text.get_fontsize() * factor)
    for artist in ax.get_children():
        if isinstance(artist, Legend):
            for text in artist.get_texts():
                text.set_fontsize(text.get_fontsize() * factor)
            title = artist.get_title()
            title.set_fontsize(title.get_fontsize() * factor)


def save_panel(fig, stem):
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.05,
    )
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.05,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def load_data():
    gates = pd.read_csv(source.previous.GATE_FILE).set_index("target")
    modality = pd.read_csv(RESULT / "modality_ablation_comparison_rp.csv").set_index("target")
    comparison = pd.read_csv(RESULT / "model_comparison_rp.csv").set_index("target")
    unified = pd.read_csv(RESULT / "predictions.csv")
    paired_single, _ = source.previous.build_paired_errors(modality)
    paired_classical, _ = source.build_classical_paired_errors(unified, comparison)
    diagnostics = source.diagnostic_table(unified)
    delta_single = modality.loc[source.TARGETS, "delta_current_vs_best_single"]
    delta_classical = comparison.loc[source.TARGETS, "delta_unified_vs_best_classical"]
    return gates, paired_single, paired_classical, diagnostics, delta_single, delta_classical


def draw_atlas_relayout(ax, gates, diagnostics, delta_single, delta_classical):
    positions = {
        "caffeine": (0.0, 1.35),
        "free_amino_acids": (-1.95, 0.55),
        "water_extract": (1.95, 0.55),
        "tea_polyphenols": (-1.95, -0.65),
        "chlorophyll": (1.95, -0.65),
        "phenol_amino_ratio": (0.0, -1.50),
    }

    for target in source.DIRECT_TARGETS:
        end = np.array(positions[target]) - source.radial_unit(positions[target]) * 0.52
        color = source.EXPERT[target][1]
        ax.add_patch(
            FancyArrowPatch(
                (0.0, 0.0),
                end,
                arrowstyle="-",
                connectionstyle="arc3,rad=0.02",
                lw=1.55,
                color=mpl.colors.to_rgba(color, 0.42),
                zorder=1,
            )
        )

    derived_center = np.array(positions["phenol_amino_ratio"], dtype=float)
    for target, curvature in [("free_amino_acids", -0.18), ("tea_polyphenols", 0.12)]:
        source_center = np.array(positions[target], dtype=float)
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
                color=mpl.colors.to_rgba(source.DERIVED, 0.72),
                zorder=1,
            )
        )

    for theta1, theta2, color in [
        (90, 210, source.IMAGE),
        (210, 330, source.SPECTRA),
        (330, 450, source.FUSION),
    ]:
        ax.add_patch(
            Wedge((0, 0), 0.67, theta1, theta2, width=0.078,
                  fc=color, ec="white", lw=0.9, zorder=2)
        )
    ax.add_patch(Circle((0, 0), 0.53, fc=source.PALE, ec=source.AXIS, lw=1.15, zorder=2))
    ax.text(0, 0.115, "CCF-iCCF", ha="center", va="center", fontsize=7.8,
            fontweight="bold", color=source.INK, zorder=3)
    ax.text(0, -0.075, "shared representation", ha="center", va="center",
            fontsize=5.2, color=source.MUTED, zorder=3)
    ax.text(0, -0.205, "fixed target routing", ha="center", va="center",
            fontsize=5.0, color=source.MUTED, zorder=3)

    for target in source.TARGETS:
        source.draw_target_glyph(
            ax,
            positions[target],
            target,
            gates,
            diagnostics,
            delta_single,
            delta_classical,
        )

    family_labels = [
        (-1.95, 1.16, "CCF expert", source.CCF),
        (1.95, 1.16, "iCCF expert", source.ICCF),
        (-0.73, 1.66, "weather CCF", source.WEATHER),
    ]
    for x, y, label, color in family_labels:
        ax.text(x, y, label, ha="center", va="center", fontsize=5.8,
                color=color, fontweight="bold")
    ax.plot([-2.38, -1.52], [1.06, 1.06], color=mpl.colors.to_rgba(source.CCF, 0.42), lw=1.0)
    ax.plot([1.52, 2.38], [1.06, 1.06], color=mpl.colors.to_rgba(source.ICCF, 0.42), lw=1.0)

    modality_handles = [
        Line2D([], [], marker="o", ls="", mfc=source.IMAGE, mec="none", ms=5.5, label="image gate"),
        Line2D([], [], marker="o", ls="", mfc=source.SPECTRA, mec="none", ms=5.5, label="spectra gate"),
        Line2D([], [], marker="o", ls="", mfc=source.FUSION, mec="none", ms=5.5, label="fusion gate"),
    ]
    comparison_handles = [
        Line2D([], [], marker="o", ls="", mfc=source.INK, mec=source.INK, ms=5.1,
               label=r"$\Delta R_p$ vs best single modality"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=source.INK, ms=5.1,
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

    fusion_weight = gates.loc[source.DIRECT_TARGETS, "cross_attention_fusion"]
    rho = float(fusion_weight.corr(delta_single.loc[source.DIRECT_TARGETS], method="spearman"))
    ax.text(0.99, 0.01,
            rf"fusion weight vs gain: Spearman $\rho$ = {rho:.2f}; n = 5; descriptive",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.5,
            color=source.MUTED)
    ax.set_xlim(-2.92, 2.92)
    ax.set_ylim(-1.98, 1.92)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Integrated target atlas", loc="left", y=1.08, pad=0,
                 fontweight="bold", color=source.INK)
    source.panel_label(ax, "a", x=-0.055, y=1.085)


def draw():
    (
        gates,
        paired_single,
        paired_classical,
        diagnostics,
        delta_single,
        delta_classical,
    ) = load_data()

    # Native panel a: wide canvas matched to the atlas data aspect.
    fig_a = plt.figure(figsize=(7.2, 5.55), facecolor="white")
    ax_a = fig_a.add_axes([0.060, 0.060, 0.91, 0.78])
    draw_atlas_relayout(ax_a, gates, diagnostics, delta_single, delta_classical)
    scale_typography(ax_a, 1.22)
    save_panel(fig_a, OUT / "Figure5a_target_atlas_relayout_native_large_text_600dpi")

    # Native panel b: independent full-width density plot, not a crop of the composite.
    fig_b = plt.figure(figsize=(7.2, 5.15), facecolor="white")
    ax_b = fig_b.add_axes([0.135, 0.135, 0.835, 0.66])
    source.draw_record_distributions(ax_b, paired_single, paired_classical)
    scale_typography(ax_b, 1.22)
    save_panel(fig_b, OUT / "Figure5b_record_generalization_native_large_text_600dpi")

    print(OUT)


if __name__ == "__main__":
    draw()
