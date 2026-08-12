# -*- coding: utf-8 -*-
"""Generate updated Figure 3-6 composites and independent publication panels."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
MODEL_ROOT = PACKAGE_ROOT
SOURCE_CODE = MODEL_ROOT / "CCF-iCCF模型" / "09_后续科研图参考"
FIGURE6_CODE = PACKAGE_ROOT / "绘图" / "Figure6_真实模型归因优化版"
FIGURE6_EXPORTS = PACKAGE_ROOT / "光谱可靠性重训" / "Figure6_重训结果"
NEW_MODEL = MODEL_ROOT / "Unified-CCF-iCCF-Net_spectral_reliability"
DATA_DIR = HERE / "source_data"
for source_dir in (SOURCE_CODE, FIGURE6_CODE):
    sys.path.insert(0, str(source_dir))

import make_figure3_corrected_separate_v7 as figure3  # noqa: E402
import make_figure4_clear_v6 as figure4  # noqa: E402
import make_figure5_separate_elements_v9 as figure5  # noqa: E402


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def enlarge_text(
    fig: plt.Figure,
    *,
    factor: float = 1.0,
    minimum: float | None = None,
    panel_size: float = 12.0,
) -> None:
    for text in fig.findobj(match=Text):
        label = text.get_text().strip()
        if not label:
            continue
        size = float(text.get_fontsize()) * factor
        if minimum is not None:
            size = max(size, minimum)
        if label in {"a", "b", "c", "d"}:
            size = max(size, panel_size)
            text.set_fontweight("bold")
        text.set_fontsize(size)


def save_all(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / stem
    fig.canvas.draw()
    common = {"facecolor": "white", "bbox_inches": "tight", "pad_inches": 0.08}
    fig.savefig(base.with_suffix(".svg"), **common)
    fig.savefig(base.with_suffix(".pdf"), **common)
    fig.savefig(base.with_suffix(".png"), dpi=600, **common)
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
        **common,
    )
    plt.close(fig)


def figure3_data():
    figure3.source.src.RESULT = DATA_DIR
    comp, modality, unified, classical, ranks, win_rates = figure3.source.build_data()
    errors = figure3.make_error_frame(unified, classical)
    return comp, modality, errors, ranks, win_rates


def generate_figure3() -> None:
    output = HERE / "Figure3"
    panels = output / "independent_panels"
    comp, modality, errors, ranks, win_rates = figure3_data()

    fig = plt.figure(figsize=(7.35, 5.30))
    grid = fig.add_gridspec(
        2, 6, left=0.10, right=0.985, bottom=0.11, top=0.95,
        hspace=0.48, wspace=0.68, height_ratios=[0.90, 1.12]
    )
    figure3.draw_panel_a(fig.add_subplot(grid[0, :]), comp, ranks)
    figure3.draw_panel_b(fig.add_subplot(grid[1, :2]), modality)
    figure3.draw_panel_c(fig.add_subplot(grid[1, 2:4]), errors)
    figure3.draw_panel_d(fig.add_subplot(grid[1, 4:]), win_rates)
    fig.text(0.50, 0.025, "Cold and hot measurements are independent records; pooled without averaging.",
             ha="center", fontsize=5.4, color=figure3.MUTED)
    enlarge_text(fig, factor=1.12, minimum=5.8, panel_size=10.0)
    save_all(fig, output, "Figure3_updated_CCF_iCCF_composite")

    fig = plt.figure(figsize=(7.4, 2.75)); ax = fig.add_axes([0.10, 0.22, 0.82, 0.63])
    figure3.draw_panel_a(ax, comp, ranks); enlarge_text(fig, factor=1.32, minimum=7.6)
    save_all(fig, panels, "Figure3a_rank_trajectories")

    fig = plt.figure(figsize=(4.45, 4.05)); ax = fig.add_axes([0.31, 0.17, 0.64, 0.68])
    figure3.draw_panel_b(ax, modality); enlarge_text(fig, factor=1.30, minimum=7.8)
    save_all(fig, panels, "Figure3b_modality_comparison")

    fig = plt.figure(figsize=(4.45, 4.05)); ax = fig.add_axes([0.20, 0.17, 0.75, 0.70])
    figure3.draw_panel_c(ax, errors)
    for annotation in ax.texts:
        if annotation.get_text().startswith("n = 384"):
            annotation.set_position((0.02, 1.02)); annotation.set_va("bottom"); annotation.set_clip_on(False)
    enlarge_text(fig, factor=1.30, minimum=7.8)
    save_all(fig, panels, "Figure3c_normalized_error_ecdf")

    fig = plt.figure(figsize=(7.4, 2.75)); ax = fig.add_axes([0.09, 0.20, 0.84, 0.55])
    figure3.draw_panel_d(ax, win_rates, add_letter=False, wide=True)
    fig.text(0.025, 0.91, "d", ha="left", va="top", fontweight="bold", color=figure3.INK)
    enlarge_text(fig, factor=1.32, minimum=7.6)
    save_all(fig, panels, "Figure3d_paired_win_share")


def relabel_gate_axes(fig: plt.Figure) -> None:
    for axis in fig.axes:
        labels = [item.get_text() for item in axis.get_xticklabels()]
        if labels == ["Image", "Spectra", "Fusion"]:
            axis.set_xticklabels(["Image", "Spectra", "Fusion/\ncontext"])


def figure4_data():
    gates = pd.read_csv(DATA_DIR / "mean_effective_gates.csv").set_index("target")
    unified = pd.read_csv(DATA_DIR / "predictions.csv")
    metrics = figure4.dense.output_metrics(unified)
    return gates, unified, metrics


def draw_topology(ax: plt.Axes) -> None:
    figure4.dense.previous.draw_panel_a(ax)
    for annotation in list(ax.texts):
        if annotation.get_text() in {"modalities", "target-specialized experts", "direct outputs"} \
                or annotation.get_text().startswith("ribbon widths are schematic"):
            annotation.remove()
    ax.set_ylim(0.12, 0.90)


def generate_figure4() -> None:
    output = HERE / "Figure4"; panels = output / "independent_panels"
    gates, unified, metrics = figure4_data()

    fig = plt.figure(figsize=(7.2, 8.15))
    grid = fig.add_gridspec(3, 1, left=0.085, right=0.985, bottom=0.055, top=0.98,
                           hspace=0.27, height_ratios=[0.78, 1.22, 2.75])
    draw_topology(fig.add_subplot(grid[0, 0]))
    figure4.draw_gate_profiles(fig, grid[1, 0], gates)
    figure4.draw_scatter_atlas(fig, grid[2, 0], unified, metrics)
    relabel_gate_axes(fig); enlarge_text(fig, factor=1.10, minimum=5.8, panel_size=10.0)
    save_all(fig, output, "Figure4_updated_CCF_iCCF_composite")

    fig = plt.figure(figsize=(7.4, 1.95)); ax = fig.add_axes([0.08, 0.07, 0.90, 0.88])
    draw_topology(ax); enlarge_text(fig, factor=1.28, minimum=7.8)
    save_all(fig, panels, "Figure4a_routing_topology")

    fig = plt.figure(figsize=(7.4, 3.15)); grid = fig.add_gridspec(1, 1, left=0.09, right=0.985, bottom=0.25, top=0.95)
    figure4.draw_gate_profiles(fig, grid[0, 0], gates, show_heading=False)
    relabel_gate_axes(fig); enlarge_text(fig, factor=1.25, minimum=7.2)
    for axis in fig.axes:
        for label in axis.get_xticklabels():
            label.set_rotation(20); label.set_rotation_mode("anchor"); label.set_ha("right"); label.set_va("top")
    save_all(fig, panels, "Figure4b_effective_gate_weights")

    fig = plt.figure(figsize=(7.4, 5.15)); grid = fig.add_gridspec(1, 1, left=0.09, right=0.985, bottom=0.09, top=0.96)
    figure4.draw_scatter_atlas(fig, grid[0, 0], unified, metrics, show_heading=False)
    enlarge_text(fig, factor=1.25, minimum=7.5)
    save_all(fig, panels, "Figure4c_observed_vs_predicted")


def figure5_data():
    gates = pd.read_csv(DATA_DIR / "mean_effective_gates.csv").set_index("target")
    modality = pd.read_csv(DATA_DIR / "modality_ablation_comparison_rp.csv").set_index("target")
    comparison = pd.read_csv(DATA_DIR / "model_comparison_rp.csv").set_index("target")
    unified = pd.read_csv(DATA_DIR / "predictions.csv")
    figure5.source.previous.RESULT = DATA_DIR
    paired_single, _ = figure5.source.previous.build_paired_errors(modality)
    paired_classical, _ = figure5.source.build_classical_paired_errors(unified, comparison)
    diagnostics = figure5.source.diagnostic_table(unified)
    delta_single = modality.loc[figure5.source.TARGETS, "delta_current_vs_best_single"]
    delta_classical = comparison.loc[figure5.source.TARGETS, "delta_unified_vs_best_classical"]
    return gates, paired_single, paired_classical, diagnostics, delta_single, delta_classical


def relabel_figure5_gate(fig: plt.Figure) -> None:
    for text in fig.findobj(match=Text):
        if text.get_text().strip() == "fusion gate":
            text.set_text("fusion/context gate")


def generate_figure5() -> None:
    output = HERE / "Figure5"; panels = output / "independent_panels"
    gates, paired_single, paired_classical, diagnostics, delta_single, delta_classical = figure5_data()

    fig = plt.figure(figsize=(7.2, 9.35), facecolor="white")
    ax_a = fig.add_axes([0.055, 0.525, 0.92, 0.375])
    ax_b = fig.add_axes([0.135, 0.085, 0.835, 0.335])
    figure5.draw_atlas_relayout(ax_a, gates, diagnostics, delta_single, delta_classical)
    figure5.source.draw_record_distributions(ax_b, paired_single, paired_classical)
    relabel_figure5_gate(fig)
    enlarge_text(fig, factor=1.08, minimum=5.6, panel_size=10.0)
    save_all(fig, output, "Figure5_updated_CCF_iCCF_composite")

    fig = plt.figure(figsize=(7.4, 5.85), facecolor="white"); ax = fig.add_axes([0.060, 0.060, 0.91, 0.78])
    figure5.draw_atlas_relayout(ax, gates, diagnostics, delta_single, delta_classical)
    relabel_figure5_gate(fig)
    enlarge_text(fig, factor=1.20, panel_size=12.0)
    save_all(fig, panels, "Figure5a_integrated_target_atlas")

    fig = plt.figure(figsize=(7.4, 5.25), facecolor="white"); ax = fig.add_axes([0.135, 0.135, 0.835, 0.66])
    figure5.source.draw_record_distributions(ax, paired_single, paired_classical)
    enlarge_text(fig, factor=1.20, panel_size=12.0)
    save_all(fig, panels, "Figure5b_record_level_generalization")


def copy_figure6_source_data(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    names = [
        "attribution_method.json", "checkpoint_attribution_arrays.npz",
        "population_spectral_attribution.csv", "representative_rgb.png",
        "representative_sample_metadata.csv", "representative_spectrum_and_attribution.csv",
        "spectral_attribution_stability.csv", "attribution_band_share_comparison.csv",
        "attribution_band_share_by_target.csv", "model_performance_comparison.csv",
    ]
    for name in names:
        shutil.copy2(FIGURE6_EXPORTS / name, target / name)


def generate_figure6() -> None:
    output = HERE / "Figure6"
    copy_figure6_source_data(output)
    import render_figure6_from_exports as composite

    composite.DATA_DIR = output
    composite.RESULT_DIR = NEW_MODEL
    composite.main()
    for suffix in ("svg", "pdf", "png", "tiff"):
        shutil.copy2(
            output / f"Figure6_checkpoint_attribution.{suffix}",
            output / f"Figure6_updated_CCF_iCCF_composite.{suffix}",
        )

    import render_figure6_individual_panels as panels

    panels.DATA_DIR = output
    panels.RESULT_DIR = NEW_MODEL
    panels.OUT = output / "independent_panels"
    panels.main()


def main() -> None:
    generate_figure3()
    generate_figure4()
    generate_figure5()
    generate_figure6()
    print(f"generated updated Figure 3-6: {HERE}")


if __name__ == "__main__":
    main()
