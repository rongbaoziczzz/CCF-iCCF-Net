# -*- coding: utf-8 -*-
"""Generate large-text independent panels for updated CCF-iCCF Figures 3-6."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import generate_updated_figure3_6 as base


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "独立分图_大字体"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def repository_output_path(value: Path) -> Path:
    if value.is_absolute():
        raise ValueError("--output must be a repository-relative path")
    resolved = (PACKAGE_ROOT / value).resolve()
    try:
        resolved.relative_to(PACKAGE_ROOT)
    except ValueError as error:
        raise ValueError("--output must remain inside the repository") from error
    return resolved


def figure3(output: Path) -> None:
    panel_dir = output / "Figure3"
    comp, modality, errors, ranks, win_rates = base.figure3_data()

    fig = plt.figure(figsize=(9.0, 3.4))
    ax = fig.add_axes([0.095, 0.24, 0.86, 0.61])
    base.figure3.draw_panel_a(ax, comp, ranks)
    base.enlarge_text(fig, factor=1.55, minimum=9.5, panel_size=15.0)
    base.save_all(fig, panel_dir, "Figure3a_rank_trajectories_large_text")

    fig = plt.figure(figsize=(5.8, 5.0))
    ax = fig.add_axes([0.30, 0.18, 0.66, 0.68])
    base.figure3.draw_panel_b(ax, modality)
    base.enlarge_text(fig, factor=1.50, minimum=9.5, panel_size=15.0)
    base.save_all(fig, panel_dir, "Figure3b_modality_comparison_large_text")

    fig = plt.figure(figsize=(5.8, 5.0))
    ax = fig.add_axes([0.18, 0.18, 0.78, 0.70])
    base.figure3.draw_panel_c(ax, errors)
    for annotation in ax.texts:
        if annotation.get_text().startswith("n = 384"):
            annotation.set_position((0.02, 1.02))
            annotation.set_va("bottom")
            annotation.set_clip_on(False)
    base.enlarge_text(fig, factor=1.50, minimum=9.5, panel_size=15.0)
    base.save_all(fig, panel_dir, "Figure3c_normalized_error_ecdf_large_text")

    fig = plt.figure(figsize=(9.0, 3.6))
    ax = fig.add_axes([0.10, 0.22, 0.85, 0.56])
    base.figure3.draw_panel_d(ax, win_rates, add_letter=False, wide=True)
    fig.text(0.025, 0.93, "d", ha="left", va="top", fontweight="bold", color=base.figure3.INK)
    base.enlarge_text(fig, factor=1.55, minimum=9.5, panel_size=15.0)
    base.save_all(fig, panel_dir, "Figure3d_paired_win_share_large_text")


def figure4(output: Path) -> None:
    panel_dir = output / "Figure4"
    gates, unified, metrics = base.figure4_data()

    fig = plt.figure(figsize=(9.0, 2.8))
    ax = fig.add_axes([0.07, 0.08, 0.92, 0.88])
    base.draw_topology(ax)
    base.enlarge_text(fig, factor=1.50, minimum=9.5, panel_size=15.0)
    base.save_all(fig, panel_dir, "Figure4a_routing_topology_large_text")

    fig = plt.figure(figsize=(9.0, 4.0))
    grid = fig.add_gridspec(1, 1, left=0.085, right=0.985, bottom=0.26, top=0.95)
    base.figure4.draw_gate_profiles(fig, grid[0, 0], gates, show_heading=False)
    base.relabel_gate_axes(fig)
    base.enlarge_text(fig, factor=1.50, minimum=9.5, panel_size=15.0)
    for axis in fig.axes:
        for label in axis.get_xticklabels():
            label.set_rotation(18)
            label.set_rotation_mode("anchor")
            label.set_ha("right")
            label.set_va("top")
    base.save_all(fig, panel_dir, "Figure4b_effective_gate_weights_large_text")

    fig = plt.figure(figsize=(9.2, 6.5))
    grid = fig.add_gridspec(1, 1, left=0.085, right=0.985, bottom=0.09, top=0.96)
    base.figure4.draw_scatter_atlas(fig, grid[0, 0], unified, metrics, show_heading=False)
    base.enlarge_text(fig, factor=1.40, minimum=8.8, panel_size=15.0)
    base.save_all(fig, panel_dir, "Figure4c_observed_vs_predicted_large_text")


def figure5(output: Path) -> None:
    panel_dir = output / "Figure5"
    gates, paired_single, paired_classical, diagnostics, delta_single, delta_classical = base.figure5_data()

    fig = plt.figure(figsize=(9.2, 7.0), facecolor="white")
    ax = fig.add_axes([0.06, 0.06, 0.91, 0.82])
    base.figure5.draw_atlas_relayout(ax, gates, diagnostics, delta_single, delta_classical)
    base.relabel_figure5_gate(fig)
    base.enlarge_text(fig, factor=1.45, minimum=8.7, panel_size=15.0)
    base.save_all(fig, panel_dir, "Figure5a_integrated_target_atlas_large_text")

    fig = plt.figure(figsize=(9.2, 6.5), facecolor="white")
    ax = fig.add_axes([0.13, 0.13, 0.84, 0.68])
    base.figure5.source.draw_record_distributions(ax, paired_single, paired_classical)
    base.enlarge_text(fig, factor=1.45, minimum=9.0, panel_size=15.0)
    base.save_all(fig, panel_dir, "Figure5b_record_level_generalization_large_text")


def figure6(output: Path) -> None:
    import render_figure6_individual_panels as panels

    panels.DATA_DIR = base.HERE / "Figure6"
    panels.RESULT_DIR = base.NEW_MODEL
    panels.OUT = output / "Figure6"

    original_save = panels.save_all
    original_figure = panels.plt.figure

    def enlarged_figure(*args, **kwargs):
        figsize = kwargs.get("figsize")
        if figsize:
            kwargs["figsize"] = (figsize[0] * 1.25, figsize[1] * 1.25)
        return original_figure(*args, **kwargs)

    def enlarged_save(fig, stem):
        base.enlarge_text(fig, factor=1.20, minimum=10.5, panel_size=16.0)
        original_save(fig, stem)

    panels.plt.figure = enlarged_figure
    panels.save_all = enlarged_save
    try:
        panels.main()
    finally:
        panels.plt.figure = original_figure
        panels.save_all = original_save


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT.relative_to(PACKAGE_ROOT),
    )
    args = parser.parse_args()
    output = repository_output_path(args.output)
    figure3(output)
    figure4(output)
    figure5(output)
    figure6(output)
    print(f"saved large-text independent panels to {output.relative_to(PACKAGE_ROOT)}")


if __name__ == "__main__":
    main()
