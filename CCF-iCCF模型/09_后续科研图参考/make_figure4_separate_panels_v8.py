from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_figure4_clear_v6 as combined


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "绘图" / "CCF-iCCF_Figure4_single_optimization" / "separate_panels"
OUT.mkdir(parents=True, exist_ok=True)


def save_panel(fig, name):
    stem = OUT / name
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.025,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def draw_panel_a():
    fig = plt.figure(figsize=(6.35, 1.42))
    ax = fig.add_axes([0.085, 0.06, 0.90, 0.90])
    combined.dense.previous.draw_panel_a(ax)
    for annotation in list(ax.texts):
        if annotation.get_text() in {
            "modalities",
            "target-specialized experts",
            "direct outputs",
        } or annotation.get_text().startswith("ribbon widths are schematic"):
            annotation.remove()
    ax.set_ylim(0.12, 0.90)
    save_panel(fig, "Figure4a_routing_topology_600dpi")


def draw_panel_b(gates):
    fig = plt.figure(figsize=(6.35, 2.12))
    gs = fig.add_gridspec(1, 1, left=0.085, right=0.985, bottom=0.12, top=0.97)
    combined.draw_gate_profiles(fig, gs[0, 0], gates, show_heading=False)
    save_panel(fig, "Figure4b_modality_weights_600dpi")


def draw_panel_c(unified, metrics):
    fig = plt.figure(figsize=(6.35, 4.25))
    gs = fig.add_gridspec(1, 1, left=0.085, right=0.985, bottom=0.09, top=0.98)
    combined.draw_scatter_atlas(fig, gs[0, 0], unified, metrics, show_heading=False)
    save_panel(fig, "Figure4c_six_target_scatter_600dpi")


def draw():
    gates, _, unified = combined.dense.previous.load_data()
    metrics = combined.dense.output_metrics(unified)
    draw_panel_a()
    draw_panel_b(gates)
    draw_panel_c(unified, metrics)


if __name__ == "__main__":
    draw()
    print(OUT)
