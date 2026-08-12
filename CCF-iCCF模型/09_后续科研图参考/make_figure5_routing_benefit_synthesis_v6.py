from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "CCF-iCCF模型"
RESULT = MODEL / "02_统一模型结果"
GATE_FILE = MODEL / "03_iCCF前置与路由结果" / "iCCF原始输入模型" / "mean_expert_gates.csv"
IMAGE_PRED = MODEL / "05_对比实验" / "仅图像_CCF" / "predictions.csv"
SPECTRA_PRED = MODEL / "05_对比实验" / "仅光谱_CCF" / "predictions.csv"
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

INK = "#28363C"
MUTED = "#6A7A81"
AXIS = "#96A4AA"
GRID = "#E0E6E8"
IMAGE = "#D69B32"
SPECTRA = "#557DBA"
FUSION = "#7F6BAD"
CCF = "#28647A"
WEATHER = "#AD8032"
ICCF = "#4B9B8D"
DERIVED = "#7F6BAD"

TARGETS = [
    "free_amino_acids",
    "caffeine",
    "water_extract",
    "chlorophyll",
    "tea_polyphenols",
    "phenol_amino_ratio",
]
DIRECT_TARGETS = TARGETS[:-1]
SHORT = {
    "free_amino_acids": "FAA",
    "caffeine": "CAF",
    "water_extract": "WE",
    "chlorophyll": "CHL",
    "tea_polyphenols": "TP",
    "phenol_amino_ratio": "P/A",
}
LONG = {
    "free_amino_acids": "Free amino acids",
    "caffeine": "Caffeine",
    "water_extract": "Water extract",
    "chlorophyll": "Chlorophyll",
    "tea_polyphenols": "Tea polyphenols",
    "phenol_amino_ratio": "Phenol/amino-\nacid ratio",
}
EXPERT = {
    "free_amino_acids": ("CCF", CCF, "o"),
    "caffeine": ("weather CCF", WEATHER, "s"),
    "water_extract": ("iCCF", ICCF, "^"),
    "chlorophyll": ("iCCF", ICCF, "^"),
    "tea_polyphenols": ("CCF", CCF, "o"),
    "phenol_amino_ratio": ("derived", DERIVED, "D"),
}


def panel_label(ax, label, x=-0.08, y=1.03):
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.0, fontweight="bold", color=INK, clip_on=False)


def style_axis(ax, grid=None):
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=2.2, width=0.55, color=AXIS, pad=1.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def ternary_xy(image_weight, spectral_weight, fusion_weight):
    height = np.sqrt(3) / 2
    x = spectral_weight + 0.5 * fusion_weight
    y = height * fusion_weight
    return float(x), float(y)


def draw_ternary(ax, gates, gains):
    height = np.sqrt(3) / 2
    vertices = np.array([[0, 0], [1, 0], [0.5, height], [0, 0]])
    ax.plot(vertices[:, 0], vertices[:, 1], color=AXIS, lw=0.8)
    for level in [0.25, 0.50, 0.75]:
        # Constant fusion, image and spectra guides.
        ax.plot([0.5 * level, 1 - 0.5 * level], [height * level, height * level],
                color=GRID, lw=0.45)
        ax.plot([1 - level, 0.5 * (1 - level)], [0, height * (1 - level)],
                color=GRID, lw=0.45)
        ax.plot([level, level + 0.5 * (1 - level)], [0, height * (1 - level)],
                color=GRID, lw=0.45)

    positions = {}
    label_positions = {
        "FAA": (0.70, 0.37, "left"),
        "CAF": (0.54, 0.51, "left"),
        "WE": (0.34, 0.23, "left"),
        "CHL": (0.31, 0.40, "left"),
        "TP": (0.60, 0.20, "left"),
    }
    for target in DIRECT_TARGETS:
        row = gates.loc[target]
        x, y = ternary_xy(row.image_bypass, row.spectral_bypass, row.cross_attention_fusion)
        positions[target] = (x, y)
        gain = float(gains.loc[target])
        expert_name, color, marker = EXPERT[target]
        size = 42 + 470 * gain
        ax.scatter(x, y, s=size, marker=marker, fc=color, ec="white", lw=0.75, zorder=4)
        label_x, label_y, alignment = label_positions[SHORT[target]]
        ax.annotate(
            SHORT[target],
            xy=(x, y),
            xytext=(label_x, label_y),
            ha=alignment,
            va="center",
            fontsize=5.3,
            fontweight="bold",
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.55,
                        "shrinkA": 1.5, "shrinkB": 4.0},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.3},
        )

    derived_x, derived_y = 1.17, 0.54
    for source in ["free_amino_acids", "tea_polyphenols"]:
        x, y = positions[source]
        ax.annotate("", xy=(derived_x - 0.075, derived_y), xytext=(x, y),
                    arrowprops={"arrowstyle": "-", "color": DERIVED, "lw": 0.65,
                                "ls": (0, (3, 2)), "alpha": 0.75})
    ax.add_patch(Circle((derived_x, derived_y), 0.060, fc="white", ec=DERIVED, lw=1.0))
    ax.text(derived_x, derived_y, "P/A", ha="center", va="center", fontsize=5.0,
            color=DERIVED, fontweight="bold")
    ax.text(derived_x, derived_y - 0.095, "derived\n" + r"$\Delta R_p$ +0.008", ha="center",
            va="top", fontsize=4.4, color=DERIVED, linespacing=1.05)

    ax.text(-0.04, -0.035, "Image", ha="right", va="top", fontsize=5.4,
            color=IMAGE, fontweight="bold")
    ax.text(1.03, 0.030, "Spectra", ha="left", va="bottom", fontsize=5.4,
            color=SPECTRA, fontweight="bold")
    ax.text(0.50, height + 0.045, "Fusion", ha="center", va="bottom", fontsize=5.4,
            color=FUSION, fontweight="bold")

    expert_handles = [
        Line2D([], [], marker="o", ls="", mfc=CCF, mec="white", ms=4.5, label="CCF"),
        Line2D([], [], marker="s", ls="", mfc=WEATHER, mec="white", ms=4.5,
               label="weather CCF"),
        Line2D([], [], marker="^", ls="", mfc=ICCF, mec="white", ms=4.5, label="iCCF"),
    ]
    expert_legend = ax.legend(handles=expert_handles, ncol=3, loc="lower left",
                              bbox_to_anchor=(0.00, -0.02), frameon=False,
                              fontsize=4.7, handletextpad=0.25, columnspacing=0.55)
    ax.add_artist(expert_legend)
    size_handles = [
        ax.scatter([], [], s=42 + 470 * value, fc="white", ec=AXIS, lw=0.7,
                   label=f"{value:.2f}")
        for value in [0.05, 0.15, 0.25]
    ]
    ax.legend(handles=size_handles, title=r"$\Delta R_p$ vs best single", ncol=3,
              loc="lower right", bbox_to_anchor=(1.0, -0.02), frameon=False,
              fontsize=4.5, title_fontsize=4.6, handletextpad=0.15, columnspacing=0.35)

    ax.set_xlim(-0.12, 1.34)
    ax.set_ylim(-0.11, 0.96)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Routing landscape and multimodal gain", loc="left", pad=2,
                 fontweight="bold", color=INK)
    panel_label(ax, "a", x=-0.06, y=1.01)


def build_paired_errors(modality):
    unified = pd.read_csv(RESULT / "predictions.csv")
    image = pd.read_csv(IMAGE_PRED)
    spectra = pd.read_csv(SPECTRA_PRED)
    image = image[image["set"] == "prediction"][
        ["sample_id", "target", "predicted"]
    ].rename(columns={"predicted": "image_predicted"})
    spectra = spectra[spectra["set"] == "prediction"][
        ["sample_id", "target", "predicted"]
    ].rename(columns={"predicted": "spectra_predicted"})
    data = unified.merge(image, on=["sample_id", "target"]).merge(
        spectra, on=["sample_id", "target"]
    )
    scale = data.groupby("target").measured.std()
    data["unified_error"] = (data.predicted - data.measured).abs() / data.target.map(scale)
    data["image_error"] = (data.image_predicted - data.measured).abs() / data.target.map(scale)
    data["spectra_error"] = (data.spectra_predicted - data.measured).abs() / data.target.map(scale)
    best_modality = {
        target: "image"
        if modality.loc[target, "image_only_CCF_Net"]
        >= modality.loc[target, "spectra_only_CCF_Net"]
        else "spectra"
        for target in TARGETS
    }
    data["best_single_error"] = [
        row.image_error if best_modality[row.target] == "image" else row.spectra_error
        for row in data.itertuples()
    ]
    data["error_reduction"] = data.best_single_error - data.unified_error
    return data, best_modality


def draw():
    gates = pd.read_csv(GATE_FILE).set_index("target")
    modality = pd.read_csv(RESULT / "modality_ablation_comparison_rp.csv").set_index("target")
    gains = modality.loc[DIRECT_TARGETS, "delta_current_vs_best_single"]
    paired, best_modality = build_paired_errors(modality)

    fig = plt.figure(figsize=(7.2, 6.15))
    outer = fig.add_gridspec(
        2,
        5,
        left=0.125,
        right=0.98,
        bottom=0.085,
        top=0.955,
        height_ratios=[0.88, 1.12],
        hspace=0.48,
        wspace=0.75,
    )

    ax_a = fig.add_subplot(outer[0, :3])
    draw_ternary(ax_a, gates, gains)

    ax_b = fig.add_subplot(outer[0, 3:])
    fusion_weights = gates.loc[DIRECT_TARGETS, "cross_attention_fusion"]
    expert_offsets = {
        "FAA": (-0.004, 0.014, "center"),
        "CAF": (-0.004, 0.014, "right"),
        "WE": (-0.002, 0.014, "center"),
        "CHL": (0.005, 0.014, "left"),
        "TP": (0.005, 0.012, "left"),
    }
    for target in DIRECT_TARGETS:
        x = float(fusion_weights.loc[target])
        y = float(gains.loc[target])
        _, color, marker = EXPERT[target]
        ax_b.scatter(x, y, s=36, marker=marker, fc=color, ec="white", lw=0.6, zorder=3)
        dx, dy, alignment = expert_offsets[SHORT[target]]
        ax_b.text(x + dx, y + dy, f"{SHORT[target]}  {y:+.3f}", fontsize=4.8,
                  color=color, fontweight="bold", ha=alignment)
    coefficient = np.polyfit(fusion_weights.to_numpy(float), gains.to_numpy(float), 1)
    x_line = np.linspace(0.33, 0.49, 100)
    ax_b.plot(x_line, coefficient[0] * x_line + coefficient[1], color=AXIS,
              lw=0.8, ls=(0, (3, 2)), zorder=1)
    rho = float(fusion_weights.corr(gains, method="spearman"))
    ax_b.text(0.03, 0.96, f"descriptive Spearman $\\rho$ = {rho:.2f}; n = 5",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=4.6, color=MUTED)
    ax_b.set_xlim(0.325, 0.495)
    ax_b.set_ylim(-0.015, 0.305)
    ax_b.set_xlabel("Mean fusion gate weight")
    ax_b.set_ylabel(r"$\Delta R_p$ vs best single modality")
    ax_b.set_title("Fusion emphasis tracks target-level gain", loc="left", pad=4,
                   fontweight="bold", color=INK)
    panel_label(ax_b, "b", x=-0.17)
    style_axis(ax_b, "both")

    ax_c = fig.add_subplot(outer[1, :])
    rng = np.random.default_rng(20260724)
    y_positions = np.arange(len(TARGETS))[::-1]
    summaries = []
    for yi, target in zip(y_positions, TARGETS):
        values = paired.loc[paired.target == target, "error_reduction"].to_numpy(float)
        _, color, marker = EXPERT[target]
        jitter = rng.uniform(-0.135, 0.135, size=len(values))
        ax_c.scatter(values, yi + jitter, s=11, marker="o", fc=mpl.colors.to_rgba(color, 0.34),
                     ec="white", lw=0.25, zorder=2)
        q1, median, q3 = np.quantile(values, [0.25, 0.50, 0.75])
        ax_c.plot([q1, q3], [yi, yi], color=color, lw=3.0, solid_capstyle="round", zorder=3)
        ax_c.scatter(median, yi, s=31, marker="D", fc=color, ec="white", lw=0.55, zorder=4)
        share = float(np.mean(values > 0))
        delta_rp = float(modality.loc[target, "delta_current_vs_best_single"])
        summaries.append((target, median, share, delta_rp))
        ax_c.text(1.47, yi, f"{share * 100:4.1f}%   |   {delta_rp:+.3f}",
                  ha="left", va="center", fontsize=4.9, color=color, fontweight="bold")

    ax_c.axvline(0, color=AXIS, lw=0.75, ls=(0, (3, 2)))
    for yi in y_positions:
        ax_c.axhline(yi, color=GRID, lw=0.45, zorder=0)
    ax_c.text(1.47, 5.38, "records improved   |   " + r"$\Delta R_p$", ha="left", va="bottom",
              fontsize=4.7, color=MUTED)
    ax_c.set_yticks(y_positions, [LONG[target] for target in TARGETS])
    ax_c.set_xlim(-1.05, 1.90)
    ax_c.set_ylim(-0.55, 5.55)
    ax_c.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax_c.set_xlabel(
        "normalized absolute error reduction: best single modality - CCF-iCCF "
        "(positive favors CCF-iCCF)"
    )
    ax_c.set_title("Record-level benefit beyond the best single modality", loc="left", pad=14,
                   fontweight="bold", color=INK)
    panel_label(ax_c, "c", x=-0.06, y=1.075)
    style_axis(ax_c)
    handles = [
        Line2D([], [], marker="o", ls="", mfc=mpl.colors.to_rgba(INK, 0.30),
               mec="white", ms=4.2, label="independent record"),
        Line2D([], [], color=INK, lw=3.0, label="interquartile range"),
        Line2D([], [], marker="D", ls="", mfc=INK, mec="white", ms=4.2, label="median"),
    ]
    ax_c.legend(handles=handles, ncol=3, loc="lower left", bbox_to_anchor=(0.25, 1.065),
                frameon=False, fontsize=4.7, handletextpad=0.3, columnspacing=0.7)
    ax_c.text(0.99, 1.075, "n = 64 independent records per target",
              transform=ax_c.transAxes, ha="right", va="bottom", fontsize=4.7, color=MUTED)

    stem = OUT / "Figure5_routing_to_benefit_synthesis_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    draw()
