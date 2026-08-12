from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "CCF-iCCF模型" / "02_统一模型结果"
ROUTER = ROOT / "CCF-iCCF模型" / "03_iCCF前置与路由结果"
OUT = ROOT / "绘图" / "CCF-iCCF_Figure4_single_optimization"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.3,
        "axes.labelsize": 6.2,
        "xtick.labelsize": 5.7,
        "ytick.labelsize": 5.7,
        "legend.fontsize": 5.0,
        "axes.linewidth": 0.62,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#2E353A"
MUTED = "#77848A"
GRID = "#DDE3E5"
CCF = "#245D78"
ICCF = "#4B9789"
IMAGE = "#D29A37"
SPECTRA = "#5278B8"
FUSION = "#7C6AA9"
WEATHER = "#A67C36"
WARNING = "#B85C57"
PALE = "#E5EAEC"
PALE_VIOLET = "#E9E5F1"

DIRECT_TARGETS = [
    "free_amino_acids",
    "caffeine",
    "water_extract",
    "chlorophyll",
    "tea_polyphenols",
]
SHORT = {
    "free_amino_acids": "FAA",
    "caffeine": "CAF",
    "water_extract": "WE",
    "chlorophyll": "CHL",
    "tea_polyphenols": "TP",
    "phenol_amino_ratio": "P/A",
}


def panel_letter(ax, label, x=-0.10, y=1.035):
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


def style(ax, grid=None):
    ax.tick_params(length=2.2, width=0.55, color="#879196", pad=2)
    ax.spines["left"].set_color("#9AA4A9")
    ax.spines["bottom"].set_color("#9AA4A9")
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def ribbon(ax, x0, y0, h0, x1, y1, h1, color, alpha=0.45):
    control_1 = x0 + (x1 - x0) * 0.38
    control_2 = x0 + (x1 - x0) * 0.62
    vertices = [
        (x0, y0),
        (control_1, y0),
        (control_2, y1),
        (x1, y1),
        (x1, y1 + h1),
        (control_2, y1 + h1),
        (control_1, y0 + h0),
        (x0, y0 + h0),
        (x0, y0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(vertices, codes), fc=color, ec="none", alpha=alpha))


def load_data():
    gates = pd.read_csv(
        ROUTER / "iCCF原始输入模型" / "mean_expert_gates.csv"
    ).set_index("target")
    experts = pd.read_csv(ROUTER / "iCCF三专家路由" / "predictions.csv")
    unified = pd.read_csv(RESULT / "predictions.csv")
    return gates, experts, unified


def expert_rp_table(experts):
    columns = {
        "original CCF": "original_prediction",
        "weather CCF": "weather_prediction",
        "iCCF": "iccf_prediction",
    }
    rows = []
    for target in DIRECT_TARGETS:
        data = experts[experts.target == target]
        for label, column in columns.items():
            rp = float(np.corrcoef(data[column], data.measured)[0, 1])
            rows.append((target, label, rp))
    return pd.DataFrame(rows, columns=["target", "expert", "Rp"])


def caffeine_summary(experts):
    data = experts[experts.target == "caffeine"].copy()
    data["experiment"] = data.sample_id.str.extract(r"^(\d+)").astype(int)
    rows = []
    for experiment, group in data.groupby("experiment"):
        rows.append(
            {
                "experiment": experiment,
                "n": len(group),
                "original_bias": float((group.original_prediction - group.measured).mean()),
                "weather_bias": float((group.weather_prediction - group.measured).mean()),
            }
        )
    summary = pd.DataFrame(rows).sort_values("experiment")
    metrics = {
        "original_Rp": float(np.corrcoef(data.original_prediction, data.measured)[0, 1]),
        "weather_Rp": float(np.corrcoef(data.weather_prediction, data.measured)[0, 1]),
        "original_MAE": float(np.abs(data.original_prediction - data.measured).mean()),
        "weather_MAE": float(np.abs(data.weather_prediction - data.measured).mean()),
    }
    return summary, metrics


def ratio_summary(unified):
    pivot = unified.pivot_table(
        index=["sample_id", "experiment"],
        columns="target",
        values=["measured", "predicted"],
    )
    derived = pivot[("predicted", "tea_polyphenols")] / pivot[("predicted", "free_amino_acids")]
    stored = pivot[("predicted", "phenol_amino_ratio")]
    measured = pivot[("measured", "phenol_amino_ratio")]
    residual = stored - measured
    metrics = {
        "n": len(stored),
        "Rp": float(np.corrcoef(stored, measured)[0, 1]),
        "MAE": float(np.abs(residual).mean()),
        "closure": float(np.max(np.abs(stored - derived))),
    }
    return measured.to_numpy(float), stored.to_numpy(float), residual.to_numpy(float), metrics


def draw_panel_a(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_letter(ax, "a", x=-0.015, y=0.995)

    nodes = {
        "image": (0.035, 0.67, 0.035, 0.18, IMAGE),
        "spectra": (0.035, 0.40, 0.035, 0.18, SPECTRA),
        "weather": (0.035, 0.19, 0.035, 0.11, WEATHER),
        "ccf": (0.44, 0.59, 0.045, 0.25, CCF),
        "iccf": (0.44, 0.24, 0.045, 0.25, ICCF),
    }
    labels = {
        "image": "image",
        "spectra": "spectra",
        "weather": "weather",
        "ccf": "CCF specialist",
        "iccf": "iCCF mixture",
    }
    for name, (x, y, width, height, color) in nodes.items():
        ax.add_patch(Rectangle((x, y), width, height, fc=color, ec="none"))
        if name in {"ccf", "iccf"}:
            ax.text(x + width / 2, y + height + 0.025, labels[name], ha="center", va="bottom",
                    fontsize=5.1, color=color, fontweight="bold")
        else:
            ax.text(x - 0.012, y + height / 2, labels[name], ha="right", va="center",
                    fontsize=5.4, color=INK)

    ribbon(ax, 0.070, 0.745, 0.050, 0.440, 0.735, 0.050, IMAGE, 0.52)
    ribbon(ax, 0.070, 0.685, 0.045, 0.440, 0.325, 0.045, IMAGE, 0.38)
    ribbon(ax, 0.070, 0.475, 0.055, 0.440, 0.650, 0.055, SPECTRA, 0.48)
    ribbon(ax, 0.070, 0.410, 0.070, 0.440, 0.270, 0.070, SPECTRA, 0.48)
    ribbon(ax, 0.070, 0.215, 0.055, 0.440, 0.790, 0.040, WEATHER, 0.55)

    target_y = {"FAA": 0.77, "CAF": 0.63, "TP": 0.49, "WE": 0.30, "CHL": 0.16}
    ccf_starts = [0.755, 0.675, 0.605]
    iccf_starts = [0.345, 0.270]
    for (label, y), start in zip(list(target_y.items())[:3], ccf_starts):
        ax.add_patch(Rectangle((0.855, y), 0.030, 0.060, fc=CCF, ec="none"))
        ribbon(ax, 0.485, start, 0.040, 0.855, y + 0.010, 0.040, CCF, 0.42)
        ax.text(0.900, y + 0.030, label, ha="left", va="center", fontsize=5.5,
                color=CCF, fontweight="bold")
    for (label, y), start in zip(list(target_y.items())[3:], iccf_starts):
        ax.add_patch(Rectangle((0.855, y), 0.030, 0.060, fc=ICCF, ec="none"))
        ribbon(ax, 0.485, start, 0.045, 0.855, y + 0.008, 0.044, ICCF, 0.42)
        ax.text(0.900, y + 0.030, label, ha="left", va="center", fontsize=5.5,
                color=ICCF, fontweight="bold")

    ax.text(0.22, 0.92, "modalities", ha="center", fontsize=5.2, color=MUTED)
    ax.text(0.465, 0.92, "target-specialized experts", ha="center", fontsize=5.2, color=MUTED)
    ax.text(0.875, 0.92, "direct outputs", ha="center", fontsize=5.2, color=MUTED)
    ax.text(
        0.50,
        0.055,
        "ribbon widths are schematic; target-mean gates and expert diagnostics are quantified below",
        ha="center",
        fontsize=4.7,
        color=MUTED,
    )


def draw_panel_b(ax, gates):
    routes = ["image_bypass", "spectral_bypass", "cross_attention_fusion"]
    route_labels = ["image", "spectra", "fusion"]
    route_colors = [IMAGE, SPECTRA, FUSION]
    y = np.arange(len(DIRECT_TARGETS))[::-1]

    for yi, target in zip(y, DIRECT_TARGETS):
        values = gates.loc[target, routes].to_numpy(float)
        dominant = int(np.argmax(values))
        ax.plot([-0.35, 2.35], [yi, yi], color=GRID, lw=0.45, zorder=0)
        for xi, (value, color) in enumerate(zip(values, route_colors)):
            edge = INK if xi == dominant else "white"
            width = 1.05 if xi == dominant else 0.45
            ax.scatter(xi, yi, s=55 + 210 * value, fc=color, ec=edge, lw=width, zorder=3)
            ax.text(xi, yi, f"{value:.2f}", ha="center", va="center", fontsize=4.2,
                    color="white", fontweight="bold")
    ax.set_xticks(range(3), route_labels)
    ax.set_yticks(y, [SHORT[t] for t in DIRECT_TARGETS])
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(-0.60, 4.60)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0.98, 1.025, "target means; row maximum outlined", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=4.5, color=MUTED)
    panel_letter(ax, "b", x=-0.18)


def draw_panel_c(ax, rp_table):
    expert_order = ["original CCF", "weather CCF", "iCCF"]
    colors = {"original CCF": CCF, "weather CCF": WEATHER, "iCCF": ICCF}
    markers = {"original CCF": "o", "weather CCF": "^", "iCCF": "s"}
    selected = {
        "free_amino_acids": "original CCF",
        "caffeine": "weather CCF",
        "water_extract": "iCCF",
        "chlorophyll": "iCCF",
        "tea_polyphenols": "original CCF",
    }
    y = np.arange(len(DIRECT_TARGETS))[::-1]
    for yi, target in zip(y, DIRECT_TARGETS):
        data = rp_table[rp_table.target == target].set_index("expert").loc[expert_order]
        values = data.Rp.to_numpy(float)
        ax.plot([values.min(), values.max()], [yi, yi], color="#D1D7D9", lw=1.25,
                solid_capstyle="round", zorder=1)
        for expert, value in zip(expert_order, values):
            is_selected = expert == selected[target]
            ax.scatter(
                value,
                yi,
                s=28 if is_selected else 21,
                marker=markers[expert],
                fc=colors[expert] if is_selected else "white",
                ec=colors[expert],
                lw=0.85,
                zorder=3,
            )
            if is_selected:
                if target == "tea_polyphenols":
                    ax.text(value - 0.018, yi, f"{value:.3f}", ha="right", va="center",
                            fontsize=4.7, color=colors[expert], fontweight="bold")
                else:
                    ax.text(value + 0.018, yi, f"{value:.3f}", ha="left", va="center",
                            fontsize=4.7, color=colors[expert], fontweight="bold")
    handles = [
        plt.Line2D([], [], marker=markers[e], ls="", mfc=colors[e], mec=colors[e], ms=4.2, label=e)
        for e in expert_order
    ]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=0.75)
    ax.set_yticks(y, [SHORT[t] for t in DIRECT_TARGETS])
    ax.set_xlim(0.25, 0.94)
    ax.set_xlabel("expert-only diagnostic $R_p$")
    ax.text(0.02, 0.95, "filled marker = deployed specialist", transform=ax.transAxes,
            ha="left", va="top", fontsize=4.4, color=MUTED)
    panel_letter(ax, "c", x=-0.12)
    style(ax, "x")


def draw_panel_d(ax, caffeine, metrics):
    y = np.arange(len(caffeine))[::-1]
    for yi, row in zip(y, caffeine.itertuples(index=False)):
        ax.annotate(
            "",
            xy=(row.weather_bias, yi),
            xytext=(row.original_bias, yi),
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#AEB7BA", shrinkA=4, shrinkB=4),
            zorder=1,
        )
        ax.scatter(row.original_bias, yi, s=24, marker="o", fc="white", ec=CCF, lw=0.85, zorder=3)
        ax.scatter(row.weather_bias, yi, s=29, marker="D", fc=WEATHER, ec="white", lw=0.45, zorder=4)
    ax.axvline(0, color="#6D787D", lw=0.65, ls=(0, (3, 2)))
    ax.set_yticks(y, [f"E{int(e)}" for e in caffeine.experiment])
    ax.set_xlim(-0.0073, 0.0067)
    ax.set_xlabel("mean caffeine residual (prediction - measured)")
    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=CCF, ms=4.2, label="original CCF"),
        plt.Line2D([], [], marker="D", ls="", mfc=WEATHER, mec="white", ms=4.2, label="weather head"),
    ]
    ax.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=0.8)
    ax.text(
        0.02,
        0.98,
        f"overall $R_p$: {metrics['original_Rp']:.3f} → {metrics['weather_Rp']:.3f}\n"
        f"MAE: {metrics['original_MAE']:.5f} → {metrics['weather_MAE']:.5f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=4.6,
        color=INK,
    )
    ax.text(0.99, 0.04, "n = 16 independent records per experiment; no CI",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.3, color=MUTED)
    panel_letter(ax, "d", x=-0.13)
    style(ax, "x")


def draw_panel_e(parent_ax, measured, predicted, residual, metrics):
    parent_ax.axis("off")
    parent_ax.set_xlim(0, 1)
    parent_ax.set_ylim(0, 1)
    panel_letter(parent_ax, "e", x=-0.03, y=1.035)

    parent_ax.text(0.02, 0.84, r"$\widehat{P/A}=\widehat{TP}/\widehat{FAA}$",
                   ha="left", va="center", fontsize=7.0, color=FUSION, fontweight="bold")
    parent_ax.text(0.02, 0.66, "algebraic closure", ha="left", fontsize=4.7, color=MUTED)
    parent_ax.text(0.02, 0.57, f"max discrepancy = {metrics['closure']:.1e}",
                   ha="left", fontsize=4.8, color=INK)
    parent_ax.text(0.02, 0.42, f"$R_p$ = {metrics['Rp']:.3f}", ha="left", fontsize=5.3,
                   color=FUSION, fontweight="bold")
    parent_ax.text(0.02, 0.32, f"MAE = {metrics['MAE']:.3f}", ha="left", fontsize=4.8, color=INK)
    parent_ax.text(0.02, 0.22, f"n = {metrics['n']} independent records", ha="left", fontsize=4.5, color=MUTED)

    hist_ax = parent_ax.inset_axes([0.02, 0.03, 0.31, 0.13])
    hist_ax.hist(residual, bins=9, color=PALE_VIOLET, edgecolor=FUSION, linewidth=0.45)
    hist_ax.axvline(0, color="#6D787D", lw=0.55, ls=(0, (3, 2)))
    hist_ax.set_yticks([])
    hist_ax.set_xlabel("P/A residual", fontsize=4.4, labelpad=1)
    hist_ax.tick_params(axis="x", labelsize=4.0, length=1.7, pad=1)
    hist_ax.spines["left"].set_visible(False)
    hist_ax.spines["top"].set_visible(False)
    hist_ax.spines["right"].set_visible(False)
    hist_ax.spines["bottom"].set_color("#9AA4A9")

    scatter_ax = parent_ax.inset_axes([0.42, 0.12, 0.56, 0.78])
    lower = min(measured.min(), predicted.min()) - 0.15
    upper = max(measured.max(), predicted.max()) + 0.15
    scatter_ax.plot([lower, upper], [lower, upper], color="#9AA4A9", lw=0.75, ls=(0, (3, 2)))
    scatter_ax.scatter(measured, predicted, s=12, fc=PALE_VIOLET, ec=FUSION, lw=0.45, alpha=0.9)
    scatter_ax.set_xlim(lower, upper)
    scatter_ax.set_ylim(lower, upper)
    scatter_ax.set_xlabel("measured P/A", fontsize=5.0)
    scatter_ax.set_ylabel("derived predicted P/A", fontsize=5.0)
    scatter_ax.tick_params(labelsize=4.5, length=2, pad=1)
    scatter_ax.spines["left"].set_color("#9AA4A9")
    scatter_ax.spines["bottom"].set_color("#9AA4A9")


def draw():
    gates, experts, unified = load_data()
    rp_table = expert_rp_table(experts)
    caffeine, caffeine_metrics = caffeine_summary(experts)
    measured, predicted, residual, ratio_metrics = ratio_summary(unified)

    fig = plt.figure(figsize=(7.2, 5.85))
    gs = fig.add_gridspec(
        3,
        6,
        left=0.075,
        right=0.985,
        bottom=0.090,
        top=0.965,
        wspace=0.78,
        hspace=0.58,
        height_ratios=[1.45, 1.0, 1.0],
    )

    draw_panel_a(fig.add_subplot(gs[0, :]))
    draw_panel_b(fig.add_subplot(gs[1, :2]), gates)
    draw_panel_c(fig.add_subplot(gs[1, 2:]), rp_table)
    draw_panel_d(fig.add_subplot(gs[2, :3]), caffeine, caffeine_metrics)
    draw_panel_e(fig.add_subplot(gs[2, 3:]), measured, predicted, residual, ratio_metrics)

    fig.text(
        0.50,
        0.022,
        "Cold and hot measurements are independent records pooled without averaging; routing summaries are descriptive.",
        ha="center",
        fontsize=4.9,
        color=MUTED,
    )

    stem = OUT / "Figure4_refined_routing_evidence_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
    print(OUT)
