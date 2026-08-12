from __future__ import annotations

from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Polygon
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "CCF-iCCF模型" / "02_统一模型结果"
ROUTER = ROOT / "CCF-iCCF模型" / "03_iCCF前置与路由结果"
BASELINES = ROOT / "CCF-iCCF模型" / "05_对比实验" / "经典模型_同输入"
OUT = ROOT / "绘图" / "CCF-iCCF_后续科研图参考"
OUT.mkdir(parents=True, exist_ok=True)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.2,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.2,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#183B4E"
BLUE = "#2E6688"
BLUE_LIGHT = "#D9E9F2"
TEAL = "#4FA99A"
TEAL_LIGHT = "#DDF1EC"
GOLD = "#D5A645"
GOLD_LIGHT = "#F5E9CE"
VIOLET = "#7B6EA8"
VIOLET_LIGHT = "#E7E2F1"
RED = "#C75B57"
GREEN = "#3D9566"
GREY = "#7B8790"
GREY_LIGHT = "#EEF2F3"
GRID = "#DDE4E7"

TARGETS = [
    "free_amino_acids",
    "caffeine",
    "water_extract",
    "chlorophyll",
    "tea_polyphenols",
    "phenol_amino_ratio",
]
TARGET_LABELS = [
    "Free amino\nacids",
    "Caffeine",
    "Water\nextract",
    "Chlorophyll",
    "Tea\npolyphenols",
    "Phenol/amino-\nacid ratio",
]
SHORT_TARGETS = ["FAA", "CAF", "WE", "CHL", "TP", "P/A"]


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.10,
        1.035,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color=INK,
    )


def clean(ax, grid_axis: str | None = None) -> None:
    ax.tick_params(length=2.5, width=0.65, color=GREY)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.55, alpha=0.9)
        ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9AA7AD")


def title_block(fig, title: str, subtitle: str, tag: str) -> None:
    fig.text(0.035, 0.975, title, ha="left", va="top", fontsize=14.5, fontweight="bold", color=INK)
    fig.text(0.035, 0.938, subtitle, ha="left", va="top", fontsize=7.5, color=GREY)
    fig.text(0.965, 0.934, tag, ha="right", va="top", fontsize=7.2, fontweight="bold", color=TEAL)


def save_figure(fig, stem: str) -> None:
    for suffix, kwargs in (
        (".png", {"dpi": 600}),
        (".svg", {}),
        (".pdf", {}),
    ):
        fig.savefig(OUT / f"{stem}{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def rp(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
        return np.nan
    return float(np.corrcoef(x[mask], y[mask])[0, 1])


def add_value_heatmap(ax, matrix, row_labels, col_labels, vmin, vmax, cmap, fmt=".3f", best_by_col=False):
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(col_labels)), col_labels)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.tick_params(length=0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if not np.isfinite(val):
                text = "NA"
            else:
                text = format(val, fmt)
            color = "white" if np.isfinite(val) and val > (vmin + vmax) / 2 else INK
            weight = "bold" if best_by_col and i == np.nanargmax(matrix[:, j]) else "normal"
            ax.text(j, i, text, ha="center", va="center", fontsize=5.7, color=color, fontweight=weight)
            if best_by_col and i == np.nanargmax(matrix[:, j]):
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec=GOLD, lw=1.25))
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def figure3() -> None:
    comp = pd.read_csv(RESULT / "model_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[TARGETS]
    ab = pd.read_csv(RESULT / "modality_ablation_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[TARGETS]
    pred = pd.read_csv(RESULT / "predictions.csv")
    base_pred = pd.read_csv(BASELINES / "predictions.csv")

    methods = [
        ("PLSR", "PLSR"),
        ("Linear SVR", "SVR_Linear"),
        ("KNN", "KNN"),
        ("Bayesian GPR", "Bayesian_GPR"),
        ("CCF-Net", "original_CCF_Net"),
        ("iCCF-Net", "original_iCCF_Net"),
        ("CCF-iCCF", "unified_CCF_iCCF_Net"),
    ]
    matrix = np.array([[comp.loc[t, col] for t in TARGETS] for _, col in methods], dtype=float)

    fig = plt.figure(figsize=(7.2, 7.05))
    gs = fig.add_gridspec(3, 4, left=0.09, right=0.97, bottom=0.10, top=0.89, hspace=0.52, wspace=0.55,
                          height_ratios=[1.2, 1.0, 1.12])
    title_block(fig, "Figure 3 | Comparative performance and error structure",
                "Current CCF-iCCF results; cold and hot records are pooled as independent observations",
                "PERFORMANCE EVIDENCE")

    ax = fig.add_subplot(gs[0, :3])
    cmap = LinearSegmentedColormap.from_list("rp", ["#F2F4F5", "#B7D4E3", "#2E6688"])
    im = add_value_heatmap(ax, matrix, [m[0] for m in methods], SHORT_TARGETS, 0.15, 0.9, cmap, best_by_col=True)
    panel_label(ax, "a")
    ax.set_title("Pearson correlation across models and targets", loc="left", fontweight="bold", color=INK, pad=7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.023, pad=0.018)
    cbar.set_label("$R_p$", rotation=0, labelpad=8)

    ax = fig.add_subplot(gs[0, 3])
    delta = comp["delta_unified_vs_best_classical"].to_numpy(float)
    y = np.arange(6)[::-1]
    ax.axvline(0, color=GREY, lw=0.8, ls="--")
    for yi, val in zip(y, delta):
        ax.plot([0, val], [yi, yi], color=GREEN if val >= 0 else RED, lw=2)
        ax.scatter(val, yi, s=28, color=GREEN if val >= 0 else RED, zorder=3, edgecolor="white", lw=0.5)
        ax.text(val + 0.008, yi, f"{val:+.3f}", va="center",
                ha="left", fontsize=5.8, color=GREEN if val >= 0 else RED)
    ax.set_yticks(y, SHORT_TARGETS)
    ax.set_xlim(-0.04, 0.20)
    ax.set_xlabel(r"$\Delta R_p$ vs best classical")
    ax.set_title("Advantage margin", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "b")
    clean(ax, "x")

    ax = fig.add_subplot(gs[1, :2])
    xs = np.arange(3)
    for i, t in enumerate(TARGETS):
        vals = [ab.loc[t, "image_only_CCF_Net"], ab.loc[t, "spectra_only_CCF_Net"], ab.loc[t, "current_unified_CCF_iCCF_Net"]]
        ax.plot(xs, vals, lw=1.35, alpha=0.86, marker="o", ms=3.6, label=SHORT_TARGETS[i])
    ax.set_xticks(xs, ["Image", "Spectra", "CCF-iCCF"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("$R_p$")
    ax.set_title("Single-modality to unified fusion", loc="left", fontweight="bold", color=INK)
    ax.legend(ncol=3, loc="lower right", columnspacing=0.8, handlelength=1.3)
    panel_label(ax, "c")
    clean(ax, "y")

    ax = fig.add_subplot(gs[1, 2:])
    frames = []
    for alg in ["PLSR", "SVR-Linear", "KNN", "Bayesian-GPR"]:
        d = base_pred[base_pred["algorithm"] == alg].copy()
        d["method"] = alg
        frames.append(d[["target", "measured", "predicted", "method"]])
    u = pred[["target", "measured", "predicted"]].copy()
    u["method"] = "CCF-iCCF"
    frames.append(u)
    err = pd.concat(frames, ignore_index=True)
    scale = err.groupby("target")["measured"].transform("std").replace(0, np.nan)
    err["n_abs_error"] = (err["predicted"] - err["measured"]).abs() / scale
    order = ["PLSR", "SVR-Linear", "KNN", "Bayesian-GPR", "CCF-iCCF"]
    arrays = [err.loc[err.method == m, "n_abs_error"].dropna().to_numpy() for m in order]
    bp = ax.boxplot(arrays, patch_artist=True, widths=0.62, showfliers=False, medianprops={"color": INK, "lw": 1})
    for patch, color in zip(bp["boxes"], ["#C8C7DD", "#AEB8D7", "#D6D9E4", "#D9CCE0", TEAL_LIGHT]):
        patch.set_facecolor(color)
        patch.set_edgecolor(INK)
        patch.set_linewidth(0.6)
    ax.set_xticks(range(1, 6), ["PLSR", "LinSVR", "KNN", "Bayes", "Ours"], rotation=20)
    ax.set_ylabel("Normalized |error|")
    ax.set_title("Pooled error distributions", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "d")
    clean(ax, "y")

    ax = fig.add_subplot(gs[2, :2])
    before = comp["unified_before_calibration"].to_numpy(float)
    after = comp["unified_CCF_iCCF_Net"].to_numpy(float)
    y = np.arange(6)[::-1]
    for yi, b, a in zip(y, before, after):
        ax.plot([b, a], [yi, yi], color="#A8B5BB", lw=2)
        ax.scatter(b, yi, s=24, color="#A8B5BB", label="Before" if yi == y[0] else None, zorder=3)
        ax.scatter(a, yi, s=28, color=TEAL, label="After" if yi == y[0] else None, zorder=3)
    ax.set_yticks(y, TARGET_LABELS)
    ax.set_xlim(0.35, 0.93)
    ax.set_xlabel("$R_p$")
    ax.set_title("Batch-calibration shift", loc="left", fontweight="bold", color=INK)
    ax.legend(loc="lower right", ncol=2)
    panel_label(ax, "e")
    clean(ax, "x")

    ax = fig.add_subplot(gs[2, 2:])
    q = pred.copy()
    q["abs_error_norm"] = q.groupby("target", group_keys=False).apply(
        lambda z: (z["predicted"] - z["measured"]).abs() / max(z["measured"].std(), 1e-9),
        include_groups=False,
    ).reset_index(level=0, drop=True)
    q["uncertainty_bin"] = q.groupby("target")["predictive_std"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 4, labels=False, duplicates="drop")
    )
    rel = q.groupby("uncertainty_bin", as_index=False).agg(mean_std=("predictive_std", "mean"), mean_error=("abs_error_norm", "mean"))
    ax.bar(rel["uncertainty_bin"] + 1, rel["mean_error"], color=[BLUE_LIGHT, "#BFD8E3", "#91BFCE", TEAL], edgecolor=INK, lw=0.45)
    ax.plot(rel["uncertainty_bin"] + 1, rel["mean_error"], color=INK, marker="o", ms=3, lw=1)
    ax.set_xticks([1, 2, 3, 4], ["Q1\nlow", "Q2", "Q3", "Q4\nhigh"])
    ax.set_ylabel("Mean normalized |error|")
    ax.set_xlabel("Predictive uncertainty quartile")
    ax.set_title("Uncertainty-error concordance", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "f")
    clean(ax, "y")
    fig.text(0.5, 0.018, "Gold outlines mark the best model per target. Repeated-3 results are exploratory and must be interpreted with OOF validation.",
             ha="center", va="bottom", fontsize=5.8, color=GREY)
    save_figure(fig, "Figure3_CCF-iCCF_performance_reference_600dpi")


def rounded_box(ax, xy, width, height, text, fc, ec=INK, fontsize=6.5, weight="normal"):
    patch = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=0.75)
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize,
            color=INK, fontweight=weight)
    return patch


def arrow(ax, start, end, color=GREY, lw=1.0, rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def figure4() -> None:
    ab = pd.read_csv(RESULT / "modality_ablation_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[TARGETS]
    comp = pd.read_csv(RESULT / "model_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[TARGETS]
    gates = pd.read_csv(ROUTER / "iCCF原始输入模型" / "mean_expert_gates.csv").set_index("target")

    fig = plt.figure(figsize=(7.2, 7.0))
    gs = fig.add_gridspec(3, 5, left=0.05, right=0.97, bottom=0.07, top=0.89, hspace=0.55, wspace=0.62,
                          height_ratios=[1.18, 1.0, 1.02])
    title_block(fig, "Figure 4 | Target-specific routing and multimodal contribution",
                "Mechanistic evidence for the CCF-iCCF dual-expert design",
                "FUSION MECHANISM")

    ax = fig.add_subplot(gs[:2, :3])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "a")
    ax.set_title("Dual-expert routing map", loc="left", fontweight="bold", color=INK, pad=8)
    rounded_box(ax, (0.02, 0.75), 0.18, 0.13, "RGB\nencoder", BLUE_LIGHT, weight="bold")
    rounded_box(ax, (0.02, 0.53), 0.18, 0.13, "Spectral TCN\nd = 1, 2, 4", TEAL_LIGHT, weight="bold")
    rounded_box(ax, (0.02, 0.31), 0.18, 0.13, "Weather +\ndrying code", GOLD_LIGHT, weight="bold")
    rounded_box(ax, (0.28, 0.59), 0.18, 0.16, "Cross-modal\nfusion", VIOLET_LIGHT, weight="bold")
    rounded_box(ax, (0.52, 0.66), 0.20, 0.20, "CCF expert\ncorrelation heads\n+ weather caffeine", BLUE_LIGHT, weight="bold")
    rounded_box(ax, (0.52, 0.34), 0.20, 0.20, "iCCF expert\nimage / spectra /\nfusion mixture", TEAL_LIGHT, weight="bold")
    diamond = Polygon([[0.79, 0.60], [0.86, 0.69], [0.93, 0.60], [0.86, 0.51]], closed=True, fc=GOLD_LIGHT, ec=INK, lw=0.8)
    ax.add_patch(diamond)
    ax.text(0.86, 0.60, "Target\nrouter", ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK)
    for yy in [0.815, 0.595, 0.375]:
        arrow(ax, (0.20, yy), (0.28, 0.67), BLUE if yy > 0.5 else GOLD, 1.0)
    arrow(ax, (0.46, 0.67), (0.52, 0.76), BLUE, 1.25)
    arrow(ax, (0.46, 0.67), (0.52, 0.44), TEAL, 1.25)
    arrow(ax, (0.72, 0.76), (0.79, 0.63), BLUE, 1.25)
    arrow(ax, (0.72, 0.44), (0.79, 0.57), TEAL, 1.25)
    labels = [("FAA", 0.91), ("CAF", 0.80), ("TP", 0.69), ("WE", 0.45), ("CHL", 0.34)]
    for text_, yy in labels:
        fc = BLUE_LIGHT if text_ in {"FAA", "CAF", "TP"} else TEAL_LIGHT
        rounded_box(ax, (0.94, yy - 0.035), 0.055, 0.07, text_, fc, fontsize=5.7, weight="bold")
        arrow(ax, (0.91, 0.60), (0.94, yy), BLUE if yy > 0.6 else TEAL, 0.75)
    ax.text(0.75, 0.15, "TP prediction", ha="center", va="center", fontsize=5.8, color=BLUE)
    ax.text(0.75, 0.08, "FAA prediction", ha="center", va="center", fontsize=5.8, color=BLUE)
    arrow(ax, (0.82, 0.15), (0.91, 0.115), VIOLET, 1.0)
    arrow(ax, (0.82, 0.08), (0.91, 0.115), VIOLET, 1.0)
    rounded_box(ax, (0.91, 0.075), 0.08, 0.08, "P/A\nratio", VIOLET_LIGHT, fontsize=5.8, weight="bold")

    ax = fig.add_subplot(gs[0, 3:])
    vals = ab[["image_only_CCF_Net", "spectra_only_CCF_Net", "current_unified_CCF_iCCF_Net"]].to_numpy(float)
    cmap = LinearSegmentedColormap.from_list("ab", ["#F3F5F5", "#B9DCCF", "#3D9566"])
    im = add_value_heatmap(ax, vals, SHORT_TARGETS, ["Image", "Spectra", "Unified"], 0, 0.9, cmap, fmt=".2f")
    ax.set_title("Modality ablation", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "b")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("$R_p$", rotation=0, labelpad=7)

    ax = fig.add_subplot(gs[1, 3:])
    h = math.sqrt(3) / 2
    triangle = np.array([[0, 0], [1, 0], [0.5, h], [0, 0]])
    ax.plot(triangle[:, 0], triangle[:, 1], color=INK, lw=0.9)
    ax.text(-0.02, -0.04, "Image", ha="right", va="top", fontsize=6.1)
    ax.text(1.02, -0.04, "Spectra", ha="left", va="top", fontsize=6.1)
    ax.text(0.5, h + 0.045, "Cross-attention", ha="center", va="bottom", fontsize=6.1)
    colors = [BLUE, GOLD, TEAL, VIOLET, RED]
    for color, t, label in zip(colors, gates.index, ["FAA", "CAF", "WE", "CHL", "TP"]):
        row = gates.loc[t]
        x = float(row["spectral_bypass"] + 0.5 * row["cross_attention_fusion"])
        y = float(h * row["cross_attention_fusion"])
        ax.scatter(x, y, s=36, color=color, edgecolor="white", lw=0.6, zorder=3)
        ax.text(x + 0.025, y + 0.018, label, fontsize=5.7, color=color, fontweight="bold")
    ax.set_xlim(-0.10, 1.10)
    ax.set_ylim(-0.08, 0.98)
    ax.axis("off")
    ax.set_title("Mean iCCF expert gates", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "c")

    ax = fig.add_subplot(gs[2, :2])
    gains = ab["delta_current_vs_best_single"].to_numpy(float)
    bar_colors = [GREEN if v >= 0 else RED for v in gains]
    ax.bar(np.arange(6), gains, color=bar_colors, edgecolor=INK, lw=0.45)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(np.arange(6), SHORT_TARGETS)
    ax.set_ylabel(r"$\Delta R_p$")
    ax.set_title("Gain over best single modality", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "d")
    clean(ax, "y")

    ax = fig.add_subplot(gs[2, 2:4])
    before = comp["unified_before_calibration"].to_numpy(float)
    after = comp["unified_CCF_iCCF_Net"].to_numpy(float)
    diff = after - before
    ax.bar(np.arange(6), diff, color=[GREEN if x >= 0 else RED for x in diff], edgecolor=INK, lw=0.45)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(np.arange(6), SHORT_TARGETS)
    ax.set_ylabel(r"Calibration $\Delta R_p$")
    ax.set_title("Post-routing calibration effect", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "e")
    clean(ax, "y")

    ax = fig.add_subplot(gs[2, 4])
    ax.axis("off")
    panel_label(ax, "f")
    ax.set_title("Ratio constraint", loc="left", fontweight="bold", color=INK)
    rounded_box(ax, (0.10, 0.64), 0.80, 0.18, "Tea polyphenols", BLUE_LIGHT, fontsize=6.2)
    rounded_box(ax, (0.10, 0.30), 0.80, 0.18, "Free amino acids", BLUE_LIGHT, fontsize=6.2)
    ax.text(0.50, 0.55, "\u00f7", fontsize=15, ha="center", va="center", color=VIOLET, fontweight="bold")
    arrow(ax, (0.50, 0.29), (0.50, 0.16), VIOLET, 1.1)
    rounded_box(ax, (0.12, 0.01), 0.76, 0.14, "P/A ratio\n$R_p$ = 0.875", VIOLET_LIGHT, fontsize=6.0, weight="bold")
    fig.text(0.5, 0.018, "Gate values are current saved target means; sample-level gate clouds require a new inference export.",
             ha="center", va="bottom", fontsize=5.8, color=GREY)
    save_figure(fig, "Figure4_CCF-iCCF_routing_mechanism_reference_600dpi")


def derive_oof(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    fold_rows = []
    for t in TARGETS[:-1]:
        d = oof[oof.target == t]
        rows.append((t, rp(d.measured.to_numpy(float), d.predicted.to_numpy(float))))
        for exp, z in d.groupby("experiment"):
            fold_rows.append((t, int(exp), rp(z.measured.to_numpy(float), z.predicted.to_numpy(float))))
    fa = oof[oof.target == "free_amino_acids"][["sample_id", "experiment", "measured", "predicted"]].rename(
        columns={"measured": "fa_m", "predicted": "fa_p"}
    )
    tp = oof[oof.target == "tea_polyphenols"][["sample_id", "experiment", "measured", "predicted"]].rename(
        columns={"measured": "tp_m", "predicted": "tp_p"}
    )
    ratio = fa.merge(tp, on=["sample_id", "experiment"], how="inner")
    ratio["measured"] = ratio.tp_m / ratio.fa_m
    ratio["predicted"] = ratio.tp_p / ratio.fa_p
    rows.append(("phenol_amino_ratio", rp(ratio.measured.to_numpy(float), ratio.predicted.to_numpy(float))))
    for exp, z in ratio.groupby("experiment"):
        fold_rows.append(("phenol_amino_ratio", int(exp), rp(z.measured.to_numpy(float), z.predicted.to_numpy(float))))
    return pd.DataFrame(rows, columns=["target", "OOF_Rp"]), pd.DataFrame(fold_rows, columns=["target", "experiment", "fold_Rp"])


def figure5() -> None:
    summary = pd.read_csv(RESULT / "summary_metrics.csv").set_index("target").loc[TARGETS]
    oof = pd.read_csv(RESULT / "oof_predictions.csv")
    oof_summary, folds = derive_oof(oof)
    oof_summary = oof_summary.set_index("target").loc[TARGETS]
    fold_matrix = folds.pivot(index="target", columns="experiment", values="fold_Rp").loc[TARGETS, [1, 2, 3, 4]].to_numpy(float)
    offsets = pd.read_csv(RESULT / "batch_calibration_offsets.csv")
    off_matrix = offsets.pivot(index="target", columns="experiment", values="applied_offset").loc[TARGETS[:-1], [1, 2, 3, 4]].to_numpy(float)

    fig = plt.figure(figsize=(7.2, 7.15))
    gs = fig.add_gridspec(3, 4, left=0.10, right=0.97, bottom=0.07, top=0.89, hspace=0.58, wspace=0.62,
                          height_ratios=[1.15, 1.05, 1.0])
    title_block(fig, "Figure 5 | Cross-experiment generalization and overfitting audit",
                "Held-out repeated-3 performance is contrasted with leave-one-experiment-out evidence",
                "GENERALIZATION AUDIT")

    ax = fig.add_subplot(gs[:2, :2])
    test = summary["Rp"].to_numpy(float)
    internal = oof_summary["OOF_Rp"].to_numpy(float)
    y = np.arange(6)[::-1]
    for yi, oo, te in zip(y, internal, test):
        ax.plot([oo, te], [yi, yi], color="#AAB7BC", lw=2)
        ax.scatter(oo, yi, color=VIOLET, s=30, zorder=3, label="Internal OOF" if yi == y[0] else None)
        ax.scatter(te, yi, color=TEAL, s=34, zorder=3, label="Repeated-3 test" if yi == y[0] else None)
        ax.text(te + 0.025, yi, f"{te:.2f}", va="center", fontsize=5.8, color=TEAL)
    ax.axvline(0, color=GREY, ls="--", lw=0.8)
    ax.set_yticks(y, TARGET_LABELS)
    ax.set_xlim(-0.45, 1.02)
    ax.set_xlabel("Pearson correlation ($R_p$)")
    ax.set_title("Exploratory test vs internal OOF", loc="left", fontweight="bold", color=INK)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, borderaxespad=0.0, columnspacing=0.9)
    panel_label(ax, "a")
    clean(ax, "x")

    ax = fig.add_subplot(gs[0, 2:])
    cmap = LinearSegmentedColormap.from_list("fold", [RED, "#F7F7F7", TEAL])
    im = add_value_heatmap(ax, fold_matrix, SHORT_TARGETS, ["Exp 1", "Exp 2", "Exp 3", "Exp 4"], -1, 1, cmap, fmt=".2f")
    ax.set_title("Leave-one-experiment-out fold $R_p$", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "b")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_ticks([-1, 0, 1])

    ax = fig.add_subplot(gs[1, 2:])
    colors = [BLUE, TEAL, VIOLET, GOLD]
    for exp, color in zip([1, 2, 3, 4], colors):
        hist = pd.read_csv(RESULT / f"training_history_exp{exp}.csv")
        ax.plot(hist.epoch, hist.train_loss, color=color, lw=1.0, alpha=0.55)
        ax.plot(hist.epoch, hist.validation_loss, color=color, lw=1.4, label=f"Exp {exp} val")
        best = hist.loc[hist.validation_loss.idxmin()]
        ax.scatter(best.epoch, best.validation_loss, color=color, s=18, edgecolor="white", lw=0.5, zorder=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and validation trajectories", loc="left", fontweight="bold", color=INK)
    ax.legend(ncol=2, loc="upper right")
    panel_label(ax, "c")
    clean(ax, "both")

    ax = fig.add_subplot(gs[2, :2])
    gap = test - internal
    ax.bar(np.arange(6), gap, color=[RED if g > 0.35 else GOLD for g in gap], edgecolor=INK, lw=0.45)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(np.arange(6), SHORT_TARGETS)
    ax.set_ylabel("Test $R_p$ - OOF $R_p$")
    ax.set_title("Generalization gap", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "d")
    clean(ax, "y")

    ax = fig.add_subplot(gs[2, 2])
    neg = np.sum(fold_matrix < 0, axis=1)
    ax.barh(np.arange(6)[::-1], neg, color=[RED if n >= 2 else GOLD if n == 1 else TEAL for n in neg], edgecolor=INK, lw=0.45)
    ax.set_yticks(np.arange(6)[::-1], SHORT_TARGETS)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlim(0, 4.2)
    ax.set_xlabel("Negative folds")
    ax.set_title("Failure count", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "e")
    clean(ax, "x")

    ax = fig.add_subplot(gs[2, 3])
    vmax = np.nanmax(np.abs(off_matrix))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im = ax.imshow(off_matrix, cmap=LinearSegmentedColormap.from_list("off", [BLUE, "#F7F7F7", RED]), norm=norm, aspect="auto")
    ax.set_xticks(range(4), ["1", "2", "3", "4"])
    ax.set_yticks(range(5), SHORT_TARGETS[:-1])
    ax.tick_params(length=0)
    ax.set_xlabel("Experiment")
    ax.set_title("Applied offsets", loc="left", fontweight="bold", color=INK)
    for i in range(5):
        for j in range(4):
            ax.text(j, i, f"{off_matrix[i,j]:+.2f}", ha="center", va="center", fontsize=4.8,
                    color="white" if abs(off_matrix[i,j]) > vmax * 0.55 else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_label(ax, "f")
    fig.text(0.5, 0.018, "The P/A OOF value is derived only from paired OOF predictions of tea polyphenols and free amino acids.",
             ha="center", va="bottom", fontsize=5.8, color=GREY)
    save_figure(fig, "Figure5_CCF-iCCF_generalization_audit_reference_600dpi")


def read_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = pd.read_excel(path)
    wave_cols = [c for c in d.columns if str(c).startswith("波长")]
    refl_cols = [c for c in d.columns if str(c).startswith("反射率")]
    waves = pd.to_numeric(d[wave_cols[0]], errors="coerce").to_numpy(float)
    reps = np.vstack([pd.to_numeric(d[c], errors="coerce").to_numpy(float) for c in refl_cols])
    mask = np.isfinite(waves) & np.all(np.isfinite(reps), axis=0) & (waves >= 400) & (waves <= 1000)
    return waves[mask], reps[:, mask].mean(0), reps[:, mask].std(0)


def overlay_layout_heatmap(rgb: np.ndarray, center: tuple[float, float], color: tuple[float, float, float]) -> np.ndarray:
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = center[0] * w, center[1] * h
    sigma_x, sigma_y = 0.20 * w, 0.18 * h
    mask = np.exp(-(((xx - cx) / sigma_x) ** 2 + ((yy - cy) / sigma_y) ** 2) / 2)
    out = rgb.astype(float) / 255.0
    overlay = np.zeros_like(out)
    overlay[..., 0], overlay[..., 1], overlay[..., 2] = color
    alpha = 0.54 * mask[..., None]
    out = out * (1 - alpha) + overlay * alpha
    return np.clip(out, 0, 1)


def figure6() -> None:
    image_path = ROOT / "数据" / "teaimage" / "0829experiment" / "3-1-3.bmp"
    spectrum_path = ROOT / "数据" / "光谱" / "2025.08.29" / "3-AS-3.xlsx"
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize((560, 560))
    rgb = np.asarray(img)
    wave, refl, refl_sd = read_spectrum(spectrum_path)
    pred = pd.read_csv(RESULT / "predictions.csv")
    pred["zerr"] = pred.groupby("target", group_keys=False).apply(
        lambda z: (z.predicted - z.measured).abs() / max(z.measured.std(), 1e-9), include_groups=False
    ).reset_index(level=0, drop=True)
    cases = pd.concat([
        pred.nsmallest(1, "zerr"),
        pred.sort_values(["predictive_std", "zerr"], ascending=[False, True]).head(1),
        pred.nlargest(1, "zerr"),
    ]).drop_duplicates("sample_id").head(3)
    gates = pd.read_csv(ROUTER / "iCCF原始输入模型" / "mean_expert_gates.csv").set_index("target")

    fig = plt.figure(figsize=(7.2, 7.1))
    outer = fig.add_gridspec(3, 6, left=0.055, right=0.97, bottom=0.07, top=0.89, hspace=0.52, wspace=0.48,
                             height_ratios=[1.2, 1.0, 1.0])
    title_block(fig, "Figure 6 | Multimodal explanation atlas and diagnostic cases",
                "Layout reference only: attribution overlays and cross-attention must be replaced by model-derived exports",
                "EXPLAINABILITY BLUEPRINT")

    ax = fig.add_subplot(outer[0, :2])
    ax.imshow(rgb)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("Representative RGB input", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "a")
    ax.text(0.03, 0.04, "raw image context", transform=ax.transAxes, color="white", fontsize=6,
            bbox=dict(boxstyle="round,pad=0.25", fc=INK, ec="none", alpha=0.82))

    sg = outer[0, 2:].subgridspec(1, 3, wspace=0.06)
    centers = [(0.35, 0.45), (0.62, 0.36), (0.53, 0.68)]
    colors = [(0.85, 0.31, 0.25), (0.11, 0.68, 0.72), (0.80, 0.62, 0.20)]
    labels = ["FAA", "Chlorophyll", "Tea polyphenols"]
    for i in range(3):
        axh = fig.add_subplot(sg[0, i])
        axh.imshow(overlay_layout_heatmap(rgb, centers[i], colors[i]))
        axh.set_xticks([]); axh.set_yticks([])
        for s in axh.spines.values(): s.set_visible(False)
        axh.set_title(labels[i], fontsize=6.2, color=INK, pad=2)
        if i == 0:
            panel_label(axh, "b")
    fig.text(0.665, 0.685, "PROPOSED GRAD-CAM PLATE \u00b7 REPLACE WITH COMPUTED MAPS", ha="center", va="center",
             fontsize=5.2, color=RED, fontweight="bold")

    ax = fig.add_subplot(outer[1, :3])
    ax.plot(wave, refl, color=BLUE, lw=1.3)
    ax.fill_between(wave, refl - refl_sd, refl + refl_sd, color=BLUE_LIGHT, alpha=0.85, lw=0)
    for lo, hi, col in [(520, 565, GOLD_LIGHT), (660, 710, TEAL_LIGHT), (900, 965, VIOLET_LIGHT)]:
        ax.axvspan(lo, hi, color=col, alpha=0.72, lw=0)
    ax.set_xlim(400, 1000)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance (%)")
    ax.set_title("Spectrum with attribution-band placeholders", loc="left", fontweight="bold", color=INK)
    ax.text(0.99, 0.04, "replace bands with integrated gradients", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.4, color=RED)
    panel_label(ax, "c")
    clean(ax, "both")

    ax = fig.add_subplot(outer[1, 3:])
    xx = np.linspace(0, 1, 24)
    yy = np.linspace(0, 1, 10)
    X, Y = np.meshgrid(xx, yy)
    attn = np.exp(-((X - 0.32) ** 2 / 0.025 + (Y - 0.35) ** 2 / 0.07)) + 0.8 * np.exp(-((X - 0.74) ** 2 / 0.02 + (Y - 0.72) ** 2 / 0.05))
    ax.imshow(attn, aspect="auto", cmap=LinearSegmentedColormap.from_list("attn", ["#F1F4F5", "#B8DCD2", "#286E76"]), origin="lower")
    ax.set_xticks([0, 6, 12, 18, 23], ["400", "550", "700", "850", "1000"])
    ax.set_yticks([0, 3, 6, 9], ["P1", "P4", "P7", "P10"])
    ax.set_xlabel("Spectral wavelength (nm)")
    ax.set_ylabel("Image patch")
    ax.set_title("Cross-attention matrix", loc="left", fontweight="bold", color=INK)
    ax.text(0.98, 0.03, "illustrative layout", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5,
            color="white", fontweight="bold")
    panel_label(ax, "d")

    ax = fig.add_subplot(outer[2, :3])
    gate_targets = ["free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols"]
    x = np.arange(5)
    bottom = np.zeros(5)
    specs = [("image_bypass", "Image", BLUE_LIGHT), ("spectral_bypass", "Spectra", TEAL), ("cross_attention_fusion", "Fusion", VIOLET)]
    for col, label, color in specs:
        vals = gates.loc[gate_targets, col].to_numpy(float)
        ax.bar(x, vals, bottom=bottom, color=color, edgecolor="white", lw=0.5, label=label)
        bottom += vals
    ax.set_xticks(x, ["FAA", "CAF", "WE", "CHL", "TP"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean gate weight")
    ax.set_title("Target-wise expert allocation", loc="left", fontweight="bold", color=INK)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    panel_label(ax, "e")
    clean(ax, "y")

    ax = fig.add_subplot(outer[2, 3:])
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("Confidence-aware diagnostic cases", loc="left", fontweight="bold", color=INK)
    panel_label(ax, "f")
    case_titles = ["Accurate + confident", "Accurate + uncertain", "Large error"]
    for i, (_, row) in enumerate(cases.iterrows()):
        y0 = 0.70 - i * 0.31
        fc = TEAL_LIGHT if i == 0 else GOLD_LIGHT if i == 1 else "#F6DEDC"
        rounded_box(ax, (0.02, y0), 0.96, 0.23,
                    f"{case_titles[i]}\n{row.sample_id}  |  {row.target}\nMeasured {row.measured:.3f}  \u2192  Predicted {row.predicted:.3f}  |  \u03c3 {row.predictive_std:.3f}",
                    fc, fontsize=5.8, weight="bold" if i == 2 else "normal")
    fig.text(0.5, 0.018, "Panels b-d are composition placeholders, not model evidence. Replace them with checkpoint-derived attribution arrays before publication.",
             ha="center", va="bottom", fontsize=5.8, color=RED)
    save_figure(fig, "Figure6_CCF-iCCF_explainability_blueprint_600dpi")


if __name__ == "__main__":
    figure3()
    figure4()
    figure5()
    figure6()
    print(f"Saved four reference figures to: {OUT}")
