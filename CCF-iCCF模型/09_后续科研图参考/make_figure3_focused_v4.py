from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_four_reference_figures as src


OUT = src.ROOT / "绘图" / "CCF-iCCF_Figure3_single_optimization"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.4,
        "axes.titlesize": 6.8,
        "axes.labelsize": 6.3,
        "xtick.labelsize": 5.7,
        "ytick.labelsize": 5.7,
        "legend.fontsize": 5.3,
        "axes.linewidth": 0.62,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#30343A"
TEXT = "#263C46"
NEUTRAL = "#B9BFC2"
NEUTRAL_DARK = "#7D878C"
CCF = "#3C6386"
ICCF = "#3F9486"
OURS = "#B6534C"
WARNING = "#C55B55"
GRID = "#DDE3E5"
CCF_BAND = "#F2F5F7"
ICCF_BAND = "#F0F7F5"
RATIO_BAND = "#F5F2F8"

TARGET_ORDER = [
    "free_amino_acids",
    "caffeine",
    "tea_polyphenols",
    "water_extract",
    "chlorophyll",
    "phenol_amino_ratio",
]
TARGET_SHORT = ["FAA", "CAF", "TP", "WE", "CHL", "P/A"]
TARGET_LONG = ["Free amino\nacids", "Caffeine", "Tea\npolyphenols", "Water\nextract", "Chlorophyll", "Phenol/amino-\nacid ratio"]

METHODS = [
    ("PLSR", "PLSR"),
    ("Linear SVR", "SVR_Linear"),
    ("KNN", "KNN"),
    ("Bayesian GPR", "Bayesian_GPR"),
    ("CCF", "original_CCF_Net"),
    ("iCCF", "original_iCCF_Net"),
    ("CCF-iCCF", "unified_CCF_iCCF_Net"),
]


def panel_letter(ax, label, x=-0.10, y=1.035):
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.8,
            fontweight="bold", color=INK)


def style_axis(ax, grid=None):
    ax.tick_params(length=2.2, width=0.55, color=NEUTRAL_DARK, pad=2)
    ax.spines["left"].set_color("#9AA4A9")
    ax.spines["bottom"].set_color("#9AA4A9")
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def save(fig):
    stem = OUT / "Figure3_rank_error_dominance_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def wilson_interval(wins: int, n: int, z: float = 1.959963984540054):
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def build_data():
    comp = pd.read_csv(src.RESULT / "model_comparison_rp.csv").query("target != 'mean'").set_index("target")
    unified = pd.read_csv(src.RESULT / "predictions.csv")
    classical = pd.read_csv(src.BASELINES / "predictions.csv")
    rank_cols = [col for _, col in METHODS]
    ranks = comp[rank_cols].rank(axis=1, ascending=False, method="min")

    baseline_name_map = {
        "PLSR": "PLSR",
        "SVR-Linear": "Linear SVR",
        "KNN": "KNN",
        "Bayesian-GPR": "Bayesian GPR",
    }
    win_rows = []
    for raw_name, display_name in baseline_name_map.items():
        base = classical[classical.algorithm == raw_name][["sample_id", "experiment", "target", "predicted"]].rename(
            columns={"predicted": "baseline_predicted"}
        )
        pair = unified[["sample_id", "experiment", "target", "measured", "predicted"]].merge(
            base, on=["sample_id", "experiment", "target"], how="inner"
        )
        pair["ours_error"] = (pair.predicted - pair.measured).abs()
        pair["baseline_error"] = (pair.baseline_predicted - pair.measured).abs()
        for target, d in pair.groupby("target"):
            wins = int((d.ours_error < d.baseline_error).sum())
            ties = int(np.isclose(d.ours_error, d.baseline_error, rtol=0, atol=1e-12).sum())
            n = len(d)
            # Ties are counted as half a win in the point estimate; Wilson bounds use strict wins.
            point = (wins + 0.5 * ties) / n
            _, low, high = wilson_interval(wins, n)
            win_rows.append((display_name, target, point, low, high, n))
    wins = pd.DataFrame(win_rows, columns=["baseline", "target", "win_rate", "ci_low", "ci_high", "n"])
    return comp, unified, classical, ranks, wins


def draw():
    comp, unified, classical, ranks, wins = build_data()

    fig = plt.figure(figsize=(7.2, 5.45))
    gs = fig.add_gridspec(
        2,
        6,
        left=0.075,
        right=0.985,
        bottom=0.105,
        top=0.955,
        wspace=0.70,
        hspace=0.50,
        height_ratios=[1.18, 1.0],
    )

    # a: target-wise rank trajectories
    ax = fig.add_subplot(gs[0, :4])
    x = np.arange(len(TARGET_ORDER))
    ax.axvspan(-0.45, 2.45, color=CCF_BAND, zorder=0)
    ax.axvspan(2.55, 4.45, color=ICCF_BAND, zorder=0)
    ax.axvspan(4.55, 5.78, color=RATIO_BAND, zorder=0)
    ax.text(1.0, 0.985, "CCF-assigned targets", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.0, color=CCF)
    ax.text(3.5, 0.985, "iCCF-assigned targets", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.0, color=ICCF)
    ax.text(5.0, 0.985, "derived", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.0, color="#7A6896")

    baseline_styles = {
        "PLSR": ("#D2D5D7", "o", "-"),
        "Linear SVR": ("#BEC3C6", "s", "-"),
        "KNN": ("#A9B0B4", "^", "-"),
        "Bayesian GPR": ("#8E989D", "v", "-"),
    }
    for method, col in METHODS:
        y = ranks.loc[TARGET_ORDER, col].to_numpy(float)
        if method in baseline_styles:
            color, marker, linestyle = baseline_styles[method]
            ax.plot(x, y, color=color, lw=0.75, marker=marker, ms=3.0, mfc="white", mec=color,
                    mew=0.55, alpha=0.95, zorder=2)
        elif method == "CCF":
            ax.plot(x, y, color=CCF, lw=1.0, marker="o", ms=3.7, mfc="white", mec=CCF, mew=0.9, zorder=3)
        elif method == "iCCF":
            ax.plot(x, y, color=ICCF, lw=1.0, marker="o", ms=3.7, mfc="white", mec=ICCF, mew=0.9, zorder=3)
        else:
            ax.plot(x, y, color=OURS, lw=1.65, marker="D", ms=4.3, mfc=OURS, mec="white", mew=0.4, zorder=5)
            values = comp.loc[TARGET_ORDER, col].to_numpy(float)
            for xi, yi, value, target in zip(x, y, values, TARGET_ORDER):
                if target != "phenol_amino_ratio":
                    ax.text(xi, yi - 0.24, f"{value:.3f}", ha="center", va="top", fontsize=4.8,
                            color=OURS, fontweight="bold")

    # P/A produces one unique rank per method, enabling clean trajectory-end labels.
    for method, col in METHODS:
        rank = ranks.loc["phenol_amino_ratio", col]
        color = OURS if method == "CCF-iCCF" else CCF if method == "CCF" else ICCF if method == "iCCF" else baseline_styles[method][0]
        label = "CCF-iCCF  0.875" if method == "CCF-iCCF" else method
        ax.text(5.12, rank, label, ha="left", va="center", fontsize=4.7, color=color,
                fontweight="bold" if method == "CCF-iCCF" else "normal")

    ax.set_xlim(-0.45, 5.82)
    ax.set_ylim(7.55, 0.45)
    ax.set_xticks(x, TARGET_SHORT)
    ax.set_yticks(range(1, 8), [f"rank {i}" for i in range(1, 8)])
    ax.set_ylabel("target-wise rank (1 = best)")
    panel_letter(ax, "a", x=-0.075)
    style_axis(ax, "y")

    # b: aggregate ranking and wins
    ax = fig.add_subplot(gs[0, 4:])
    rank_cols = [col for _, col in METHODS]
    mean_rank = ranks[rank_cols].mean(axis=0)
    firsts = (ranks[rank_cols] == 1).sum(axis=0)
    summary = pd.DataFrame(
        {
            "method": [method for method, _ in METHODS],
            "column": rank_cols,
            "mean_rank": [mean_rank[col] for col in rank_cols],
            "wins": [firsts[col] for col in rank_cols],
        }
    ).sort_values("mean_rank")
    yy = np.arange(len(summary))[::-1]
    ax.axvline(1, color="#D0D5D7", lw=0.6, ls="--")
    for yi, row in zip(yy, summary.itertuples()):
        color = OURS if row.method == "CCF-iCCF" else CCF if row.method == "CCF" else ICCF if row.method == "iCCF" else NEUTRAL_DARK
        ax.plot([1, row.mean_rank], [yi, yi], color="#D5D9DB", lw=1.1)
        size = 23 + 12 * row.wins
        ax.scatter(row.mean_rank, yi, s=size, fc=color if row.method == "CCF-iCCF" else "white", ec=color, lw=0.9, zorder=3)
        ax.text(row.mean_rank + 0.13, yi, f"{row.mean_rank:.2f}", va="center", fontsize=4.8, color=color)
        ax.text(7.25, yi, str(int(row.wins)), ha="center", va="center", fontsize=5.0, color=color,
                fontweight="bold" if row.wins > 0 else "normal")
    ax.axvline(7.0, color="#D5D9DB", lw=0.6)
    ax.text(7.25, 1.03, "wins", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.0, color=NEUTRAL_DARK)
    ax.set_yticks(yy, summary.method)
    ax.set_xlim(0.75, 7.55)
    ax.set_xlabel("mean rank (lower is better)")
    panel_letter(ax, "b", x=-0.22)
    style_axis(ax, "x")

    # c: accepted ECDF panel
    ax = fig.add_subplot(gs[1, :3])
    frames = []
    baseline_mapping = [("PLSR", "PLSR"), ("SVR-Linear", "Linear SVR"), ("KNN", "KNN"), ("Bayesian-GPR", "Bayesian GPR")]
    for raw, display in baseline_mapping:
        d = classical[classical.algorithm == raw].copy()
        d["method"] = display
        frames.append(d[["target", "measured", "predicted", "method"]])
    ours = unified[["target", "measured", "predicted"]].copy()
    ours["method"] = "CCF-iCCF"
    frames.append(ours)
    err = pd.concat(frames, ignore_index=True)
    scales = err.groupby("target").measured.std()
    err["normalized_abs_error"] = err.apply(lambda r: abs(r.predicted - r.measured) / scales.loc[r.target], axis=1)
    line_colors = {
        "PLSR": "#D0D4D6",
        "Linear SVR": "#B9BFC2",
        "KNN": "#9FA8AC",
        "Bayesian GPR": "#7E898E",
        "CCF-iCCF": OURS,
    }
    for method in ["PLSR", "Linear SVR", "KNN", "Bayesian GPR", "CCF-iCCF"]:
        values = np.sort(err.loc[err.method == method, "normalized_abs_error"].dropna().to_numpy())
        probability = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, probability, color=line_colors[method], lw=1.55 if method == "CCF-iCCF" else 0.8,
                label=method)
    ax.set_xlim(0, 2.35)
    ax.set_ylim(0, 1)
    ax.set_xlabel("normalized absolute error")
    ax.set_ylabel("empirical cumulative probability")
    ax.legend(ncol=2, loc="lower right", columnspacing=0.8)
    ax.text(0.02, 0.96, "n = 384 predictions per method", transform=ax.transAxes, ha="left", va="top", fontsize=4.8, color=NEUTRAL_DARK)
    panel_letter(ax, "c", x=-0.11)
    style_axis(ax)

    # d: sample-level probability that CCF-iCCF has lower absolute error
    panel_area = gs[1, 3:].subgridspec(1, 4, wspace=0.30)
    baseline_order = ["PLSR", "Linear SVR", "KNN", "Bayesian GPR"]
    for i, baseline in enumerate(baseline_order):
        ax = fig.add_subplot(panel_area[0, i])
        d = wins[wins.baseline == baseline].set_index("target").loc[TARGET_ORDER]
        yy = np.arange(len(TARGET_ORDER))[::-1]
        ax.axvline(0.5, color=NEUTRAL_DARK, lw=0.6, ls="--")
        for yi, row in zip(yy, d.itertuples()):
            color = OURS if row.win_rate >= 0.5 else CCF
            ax.plot([row.ci_low, row.ci_high], [yi, yi], color=color, lw=1.0)
            ax.plot([row.ci_low, row.ci_low], [yi - 0.08, yi + 0.08], color=color, lw=0.7)
            ax.plot([row.ci_high, row.ci_high], [yi - 0.08, yi + 0.08], color=color, lw=0.7)
            ax.scatter(row.win_rate, yi, s=18, fc=color, ec="white", lw=0.35, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.55, 5.55)
        ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
        ax.set_yticks(yy, TARGET_SHORT if i == 0 else [])
        ax.set_title(baseline.replace(" ", "\n") if baseline in {"Linear SVR", "Bayesian GPR"} else baseline, pad=4)
        style_axis(ax, "x")
        if i == 0:
            panel_letter(ax, "d", x=-0.55)
    fig.text(0.755, 0.068, "probability that CCF-iCCF has lower absolute error (95% Wilson interval; n = 64 per target)",
             ha="center", va="center", fontsize=5.0, color=TEXT)

    fig.text(0.50, 0.022, "Cold and hot measurements are independent records and are pooled without averaging.",
             ha="center", fontsize=5.1, color=NEUTRAL_DARK)
    save(fig)


if __name__ == "__main__":
    draw()
    print(OUT)
