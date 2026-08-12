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
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.2,
        "axes.linewidth": 0.62,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#2E353A"
TEXT = "#29404A"
OURS = "#245D78"
IMAGE = "#D29A37"
SPECTRA = "#4B9789"
NEUTRALS = ["#D0D4D6", "#B9BFC2", "#9FA8AC", "#7E898E"]
GRID = "#DDE3E5"

TARGETS = ["free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols", "phenol_amino_ratio"]
TARGET_SHORT = ["FAA", "CAF", "WE", "CHL", "TP", "P/A"]
TARGET_LONG = ["Free amino\nacids", "Caffeine", "Water\nextract", "Chlorophyll", "Tea\npolyphenols", "Phenol/amino-\nacid ratio"]
METHODS = [
    ("PLSR", "PLSR"),
    ("Linear SVR", "SVR_Linear"),
    ("KNN", "KNN"),
    ("Bayesian GPR", "Bayesian_GPR"),
    ("CCF-iCCF", "unified_CCF_iCCF_Net"),
]


def letter(ax, label, x=-0.10, y=1.035):
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.8,
            fontweight="bold", color=INK)


def style(ax, grid=None):
    ax.tick_params(length=2.2, width=0.55, color="#879196", pad=2)
    ax.spines["left"].set_color("#9AA4A9")
    ax.spines["bottom"].set_color("#9AA4A9")
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def save(fig):
    stem = OUT / "Figure3_revised_classical_modality_error_reference_600dpi"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_data():
    comp = pd.read_csv(src.RESULT / "model_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[TARGETS]
    modality = pd.read_csv(src.RESULT / "modality_ablation_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[TARGETS]
    unified = pd.read_csv(src.RESULT / "predictions.csv")
    classical = pd.read_csv(src.BASELINES / "predictions.csv")
    cols = [col for _, col in METHODS]
    ranks = comp[cols].rank(axis=1, ascending=False, method="min")

    baseline_name_map = {
        "PLSR": "PLSR",
        "SVR-Linear": "Linear SVR",
        "KNN": "KNN",
        "Bayesian-GPR": "Bayesian GPR",
    }
    rows = []
    for raw, display in baseline_name_map.items():
        base = classical[classical.algorithm == raw][["sample_id", "experiment", "target", "predicted"]].rename(
            columns={"predicted": "baseline_predicted"}
        )
        pair = unified[["sample_id", "experiment", "target", "measured", "predicted"]].merge(
            base, on=["sample_id", "experiment", "target"], how="inner"
        )
        pair["ours_error"] = (pair.predicted - pair.measured).abs()
        pair["baseline_error"] = (pair.baseline_predicted - pair.measured).abs()
        for target, d in pair.groupby("target"):
            wins = (d.ours_error < d.baseline_error).astype(float)
            ties = np.isclose(d.ours_error, d.baseline_error, rtol=0, atol=1e-12)
            wins[ties] = 0.5
            rows.append((display, target, float(wins.mean()), len(d)))
    win_rates = pd.DataFrame(rows, columns=["baseline", "target", "win_rate", "n"])
    return comp, modality, unified, classical, ranks, win_rates


def draw():
    comp, modality, unified, classical, ranks, win_rates = build_data()

    fig = plt.figure(figsize=(7.2, 5.65))
    gs = fig.add_gridspec(
        2,
        6,
        left=0.075,
        right=0.985,
        bottom=0.105,
        top=0.955,
        hspace=0.50,
        wspace=0.64,
        height_ratios=[1.35, 1.0],
    )

    # a: five-model rank trajectory, excluding CCF and iCCF
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(TARGETS))
    baseline_markers = ["o", "s", "^", "v"]
    for idx, (method, col) in enumerate(METHODS):
        y = ranks.loc[TARGETS, col].to_numpy(float)
        if method == "CCF-iCCF":
            ax.plot(x, y, color=OURS, lw=1.9, marker="D", ms=4.7, mfc=OURS, mec="white", mew=0.45, zorder=5)
            for xi, yi, value, target in zip(x, y, comp.loc[TARGETS, col], TARGETS):
                if target != "phenol_amino_ratio":
                    ax.text(xi, yi - 0.19, f"{value:.3f}", ha="center", va="top", fontsize=4.9,
                            color=OURS, fontweight="bold")
        else:
            color = NEUTRALS[idx]
            ax.plot(x, y, color=color, lw=0.82, marker=baseline_markers[idx], ms=3.2,
                    mfc="white", mec=color, mew=0.6, zorder=2)

    # Endpoint labels are unambiguous because all five methods have unique P/A ranks.
    for idx, (method, col) in enumerate(METHODS):
        rank = ranks.loc["phenol_amino_ratio", col]
        color = OURS if method == "CCF-iCCF" else NEUTRALS[idx]
        label = "CCF-iCCF  0.875" if method == "CCF-iCCF" else method
        ax.text(5.10, rank, label, ha="left", va="center", fontsize=4.8, color=color,
                fontweight="bold" if method == "CCF-iCCF" else "normal")

    ours_col = "unified_CCF_iCCF_Net"
    mean_rank = ranks[ours_col].mean()
    wins = int((ranks[ours_col] == 1).sum())
    ax.text(0.99, 0.975, f"CCF-iCCF: mean rank {mean_rank:.2f}  |  rank 1 in {wins}/6 targets",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.3, color=OURS, fontweight="bold")
    ax.set_xlim(-0.35, 5.75)
    ax.set_ylim(5.45, 0.55)
    ax.set_xticks(x, TARGET_SHORT)
    ax.set_yticks(range(1, 6), [f"rank {i}" for i in range(1, 6)])
    ax.set_ylabel("rank among CCF-iCCF and four classical models")
    letter(ax, "a", x=-0.06)
    style(ax, "y")

    # b: image-only, spectra-only and unified modality ladder
    ax = fig.add_subplot(gs[1, :2])
    yy = np.arange(len(TARGETS))[::-1]
    for yi, target in zip(yy, TARGETS):
        image = modality.loc[target, "image_only_CCF_Net"]
        spectra = modality.loc[target, "spectra_only_CCF_Net"]
        unified_value = modality.loc[target, "current_unified_CCF_iCCF_Net"]
        best_single = max(image, spectra)
        gain = unified_value - best_single
        ax.plot([min(image, spectra, unified_value), max(image, spectra, unified_value)], [yi, yi], color="#D2D7D9", lw=1.4)
        ax.scatter(image, yi, s=22, marker="s", fc=IMAGE, ec="white", lw=0.4, zorder=3)
        ax.scatter(spectra, yi, s=22, marker="o", fc=SPECTRA, ec="white", lw=0.4, zorder=3)
        ax.scatter(unified_value, yi, s=30, marker="D", fc=OURS, ec="white", lw=0.4, zorder=4)
        ax.text(unified_value + 0.035, yi, f"{gain:+.3f}", ha="left", va="center",
                fontsize=4.8, color=OURS, fontweight="bold")
    ax.set_yticks(yy, TARGET_LONG)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("$R_p$   |   labels: unified - best single modality")
    handles = [
        plt.Line2D([], [], marker="s", ls="", mfc=IMAGE, mec="white", ms=4, label="image"),
        plt.Line2D([], [], marker="o", ls="", mfc=SPECTRA, mec="white", ms=4, label="spectra"),
        plt.Line2D([], [], marker="D", ls="", mfc=OURS, mec="white", ms=4, label="CCF-iCCF"),
    ]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=0.7)
    letter(ax, "b", x=-0.15)
    style(ax, "x")

    # c: pooled normalized-error ECDF
    ax = fig.add_subplot(gs[1, 2:4])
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
    err["normalized_abs_error"] = err.apply(lambda r: abs(r.predicted-r.measured) / scales.loc[r.target], axis=1)
    line_colors = {
        "PLSR": NEUTRALS[0], "Linear SVR": NEUTRALS[1], "KNN": NEUTRALS[2],
        "Bayesian GPR": NEUTRALS[3], "CCF-iCCF": OURS,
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
    ax.legend(ncol=2, loc="lower right", columnspacing=0.7)
    ax.text(0.02, 0.96, "n = 384 predictions per method", transform=ax.transAxes, ha="left", va="top", fontsize=4.8, color="#7E898E")
    letter(ax, "c", x=-0.14)
    style(ax)

    # d: simpler across-baseline win-rate range and mean
    ax = fig.add_subplot(gs[1, 4:])
    yy = np.arange(len(TARGETS))[::-1]
    mean_values = []
    for yi, target in zip(yy, TARGETS):
        values = win_rates[win_rates.target == target].win_rate.to_numpy(float)
        mean = values.mean()
        mean_values.append(mean)
        ax.plot([values.min(), values.max()], [yi, yi], color="#CDD2D4", lw=1.5, solid_capstyle="round")
        ax.scatter(values, np.repeat(yi, len(values)), s=17, fc="white", ec="#818B90", lw=0.65, zorder=3)
        ax.scatter(mean, yi, s=29, marker="D", fc=OURS, ec="white", lw=0.4, zorder=4)
        ax.text(mean + 0.035, yi, f"{mean*100:.1f}%", ha="left", va="center", fontsize=4.9,
                color=OURS, fontweight="bold")
    ax.axvline(0.5, color="#818B90", lw=0.65, ls="--")
    ax.set_yticks(yy, TARGET_SHORT)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.set_xlabel("probability CCF-iCCF has lower absolute error")
    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#818B90", ms=4, label="four baselines"),
        plt.Line2D([], [], marker="D", ls="", mfc=OURS, mec="white", ms=4, label="mean"),
    ]
    ax.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=0.8)
    ax.text(0.02, 0.98, "n = 64 per baseline/target\ndescriptive range; no CI",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.4, color="#7E898E")
    letter(ax, "d", x=-0.15)
    style(ax, "x")

    fig.text(0.50, 0.022, "Cold and hot measurements are independent records and are pooled without averaging.",
             ha="center", fontsize=5.1, color="#7E898E")
    save(fig)


if __name__ == "__main__":
    draw()
    print(OUT)
