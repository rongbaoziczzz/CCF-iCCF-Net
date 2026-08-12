from __future__ import annotations

from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

import make_four_reference_figures as src


OUT = src.OUT / "Nature_style_v2"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.2,
        "axes.titlesize": 6.7,
        "axes.labelsize": 6.2,
        "xtick.labelsize": 5.7,
        "ytick.labelsize": 5.7,
        "legend.fontsize": 5.4,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#1D3541"
BLUE = "#346B8C"
BLUE2 = "#82AFC3"
TEAL = "#4DA89B"
TEAL2 = "#B9DED6"
VIOLET = "#7C72A7"
VIOLET2 = "#D9D4E8"
GOLD = "#D2A23F"
RED = "#C45A56"
GREEN = "#3F9868"
GREY = "#7E8C92"
LIGHT = "#EEF2F3"
GRID = "#DDE4E6"


def letter(ax, s: str, x=-0.12, y=1.04, color=INK):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.7,
            fontweight="bold", color=color)


def style_ax(ax, grid=None):
    ax.tick_params(length=2.2, width=0.55, color=GREY, pad=2)
    ax.spines["left"].set_color("#96A3A8")
    ax.spines["bottom"].set_color("#96A3A8")
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def save(fig, name):
    for ext, kw in [("png", {"dpi": 600}), ("svg", {}), ("pdf", {})]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


def heatmap(ax, mat, rows, cols, vmin, vmax, cmap, fmt=".2f", outline_best=False, center=None):
    norm = TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax) if center is not None else None
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0, pad=2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            color = "white" if (center is None and v > vmin + 0.62 * (vmax - vmin)) or (center is not None and abs(v) > 0.55 * max(abs(vmin), abs(vmax))) else INK
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=5.1, color=color,
                    fontweight="bold" if outline_best and i == np.nanargmax(mat[:, j]) else "normal")
            if outline_best and i == np.nanargmax(mat[:, j]):
                ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec=GOLD, lw=0.9))
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def arrow(ax, p1, p2, color=GREY, lw=0.8, rad=0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=6.5, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1.5, shrinkB=1.5))


def tensor(ax, x, y, w, h, color, label, n=3):
    for k in range(n - 1, -1, -1):
        ax.add_patch(Rectangle((x + k * 0.012, y + k * 0.012), w, h, fc=color, ec=INK, lw=0.45, alpha=0.92))
    ax.text(x + w / 2 + 0.012, y + h / 2 + 0.012, label, ha="center", va="center", fontsize=5.3,
            color=INK, fontweight="bold")


def fig3():
    comp = pd.read_csv(src.RESULT / "model_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[src.TARGETS]
    ab = pd.read_csv(src.RESULT / "modality_ablation_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[src.TARGETS]
    pred = pd.read_csv(src.RESULT / "predictions.csv")
    bp = pd.read_csv(src.BASELINES / "predictions.csv")
    methods = [("PLSR", "PLSR"), ("LinSVR", "SVR_Linear"), ("KNN", "KNN"), ("Bayes", "Bayesian_GPR"),
               ("CCF", "original_CCF_Net"), ("iCCF", "original_iCCF_Net"), ("CCF-iCCF", "unified_CCF_iCCF_Net")]
    mat = np.array([[comp.loc[t, col] for t in src.TARGETS] for _, col in methods], float)

    fig = plt.figure(figsize=(7.2, 5.25))
    gs = fig.add_gridspec(2, 5, left=0.09, right=0.985, bottom=0.105, top=0.965, wspace=0.58, hspace=0.48,
                          height_ratios=[1.25, 1.0])

    ax = fig.add_subplot(gs[0, :4])
    cmap = LinearSegmentedColormap.from_list("rp", ["#F4F6F6", "#C8DCE5", BLUE])
    im = heatmap(ax, mat, [x[0] for x in methods], src.SHORT_TARGETS, 0.15, 0.90, cmap, fmt=".3f", outline_best=True)
    letter(ax, "a", x=-0.075)
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.012)
    cb.set_label("$R_p$", rotation=0, labelpad=7)
    cb.ax.tick_params(labelsize=5.2, length=2)

    ax = fig.add_subplot(gs[0, 4])
    vals = comp["delta_unified_vs_best_classical"].to_numpy(float)
    yy = np.arange(6)[::-1]
    ax.axvline(0, color=GREY, ls="--", lw=0.65)
    for y, v in zip(yy, vals):
        c = GREEN if v >= 0 else RED
        ax.plot([0, v], [y, y], color=c, lw=1.5)
        ax.scatter(v, y, color=c, s=18, edgecolor="white", lw=0.35, zorder=3)
        ax.text(v + 0.006, y, f"{v:+.2f}", ha="left", va="center", fontsize=4.9, color=c)
    ax.set_yticks(yy, src.SHORT_TARGETS)
    ax.set_xlim(-0.04, 0.20)
    ax.set_xlabel(r"$\Delta R_p$ vs best baseline")
    letter(ax, "b", x=-0.30)
    style_ax(ax, "x")

    ax = fig.add_subplot(gs[1, :2])
    frames = []
    mapping = [("PLSR", "PLSR"), ("SVR-Linear", "LinSVR"), ("KNN", "KNN"), ("Bayesian-GPR", "Bayes")]
    for raw, label_ in mapping:
        d = bp[bp.algorithm == raw].copy()
        d["method"] = label_
        frames.append(d[["target", "measured", "predicted", "method"]])
    d = pred[["target", "measured", "predicted"]].copy(); d["method"] = "CCF-iCCF"; frames.append(d)
    er = pd.concat(frames, ignore_index=True)
    scales = er.groupby("target")["measured"].std()
    er["ne"] = er.apply(lambda r: abs(r.predicted-r.measured)/scales.loc[r.target], axis=1)
    order = ["PLSR", "LinSVR", "KNN", "Bayes", "CCF-iCCF"]
    arrays = [er.loc[er.method == m, "ne"].dropna().to_numpy() for m in order]
    box = ax.boxplot(arrays, widths=0.58, patch_artist=True, showfliers=False,
                     medianprops={"color": INK, "lw": 0.8}, whiskerprops={"lw": 0.55}, capprops={"lw": 0.55})
    for p, c in zip(box["boxes"], [VIOLET2, "#C9D2E3", "#D7DDE5", "#E0D5E3", TEAL2]):
        p.set_facecolor(c); p.set_edgecolor(INK); p.set_linewidth(0.5)
    ax.set_xticks(range(1, 6), order, rotation=25, ha="right")
    ax.set_ylabel("Normalized absolute error")
    letter(ax, "c", x=-0.14)
    style_ax(ax, "y")

    ax = fig.add_subplot(gs[1, 2:4])
    x = np.arange(3)
    for i, t in enumerate(src.TARGETS):
        y = [ab.loc[t, "image_only_CCF_Net"], ab.loc[t, "spectra_only_CCF_Net"], ab.loc[t, "current_unified_CCF_iCCF_Net"]]
        ax.plot(x, y, marker="o", ms=2.7, lw=0.9, alpha=0.88, label=src.SHORT_TARGETS[i])
    ax.set_xticks(x, ["Image", "Spectra", "Unified"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("$R_p$")
    ax.legend(ncol=3, loc="lower right", columnspacing=0.6, handlelength=1.0)
    letter(ax, "d", x=-0.14)
    style_ax(ax, "y")

    ax = fig.add_subplot(gs[1, 4])
    before = comp["unified_before_calibration"].to_numpy(float)
    after = comp["unified_CCF_iCCF_Net"].to_numpy(float)
    yy = np.arange(6)[::-1]
    for y, u, v in zip(yy, before, after):
        ax.plot([u, v], [y, y], color="#AFB9BD", lw=1.2)
        ax.scatter(u, y, color="#AFB9BD", s=13)
        ax.scatter(v, y, color=TEAL, s=16)
    ax.set_yticks(yy, src.SHORT_TARGETS)
    ax.set_xlim(0.35, 0.93)
    ax.set_xlabel("Before \u2192 after calibration")
    letter(ax, "e", x=-0.30)
    style_ax(ax, "x")
    fig.text(0.50, 0.025, "Cold and hot measurements are independent records pooled within each metric; gold borders mark column maxima.",
             ha="center", fontsize=5.2, color=GREY)
    save(fig, "Figure3_Nature_style_performance_v2_600dpi")


def fig4():
    ab = pd.read_csv(src.RESULT / "modality_ablation_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[src.TARGETS]
    comp = pd.read_csv(src.RESULT / "model_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[src.TARGETS]
    gates = pd.read_csv(src.ROUTER / "iCCF原始输入模型" / "mean_expert_gates.csv").set_index("target")

    fig = plt.figure(figsize=(7.2, 5.35))
    gs = fig.add_gridspec(2, 6, left=0.04, right=0.985, bottom=0.10, top=0.965, wspace=0.68, hspace=0.42,
                          height_ratios=[1.35, 1.0])

    ax = fig.add_subplot(gs[0, :4]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    letter(ax, "a", x=0.0, y=0.99)
    ax.add_patch(Rectangle((0.24, 0.10), 0.31, 0.80, fc="#F5F3F8", ec="none"))
    ax.add_patch(Rectangle((0.57, 0.10), 0.22, 0.80, fc="#F1F6F8", ec="none"))
    ax.text(0.395, 0.94, "shared representation", ha="center", fontsize=5.3, color=VIOLET)
    ax.text(0.68, 0.94, "target specialists", ha="center", fontsize=5.3, color=BLUE)
    tensor(ax, 0.02, 0.71, 0.13, 0.13, "#D8E6EE", "RGB")
    tensor(ax, 0.02, 0.44, 0.13, 0.13, "#DCEFEA", "TCN d=1,2,4")
    tensor(ax, 0.02, 0.17, 0.13, 0.13, "#F3E7C9", "weather")
    tensor(ax, 0.29, 0.59, 0.16, 0.16, "#DDD8EA", "cross-attn")
    for x0 in [0.28, 0.34, 0.40]:
        ax.add_patch(Circle((x0, 0.39), 0.025, fc=VIOLET2, ec=INK, lw=0.45))
    ax.text(0.34, 0.31, "fused tokens", ha="center", fontsize=5.1, color=INK)
    tensor(ax, 0.59, 0.64, 0.15, 0.14, "#D6E5ED", "CCF heads")
    tensor(ax, 0.59, 0.29, 0.15, 0.18, "#D9EEE8", "iCCF MoE")
    for p in [((0.17, 0.78), (0.29, 0.69), BLUE), ((0.17, 0.51), (0.29, 0.65), TEAL), ((0.17, 0.24), (0.59, 0.71), GOLD),
              ((0.45, 0.67), (0.59, 0.71), BLUE), ((0.45, 0.64), (0.59, 0.38), TEAL)]:
        arrow(ax, p[0], p[1], p[2], 0.9)
    target_pos = {"FAA": (0.88, 0.83), "CAF": (0.88, 0.68), "TP": (0.88, 0.53), "WE": (0.88, 0.34), "CHL": (0.88, 0.18)}
    for lab, (x, y) in target_pos.items():
        c = BLUE if lab in {"FAA", "CAF", "TP"} else TEAL
        ax.add_patch(Circle((x, y), 0.045, fc="white", ec=c, lw=0.9))
        ax.text(x, y, lab, ha="center", va="center", fontsize=5.2, fontweight="bold", color=c)
        arrow(ax, (0.75, 0.71 if lab in {"FAA", "CAF", "TP"} else 0.38), (x-0.045, y), c, 0.75,
              rad=0.08 if lab in {"FAA", "WE"} else -0.06 if lab in {"TP", "CHL"} else 0)
    ax.text(0.51, 0.04, "fixed target assignment + soft within-iCCF expert gating", ha="center", fontsize=5.2, color=GREY)

    ax = fig.add_subplot(gs[0, 4:])
    h = math.sqrt(3) / 2
    tri = np.array([[0, 0], [1, 0], [0.5, h], [0, 0]])
    ax.plot(tri[:, 0], tri[:, 1], color=INK, lw=0.65)
    ax.text(-0.02, -0.035, "image", ha="right", va="top"); ax.text(1.02, -0.035, "spectra", ha="left", va="top")
    ax.text(0.5, h+0.03, "cross-attention", ha="center", va="bottom")
    for c, t, lab in zip([BLUE, GOLD, TEAL, VIOLET, RED], gates.index, ["FAA", "CAF", "WE", "CHL", "TP"]):
        r = gates.loc[t]; x = r.spectral_bypass + 0.5*r.cross_attention_fusion; y = h*r.cross_attention_fusion
        ax.scatter(x, y, s=22, color=c, ec="white", lw=0.35, zorder=3); ax.text(x+0.018, y+0.012, lab, color=c, fontsize=4.8)
    ax.set_xlim(-0.12, 1.12); ax.set_ylim(-0.08, 0.98); ax.axis("off"); letter(ax, "b", x=-0.02, y=0.99)

    ax = fig.add_subplot(gs[1, :3])
    vals = ab[["image_only_CCF_Net", "spectra_only_CCF_Net", "current_unified_CCF_iCCF_Net"]].to_numpy(float)
    im = heatmap(ax, vals, src.SHORT_TARGETS, ["image", "spectra", "unified"], 0, 0.9,
                 LinearSegmentedColormap.from_list("abl", ["#F6F7F7", "#B8DCD3", TEAL]), fmt=".2f")
    letter(ax, "c", x=-0.12)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.018); cb.ax.set_title("$R_p$", fontsize=5.0, pad=2); cb.ax.tick_params(labelsize=4.8)

    ax = fig.add_subplot(gs[1, 3])
    gain = ab.delta_current_vs_best_single.to_numpy(float)
    ax.bar(range(6), gain, color=GREEN, edgecolor=INK, lw=0.35)
    ax.set_xticks(range(6), src.SHORT_TARGETS, rotation=45, ha="right")
    ax.set_ylabel(r"$\Delta R_p$")
    ax.text(0.02, 0.98, "vs best single modality", transform=ax.transAxes, ha="left", va="top", fontsize=4.7, color=GREY)
    letter(ax, "d", x=-0.30); style_ax(ax, "y")

    ax = fig.add_subplot(gs[1, 4])
    delta = comp.unified_CCF_iCCF_Net.to_numpy(float)-comp.unified_before_calibration.to_numpy(float)
    ax.bar(range(6), delta, color=[GREEN if x>=0 else RED for x in delta], edgecolor=INK, lw=0.35)
    ax.axhline(0, color=GREY, lw=0.55)
    ax.set_xticks(range(6), src.SHORT_TARGETS, rotation=45, ha="right")
    ax.set_ylabel(r"calibration $\Delta R_p$")
    letter(ax, "e", x=-0.30); style_ax(ax, "y")

    ax = fig.add_subplot(gs[1, 5]); ax.axis("off"); ax.set_xlim(0,1); ax.set_ylim(0,1); letter(ax,"f",x=-0.20)
    ax.text(0.5,0.82,"predicted TP",ha="center",fontsize=5.3,color=BLUE)
    ax.plot([0.17,0.83],[0.73,0.73],color=INK,lw=0.65)
    ax.text(0.5,0.60,"predicted FAA",ha="center",fontsize=5.3,color=BLUE)
    arrow(ax,(0.5,0.50),(0.5,0.34),VIOLET,0.8)
    ax.add_patch(Circle((0.5,0.21),0.18,fc="#F0EDF6",ec=VIOLET,lw=0.7))
    ax.text(0.5,0.21,"P/A\n$R_p$ 0.875",ha="center",va="center",fontsize=5.4,fontweight="bold",color=VIOLET)
    fig.text(0.50,0.025,"Mean gate positions are saved target summaries; no sample-level gate distribution is implied.",ha="center",fontsize=5.2,color=GREY)
    save(fig, "Figure4_Nature_style_routing_v2_600dpi")


def fig5():
    summary = pd.read_csv(src.RESULT / "summary_metrics.csv").set_index("target").loc[src.TARGETS]
    oof = pd.read_csv(src.RESULT / "oof_predictions.csv")
    osum, folds = src.derive_oof(oof); osum = osum.set_index("target").loc[src.TARGETS]
    fm = folds.pivot(index="target", columns="experiment", values="fold_Rp").loc[src.TARGETS,[1,2,3,4]].to_numpy(float)
    offsets = pd.read_csv(src.RESULT / "batch_calibration_offsets.csv")
    om = offsets.pivot(index="target",columns="experiment",values="applied_offset").loc[src.TARGETS[:-1],[1,2,3,4]].to_numpy(float)
    test = summary.Rp.to_numpy(float); internal = osum.OOF_Rp.to_numpy(float)

    fig=plt.figure(figsize=(7.2,5.65))
    gs=fig.add_gridspec(3,5,left=0.10,right=0.985,bottom=0.10,top=0.965,wspace=0.72,hspace=0.58,height_ratios=[1.0,0.95,0.85])
    ax=fig.add_subplot(gs[:2,:2]); yy=np.arange(6)[::-1]
    for y,a,b in zip(yy,internal,test):
        ax.plot([a,b],[y,y],color="#AEB9BD",lw=1.35); ax.scatter(a,y,color=VIOLET,s=20,zorder=3); ax.scatter(b,y,color=TEAL,s=23,zorder=3)
        ax.text(b+0.018,y,f"{b:.2f}",va="center",fontsize=4.9,color=TEAL)
    ax.axvline(0,color=GREY,ls="--",lw=0.65); ax.set_yticks(yy,src.TARGET_LABELS); ax.set_xlim(-0.45,1.02)
    ax.set_xlabel("Pearson correlation ($R_p$)"); letter(ax,"a",x=-0.18); style_ax(ax,"x")
    ax.text(0.03,1.01,"internal OOF",transform=ax.transAxes,color=VIOLET,fontsize=5.1)
    ax.text(0.30,1.01,"exploratory repeated-3",transform=ax.transAxes,color=TEAL,fontsize=5.1)

    ax=fig.add_subplot(gs[0,2:]); im=heatmap(ax,fm,src.SHORT_TARGETS,["Exp 1","Exp 2","Exp 3","Exp 4"],-1,1,
        LinearSegmentedColormap.from_list("fold",[RED,"#F7F7F7",TEAL]),fmt=".2f",center=0)
    letter(ax,"b",x=-0.11); cb=fig.colorbar(im,ax=ax,fraction=0.03,pad=0.015); cb.set_ticks([-1,0,1]); cb.ax.tick_params(labelsize=4.8)

    ax=fig.add_subplot(gs[1,2:]); colors=[BLUE,TEAL,VIOLET,GOLD]
    for exp,c in zip([1,2,3,4],colors):
        h=pd.read_csv(src.RESULT/f"training_history_exp{exp}.csv")
        ax.plot(h.epoch,h.train_loss,color=c,lw=0.55,alpha=0.35)
        ax.plot(h.epoch,h.validation_loss,color=c,lw=0.95,label=f"Exp {exp}")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend(ncol=4,loc="upper center",bbox_to_anchor=(0.5,1.04),columnspacing=0.7)
    letter(ax,"c",x=-0.11); style_ax(ax,"both")

    ax=fig.add_subplot(gs[2,:2]); gap=test-internal
    ax.bar(range(6),gap,color=[RED if g>0.35 else GOLD for g in gap],edgecolor=INK,lw=0.35)
    ax.set_xticks(range(6),src.SHORT_TARGETS); ax.set_ylabel("test - OOF $R_p$"); letter(ax,"d",x=-0.16); style_ax(ax,"y")

    ax=fig.add_subplot(gs[2,2]); neg=(fm<0).sum(1)
    ax.barh(np.arange(6)[::-1],neg,color=[RED if n>=2 else GOLD if n==1 else TEAL for n in neg],edgecolor=INK,lw=0.35)
    ax.set_yticks(np.arange(6)[::-1],src.SHORT_TARGETS); ax.set_xlim(0,4.1); ax.set_xticks([0,1,2,3,4]); ax.set_xlabel("negative folds")
    letter(ax,"e",x=-0.30); style_ax(ax,"x")

    ax=fig.add_subplot(gs[2,3:]); vmax=np.abs(om).max(); norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax)
    ax.imshow(om,aspect="auto",cmap=LinearSegmentedColormap.from_list("off",[BLUE,"#F7F7F7",RED]),norm=norm)
    ax.set_xticks(range(4),["1","2","3","4"]); ax.set_yticks(range(5),src.SHORT_TARGETS[:-1]); ax.tick_params(length=0)
    for i in range(5):
        for j in range(4):
            ax.text(j,i,f"{om[i,j]:+.2f}",ha="center",va="center",fontsize=4.7,color="white" if abs(om[i,j])>0.55*vmax else INK)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel("experiment-specific applied offset"); letter(ax,"f",x=-0.11)
    fig.text(0.50,0.025,"P/A OOF is derived only from paired OOF predictions of tea polyphenols and free amino acids.",ha="center",fontsize=5.2,color=GREY)
    save(fig,"Figure5_Nature_style_generalization_v2_600dpi")


def fig6():
    image_path=src.ROOT/"数据"/"teaimage"/"0829experiment"/"3-1-3.bmp"
    spectrum_path=src.ROOT/"数据"/"光谱"/"2025.08.29"/"3-AS-3.xlsx"
    im=Image.open(image_path).convert("RGB"); w,h=im.size; s=min(w,h)
    rgb=np.asarray(im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2)).resize((520,520)))
    wave,refl,sd=src.read_spectrum(spectrum_path)
    gates=pd.read_csv(src.ROUTER/"iCCF原始输入模型"/"mean_expert_gates.csv").set_index("target")
    pred=pd.read_csv(src.RESULT/"predictions.csv")
    pred["zerr"]=pred.groupby("target",group_keys=False).apply(lambda z:(z.predicted-z.measured).abs()/max(z.measured.std(),1e-9),include_groups=False).reset_index(level=0,drop=True)
    cases=pd.concat([pred.nsmallest(1,"zerr"),pred.nlargest(1,"predictive_std"),pred.nlargest(1,"zerr")]).drop_duplicates("sample_id").head(3)

    fig=plt.figure(figsize=(7.2,5.55))
    gs=fig.add_gridspec(3,6,left=0.055,right=0.985,bottom=0.10,top=0.965,wspace=0.48,hspace=0.48,height_ratios=[1.15,0.95,0.85])
    ax=fig.add_subplot(gs[0,:2]); ax.imshow(rgb); ax.set_xticks([]);ax.set_yticks([]);[sp.set_visible(False) for sp in ax.spines.values()];letter(ax,"a",x=-0.04,y=1.01)
    sub=gs[0,2:].subgridspec(1,3,wspace=0.035)
    centers=[(.35,.45),(.62,.36),(.53,.68)]; cols=[(.85,.31,.25),(.11,.68,.72),(.80,.62,.20)]
    for i,(lab,cen,col) in enumerate(zip(["FAA","chlorophyll","tea polyphenols"],centers,cols)):
        a=fig.add_subplot(sub[0,i]); a.imshow(src.overlay_layout_heatmap(rgb,cen,col));a.set_xticks([]);a.set_yticks([]);[sp.set_visible(False) for sp in a.spines.values()]
        a.text(.03,.96,lab,transform=a.transAxes,ha="left",va="top",fontsize=5.1,color=INK,bbox=dict(fc="white",ec="none",alpha=.75,pad=1.2))
        if i==0: letter(a,"b",x=-0.08,y=1.01)
    fig.text(.68,.655,"layout placeholders - replace with computed Grad-CAM",ha="center",fontsize=5.0,color=RED)

    ax=fig.add_subplot(gs[1,:3]); ax.plot(wave,refl,color=BLUE,lw=0.9);ax.fill_between(wave,refl-sd,refl+sd,color="#DCEAF0",lw=0)
    for lo,hi,c in [(520,565,"#F1E6C8"),(660,710,"#DCEFEA"),(900,965,"#E5E1EF")]:ax.axvspan(lo,hi,color=c,alpha=.75,lw=0)
    ax.set_xlim(400,1000);ax.set_xlabel("wavelength (nm)");ax.set_ylabel("reflectance (%)");letter(ax,"c",x=-0.09);style_ax(ax,"both")
    ax.text(.98,.05,"placeholder bands",transform=ax.transAxes,ha="right",fontsize=4.8,color=RED)

    ax=fig.add_subplot(gs[1,3:]);x=np.linspace(0,1,24);y=np.linspace(0,1,10);X,Y=np.meshgrid(x,y)
    att=np.exp(-((X-.32)**2/.025+(Y-.35)**2/.07))+.8*np.exp(-((X-.74)**2/.02+(Y-.72)**2/.05))
    ax.imshow(att,aspect="auto",origin="lower",cmap=LinearSegmentedColormap.from_list("att",["#F3F5F5","#B8DCD3","#32757D"]))
    ax.set_xticks([0,6,12,18,23],["400","550","700","850","1000"]);ax.set_yticks([0,3,6,9],["P1","P4","P7","P10"])
    ax.set_xlabel("spectral wavelength (nm)");ax.set_ylabel("image patch");letter(ax,"d",x=-0.09)
    ax.text(.98,.04,"illustrative only",transform=ax.transAxes,ha="right",fontsize=4.8,color="white")

    ax=fig.add_subplot(gs[2,:3]); tg=["free_amino_acids","caffeine","water_extract","chlorophyll","tea_polyphenols"];x=np.arange(5);bottom=np.zeros(5)
    for col,lab,c in [("image_bypass","image","#D6E5ED"),("spectral_bypass","spectra",TEAL),("cross_attention_fusion","fusion",VIOLET)]:
        v=gates.loc[tg,col].to_numpy(float);ax.bar(x,v,bottom=bottom,color=c,edgecolor="white",lw=.4,label=lab);bottom+=v
    ax.set_xticks(x,["FAA","CAF","WE","CHL","TP"]);ax.set_ylim(0,1);ax.set_ylabel("mean gate weight");ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,1.04),columnspacing=.7)
    letter(ax,"e",x=-.09);style_ax(ax,"y")

    ax=fig.add_subplot(gs[2,3:]);ax.axis("off");ax.set_xlim(0,1);ax.set_ylim(0,1);letter(ax,"f",x=-.06)
    labels=["accurate / confident","accurate / uncertain","large error"]
    for i,(_,r) in enumerate(cases.iterrows()):
        y=.77-i*.32;c=TEAL if i==0 else GOLD if i==1 else RED
        ax.plot([.02,.10],[y,y],color=c,lw=2.2)
        ax.text(.13,y+.04,labels[i],ha="left",va="center",fontsize=5.1,fontweight="bold",color=c)
        ax.text(.13,y-.04,f"{r.sample_id} | {r.target} | y {r.measured:.3f} | \u0177 {r.predicted:.3f} | \u03c3 {r.predictive_std:.3f}",ha="left",va="center",fontsize=4.8,color=INK)
    fig.text(.50,.025,"Panels b-d are layout placeholders and must be replaced with checkpoint-derived attribution arrays before publication.",ha="center",fontsize=5.1,color=RED)
    save(fig,"Figure6_Nature_style_explainability_v2_600dpi")


if __name__ == "__main__":
    fig3();fig4();fig5();fig6()
    print(OUT)
