from __future__ import annotations

from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, PathPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

import make_four_reference_figures as src


OUT = src.OUT / "Alternative_encodings_v3"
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
        "legend.fontsize": 5.4,
        "axes.linewidth": 0.62,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#2F343B"
TEXT = "#263C46"
BASE = "#B8BEC2"
BASE_DARK = "#7E878D"
CCF = "#365F85"
ICCF = "#3F9486"
OURS = "#B4544E"
IMAGE = "#D0A23B"
SPECTRA = "#4F72B2"
FUSION = "#806FA9"
WARNING = "#C95A54"
PALE = "#F2F4F4"
GRID = "#DDE3E5"


def letter(ax, s, x=-0.10, y=1.035, color=INK):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.8,
            fontweight="bold", color=color)


def style(ax, grid=None):
    ax.tick_params(length=2.2, width=0.55, color=BASE_DARK, pad=2)
    ax.spines["left"].set_color("#9AA4A9")
    ax.spines["bottom"].set_color("#9AA4A9")
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def save(fig, stem):
    for ext, kw in [("png", {"dpi": 600}), ("svg", {}), ("pdf", {})]:
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


def ribbon(ax, x0, y0, h0, x1, y1, h1, color, alpha=0.55):
    c = (x1 - x0) * 0.48
    verts = [
        (x0, y0), (x0 + c, y0), (x1 - c, y1), (x1, y1),
        (x1, y1 + h1), (x1 - c, y1 + h1), (x0 + c, y0 + h0), (x0, y0 + h0), (x0, y0),
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), fc=color, ec="none", alpha=alpha))


def bezier(ax, p0, p1, p2, color, lw=1.0, ls="-"):
    path = MplPath([p0, p1, p2], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
    ax.add_patch(PathPatch(path, fill=False, ec=color, lw=lw, ls=ls, alpha=0.85))


def data_bundle():
    comp = pd.read_csv(src.RESULT / "model_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[src.TARGETS]
    ab = pd.read_csv(src.RESULT / "modality_ablation_comparison_rp.csv").query("target != 'mean'").set_index("target").loc[src.TARGETS]
    pred = pd.read_csv(src.RESULT / "predictions.csv")
    baselines = pd.read_csv(src.BASELINES / "predictions.csv")
    return comp, ab, pred, baselines


def figure3():
    comp, ab, pred, baselines = data_bundle()
    fig = plt.figure(figsize=(7.2, 5.55))
    gs = fig.add_gridspec(2, 5, left=0.105, right=0.985, bottom=0.105, top=0.96,
                          wspace=0.68, hspace=0.48, height_ratios=[1.22, 1.0])

    ax = fig.add_subplot(gs[0, :4])
    yy = np.arange(6)[::-1]
    classical_cols = ["PLSR", "SVR_Linear", "KNN", "Bayesian_GPR"]
    classical_markers = ["o", "s", "^", "v"]
    for y, t in zip(yy, src.TARGETS):
        vals = comp.loc[t, classical_cols].to_numpy(float)
        ax.plot([vals.min(), vals.max()], [y, y], color="#D7DBDD", lw=2.1, solid_capstyle="round")
        for v, m in zip(vals, classical_markers):
            ax.scatter(v, y, s=16, marker=m, fc="white", ec=BASE_DARK, lw=0.55, zorder=3)
        ax.scatter(comp.loc[t, "original_CCF_Net"], y, s=25, marker="o", fc="white", ec=CCF, lw=1.0, zorder=4)
        ax.scatter(comp.loc[t, "original_iCCF_Net"], y, s=25, marker="o", fc="white", ec=ICCF, lw=1.0, zorder=4)
        ours = comp.loc[t, "unified_CCF_iCCF_Net"]
        ax.scatter(ours, y, s=34, marker="D", fc=OURS, ec="white", lw=0.45, zorder=5)
        if t == "water_extract":
            ax.text(ours - 0.014, y - 0.16, f"{ours:.3f}", ha="right", va="center", fontsize=5.1, color=OURS, fontweight="bold")
        else:
            ax.text(ours + 0.015, y, f"{ours:.3f}", ha="left", va="center", fontsize=5.1, color=OURS, fontweight="bold")
    ax.set_yticks(yy, src.TARGET_LABELS)
    ax.set_xlim(0.12, 1.02)
    ax.set_xlabel("Pearson correlation ($R_p$)")
    ax.axvline(0.7, color="#CDD2D5", lw=0.6, ls="--")
    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=BASE_DARK, ms=4, label="classical models"),
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=CCF, ms=4, label="CCF"),
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=ICCF, ms=4, label="iCCF"),
        plt.Line2D([], [], marker="D", ls="", mfc=OURS, mec="white", ms=4, label="CCF-iCCF"),
    ]
    ax.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.52, 1.01), columnspacing=0.9)
    letter(ax, "a", x=-0.07)
    style(ax, "x")

    ax = fig.add_subplot(gs[0, 4])
    delta = comp.delta_unified_vs_best_classical.to_numpy(float)
    for y, v in zip(yy, delta):
        color = OURS if v >= 0 else WARNING
        ax.plot([0, v], [y, y], color=color, lw=1.5)
        ax.scatter(v, y, s=20, fc=color, ec="white", lw=0.35)
        ax.text(v + (0.006 if v >= 0 else 0.012), y, f"{v:+.3f}", va="center",
                ha="left", fontsize=4.8, color=color,
                bbox=dict(fc="white", ec="none", pad=0.15, alpha=0.88) if v < 0 else None)
    ax.axvline(0, color=BASE_DARK, ls="--", lw=0.65)
    ax.set_yticks(yy, src.SHORT_TARGETS)
    ax.set_xlim(-0.035, 0.20)
    ax.set_xlabel(r"$\Delta R_p$ vs best baseline")
    letter(ax, "b", x=-0.28)
    style(ax, "x")

    ax = fig.add_subplot(gs[1, :2])
    frames = []
    mapping = [("PLSR", "PLSR"), ("SVR-Linear", "LinSVR"), ("KNN", "KNN"), ("Bayesian-GPR", "Bayes")]
    for raw, lab in mapping:
        d = baselines[baselines.algorithm == raw].copy(); d["method"] = lab
        frames.append(d[["target", "measured", "predicted", "method"]])
    d = pred[["target", "measured", "predicted"]].copy(); d["method"] = "CCF-iCCF"; frames.append(d)
    err = pd.concat(frames, ignore_index=True)
    scales = err.groupby("target").measured.std()
    err["ne"] = err.apply(lambda r: abs(r.predicted-r.measured)/scales.loc[r.target], axis=1)
    colors = {"PLSR": "#C7CBCE", "LinSVR": "#AEB4B8", "KNN": "#929A9F", "Bayes": "#727D82", "CCF-iCCF": OURS}
    for method in ["PLSR", "LinSVR", "KNN", "Bayes", "CCF-iCCF"]:
        values = np.sort(err.loc[err.method == method, "ne"].dropna().to_numpy())
        y = np.arange(1, len(values)+1)/len(values)
        ax.plot(values, y, color=colors[method], lw=1.4 if method == "CCF-iCCF" else 0.75, label=method)
    ax.set_xlim(0, 2.4); ax.set_ylim(0, 1)
    ax.set_xlabel("normalized absolute error"); ax.set_ylabel("empirical cumulative probability")
    ax.legend(ncol=2, loc="lower right", columnspacing=0.7)
    letter(ax, "c", x=-0.13); style(ax)

    ax = fig.add_subplot(gs[1, 2:4])
    summ = pd.read_csv(src.RESULT / "summary_metrics.csv").set_index("target").loc[src.TARGETS]
    nrmse = []
    for t in src.TARGETS:
        d = pred[pred.target == t]
        nrmse.append(np.sqrt(np.mean((d.predicted-d.measured)**2))/d.measured.std())
    fam_colors = [CCF, IMAGE, ICCF, ICCF, CCF, FUSION]
    for x, y, lab, c in zip(summ.Rp, nrmse, src.SHORT_TARGETS, fam_colors):
        ax.scatter(x, y, s=34, fc=c, ec="white", lw=0.5, zorder=3)
        ax.text(x+0.01, y+0.015, lab, fontsize=5.0, color=c, fontweight="bold")
    ax.set_xlim(0.44, 0.93); ax.set_ylim(0.28, max(nrmse)+0.10)
    ax.set_xlabel("$R_p$ (higher is better)"); ax.set_ylabel("normalized RMSE (lower is better)")
    ax.annotate("preferred", xy=(0.91, 0.31), xytext=(0.77, 0.42), fontsize=4.8, color=BASE_DARK,
                arrowprops=dict(arrowstyle="->", lw=0.55, color=BASE_DARK))
    letter(ax, "d", x=-0.13); style(ax, "both")

    ax = fig.add_subplot(gs[1, 4])
    before = comp.unified_before_calibration.to_numpy(float)
    after = comp.unified_CCF_iCCF_Net.to_numpy(float)
    for y, a, b in zip(yy, before, after):
        ax.plot([a, b], [y, y], color="#C5CACD", lw=1.1)
        ax.scatter(a, y, s=13, fc="white", ec=BASE_DARK, lw=0.6)
        ax.scatter(b, y, s=18, fc=OURS, ec="white", lw=0.35)
    ax.set_yticks(yy, src.SHORT_TARGETS); ax.set_xlim(0.35, 0.93)
    ax.set_xlabel("before \u2192 after calibration")
    letter(ax, "e", x=-0.28); style(ax, "x")
    fig.text(0.5, 0.025, "Cold and hot measurements are independent records pooled within each metric.", ha="center", fontsize=5.2, color=BASE_DARK)
    save(fig, "Figure3_alternative_performance_landscape_v3_600dpi")


def figure4():
    comp, ab, pred, _ = data_bundle()
    gates = pd.read_csv(src.ROUTER / "iCCF原始输入模型" / "mean_expert_gates.csv").set_index("target")
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 6, left=0.055, right=0.985, bottom=0.105, top=0.96,
                          wspace=0.66, hspace=0.48, height_ratios=[1.25, 1.0])

    ax = fig.add_subplot(gs[0, :4]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); letter(ax, "a", x=-0.02, y=1.0)
    nodes = {
        "image": (0.03, 0.66, 0.035, 0.20, IMAGE), "spectra": (0.03, 0.38, 0.035, 0.20, SPECTRA),
        "weather": (0.03, 0.16, 0.035, 0.12, "#9A7B45"), "ccf": (0.45, 0.58, 0.045, 0.27, CCF),
        "iccf": (0.45, 0.20, 0.045, 0.27, ICCF),
    }
    for name, (x,y,w,h,c) in nodes.items():
        ax.add_patch(Rectangle((x,y),w,h,fc=c,ec="none")); ax.text(x-0.012,y+h/2,name,ha="right",va="center",fontsize=5.3,color=TEXT)
    ribbon(ax,0.065,0.70,0.08,0.45,0.69,0.08,IMAGE,.55)
    ribbon(ax,0.065,0.45,0.09,0.45,0.59,0.09,SPECTRA,.48)
    ribbon(ax,0.065,0.66,0.06,0.45,0.35,0.06,IMAGE,.42)
    ribbon(ax,0.065,0.38,0.10,0.45,0.22,0.10,SPECTRA,.46)
    ribbon(ax,0.065,0.18,0.07,0.45,0.78,0.045,"#9A7B45",.55)
    target_y = {"FAA":0.78,"CAF":0.65,"TP":0.52,"WE":0.33,"CHL":0.19}
    for lab,y in target_y.items():
        c = CCF if lab in {"FAA","CAF","TP"} else ICCF
        ax.add_patch(Rectangle((0.86,y),0.035,0.08,fc=c,ec="none")); ax.text(0.91,y+0.04,lab,ha="left",va="center",fontsize=5.4,fontweight="bold",color=c)
        source_y = 0.66 if lab in {"FAA","CAF","TP"} else 0.24
        ribbon(ax,0.495,source_y,0.045,0.86,y,0.045,c,.46)
    ax.text(0.22,0.92,"modalities",ha="center",fontsize=5.2,color=BASE_DARK)
    ax.text(0.47,0.92,"target-specialized experts",ha="center",fontsize=5.2,color=BASE_DARK)
    ax.text(0.88,0.92,"outputs",ha="center",fontsize=5.2,color=BASE_DARK)
    ax.text(0.48,0.05,"ribbon width is schematic; quantitative contributions are shown in b-d",ha="center",fontsize=4.8,color=BASE_DARK)

    ax = fig.add_subplot(gs[0, 4:])
    target_order = ["free_amino_acids","caffeine","water_extract","chlorophyll","tea_polyphenols"]
    y = np.arange(5)[::-1]; left=np.zeros(5)
    for col, lab, c in [("image_bypass","image",IMAGE),("spectral_bypass","spectra",SPECTRA),("cross_attention_fusion","fusion",FUSION)]:
        vals=gates.loc[target_order,col].to_numpy(float); ax.barh(y,vals,left=left,color=c,height=.56,edgecolor="white",lw=.4,label=lab);left+=vals
    ax.set_yticks(y,["FAA","CAF","WE","CHL","TP"]);ax.set_xlim(0,1);ax.set_xlabel("mean expert weight")
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1.01),columnspacing=.7)
    letter(ax,"b",x=-.18);style(ax,"x")

    ax=fig.add_subplot(gs[1,:3]); y=np.arange(6)[::-1]
    for yi,t in zip(y,src.TARGETS):
        vals=[ab.loc[t,"image_only_CCF_Net"],ab.loc[t,"spectra_only_CCF_Net"],ab.loc[t,"current_unified_CCF_iCCF_Net"]]
        ax.plot([min(vals),max(vals)],[yi,yi],color="#D1D5D7",lw=1.4)
        ax.scatter(vals[0],yi,s=20,marker="s",fc=IMAGE,ec="white",lw=.35,label="image" if yi==y[0] else None)
        ax.scatter(vals[1],yi,s=20,marker="o",fc=SPECTRA,ec="white",lw=.35,label="spectra" if yi==y[0] else None)
        ax.scatter(vals[2],yi,s=25,marker="D",fc=OURS,ec="white",lw=.35,label="unified" if yi==y[0] else None)
    ax.set_yticks(y,src.TARGET_LABELS);ax.set_xlim(0,0.94);ax.set_xlabel("$R_p$")
    ax.legend(ncol=3,loc="lower right",columnspacing=.7);letter(ax,"c",x=-.14);style(ax,"x")

    ax=fig.add_subplot(gs[1,3:5]);caf=pred[pred.target=="caffeine"].copy()
    caf["base_error"]=(caf.base_predicted-caf.measured).abs();caf["cal_error"]=(caf.predicted-caf.measured).abs()
    for col,lab,c in [("base_error","before",BASE_DARK),("cal_error","after",OURS)]:
        vals=np.sort(caf[col].to_numpy());ecdf=np.arange(1,len(vals)+1)/len(vals);ax.plot(vals,ecdf,color=c,lw=1.25,label=lab)
    ax.set_xlabel("caffeine absolute error");ax.set_ylabel("cumulative probability")
    ax.text(.04,.92,"$R_p$: 0.432 \u2192 0.501",transform=ax.transAxes,ha="left",fontsize=5.1,color=OURS)
    ax.legend(loc="lower right");letter(ax,"d",x=-.18);style(ax)

    ax=fig.add_subplot(gs[1,5]);ax.axis("off");ax.set_xlim(0,1);ax.set_ylim(0,1);letter(ax,"e",x=-.22)
    ax.text(.5,.82,"predicted TP",ha="center",color=CCF,fontsize=5.4)
    ax.plot([.16,.84],[.70,.70],color=INK,lw=.7)
    ax.text(.5,.58,"predicted FAA",ha="center",color=CCF,fontsize=5.4)
    ax.annotate("",xy=(.5,.28),xytext=(.5,.47),arrowprops=dict(arrowstyle="->",lw=.7,color=FUSION))
    ax.add_patch(Circle((.5,.17),.15,fc="#EEEAF5",ec=FUSION,lw=.8));ax.text(.5,.17,"P/A\n0.875",ha="center",va="center",color=FUSION,fontweight="bold")
    fig.text(.5,.025,"Routing topology is shown schematically; all numerical comparisons use pooled independent cold/hot records.",ha="center",fontsize=5.1,color=BASE_DARK)
    save(fig,"Figure4_alternative_expert_routing_v3_600dpi")


def figure5():
    summary=pd.read_csv(src.RESULT/"summary_metrics.csv").set_index("target").loc[src.TARGETS]
    oof=pd.read_csv(src.RESULT/"oof_predictions.csv");osum,folds=src.derive_oof(oof);osum=osum.set_index("target").loc[src.TARGETS]
    fm=folds.pivot(index="target",columns="experiment",values="fold_Rp").loc[src.TARGETS,[1,2,3,4]]
    offsets=pd.read_csv(src.RESULT/"batch_calibration_offsets.csv")
    fig=plt.figure(figsize=(7.2,5.6));gs=fig.add_gridspec(2,5,left=.105,right=.985,bottom=.105,top=.96,wspace=.75,hspace=.48)

    ax=fig.add_subplot(gs[:,:3]);y=np.arange(6)[::-1];jit=np.array([-.12,-.04,.04,.12])
    for yi,t in zip(y,src.TARGETS):
        vals=fm.loc[t].to_numpy(float)
        ax.plot([np.nanmin(vals),np.nanmax(vals)],[yi,yi],color="#D2D6D8",lw=1.4)
        for j,v in enumerate(vals):
            ax.scatter(v,yi+jit[j],s=18,fc=WARNING if v<0 else "#AAB3B7",ec="white",lw=.35,zorder=3)
        oo=osum.loc[t,"OOF_Rp"];te=summary.loc[t,"Rp"]
        ax.scatter(oo,yi,s=32,marker="D",fc=INK,ec="white",lw=.45,zorder=4)
        ax.scatter(te,yi,s=42,marker="o",fc="white",ec=OURS,lw=1.1,zorder=4)
        ax.text(te+.018,yi,f"{te:.2f}",va="center",fontsize=4.9,color=OURS)
    ax.axvline(0,color=BASE_DARK,ls="--",lw=.65);ax.set_yticks(y,src.TARGET_LABELS);ax.set_xlim(-.62,1.03)
    ax.set_xlabel("fold $R_p$ distribution, OOF summary and exploratory repeated-3")
    handles=[plt.Line2D([],[],marker="o",ls="",mfc="#AAB3B7",mec="white",ms=4,label="experiment fold"),plt.Line2D([],[],marker="D",ls="",mfc=INK,mec="white",ms=4,label="OOF"),plt.Line2D([],[],marker="o",ls="",mfc="white",mec=OURS,ms=4,label="repeated-3")]
    ax.legend(handles=handles,ncol=3,loc="lower center",bbox_to_anchor=(.5,1.01),columnspacing=.8);letter(ax,"a",x=-.08);style(ax,"x")

    sg=gs[0,3:].subgridspec(1,3,wspace=.65)
    gap=summary.Rp.to_numpy(float)-osum.OOF_Rp.to_numpy(float);neg=(fm.to_numpy(float)<0).sum(1);spread=fm.max(1).to_numpy()-fm.min(1).to_numpy()
    specs=[(gap,"test-OOF gap",OURS,1.15),(neg,"negative folds",WARNING,4.0),(spread,"fold range",SPECTRA,1.5)]
    for k,(vals,label_,c,xmax) in enumerate(specs):
        ax=fig.add_subplot(sg[0,k]);yy=np.arange(6)[::-1]
        ax.plot(np.zeros(6),yy,"|",color=BASE,lw=.6)
        for yi,v in zip(yy,vals):ax.plot([0,v],[yi,yi],color="#D4D8DA",lw=1.1);ax.scatter(v,yi,s=18,fc=c,ec="white",lw=.35)
        ax.set_yticks(yy,src.SHORT_TARGETS if k==0 else []);ax.set_xlim(0,xmax);ax.set_xlabel(label_)
        if k==0:letter(ax,"b",x=-.42)
        style(ax,"x")

    ax=fig.add_subplot(gs[1,3]);colors=[CCF,ICCF,FUSION,IMAGE]
    for exp,c in zip([1,2,3,4],colors):
        h=pd.read_csv(src.RESULT/f"training_history_exp{exp}.csv");gap_curve=h.validation_loss-h.train_loss
        ax.plot(h.epoch,gap_curve,color=c,lw=1.0,label=f"E{exp}")
    ax.axhline(0,color=BASE_DARK,ls="--",lw=.55);ax.set_xlabel("epoch");ax.set_ylabel("validation - training loss")
    ax.legend(ncol=2,loc="upper right",columnspacing=.6);letter(ax,"c",x=-.28);style(ax,"both")

    ax=fig.add_subplot(gs[1,4]);marks=["o","s","^","D"]
    for exp,m in zip([1,2,3,4],marks):
        d=offsets[offsets.experiment==exp].set_index("target").reindex(src.TARGETS[:-1]);yy=np.arange(5)[::-1]
        ax.scatter(d.applied_offset,yy,s=20,marker=m,fc="white",ec=CCF,lw=.75,label=f"E{exp}")
    ax.axvline(0,color=BASE_DARK,ls="--",lw=.6);ax.set_yticks(np.arange(5)[::-1],src.SHORT_TARGETS[:-1]);ax.set_xlabel("applied offset")
    ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1.01),columnspacing=.5);letter(ax,"d",x=-.34);style(ax,"x")
    fig.text(.5,.025,"P/A OOF is derived only from paired OOF predictions of tea polyphenols and free amino acids.",ha="center",fontsize=5.1,color=BASE_DARK)
    save(fig,"Figure5_alternative_stability_forest_v3_600dpi")


def figure6():
    image_path=src.ROOT/"数据"/"teaimage"/"0829experiment"/"3-1-3.bmp";spectrum_path=src.ROOT/"数据"/"光谱"/"2025.08.29"/"3-AS-3.xlsx"
    im=Image.open(image_path).convert("RGB");w,h=im.size;s=min(w,h);rgb=np.asarray(im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2)).resize((520,520)))
    wave,refl,sd=src.read_spectrum(spectrum_path);gates=pd.read_csv(src.ROUTER/"iCCF原始输入模型"/"mean_expert_gates.csv").set_index("target")
    pred=pd.read_csv(src.RESULT/"predictions.csv");pred["err_norm"]=pred.groupby("target",group_keys=False).apply(lambda z:(z.predicted-z.measured).abs()/max(z.measured.std(),1e-9),include_groups=False).reset_index(level=0,drop=True)
    pred["u_norm"]=pred.groupby("target")["predictive_std"].transform(lambda x:x/max(x.mean(),1e-9))
    cases=pd.concat([pred.nsmallest(1,"err_norm"),pred.nlargest(1,"predictive_std"),pred.nlargest(1,"err_norm")]).drop_duplicates("sample_id").head(3)

    fig=plt.figure(figsize=(7.2,5.8));gs=fig.add_gridspec(3,6,left=.055,right=.985,bottom=.105,top=.96,wspace=.55,hspace=.50,height_ratios=[1.25,.85,.9])
    ax=fig.add_subplot(gs[0,:]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off");letter(ax,"a",x=0,y=.99)
    image_ax = ax.inset_axes([0.02, 0.10, 0.35, 0.78])
    image_ax.imshow(rgb)
    image_ax.set_axis_off()
    xspec=.58+(wave-400)/600*.39;ynorm=.16+(refl-refl.min())/(refl.max()-refl.min())*.66
    ax.plot(xspec,ynorm,color=SPECTRA,lw=1.1);ax.fill_between(xspec,ynorm-.025,ynorm+.025,color="#DCE4F1",lw=0)
    ax.text(.20,.93,"RGB spatial evidence",ha="center",fontsize=5.4,color=IMAGE);ax.text(.78,.93,"spectral evidence (400-1000 nm)",ha="center",fontsize=5.4,color=SPECTRA)
    regions=[(.16,.60,IMAGE),(.25,.38,ICCF),(.30,.72,FUSION)];bands=[(550,.50),(690,.42),(835,.67)]
    for (xi,yi,c),(nm,yc) in zip(regions,bands):
        ax.add_patch(Circle((xi,yi),.025,fill=False,ec=c,lw=.9,ls="--"));xb=.58+(nm-400)/600*.39
        bezier(ax,(xi+.03,yi),(0.48,(yi+yc)/2+.08),(xb,yc),c,.9,"--")
        ax.scatter(xb,yc,s=18,fc="white",ec=c,lw=.8)
    ax.text(.49,.08,"Top-k cross-attention links: layout only; replace with exported tensor",ha="center",fontsize=5.0,color=WARNING)

    ax=fig.add_subplot(gs[1,:3]);colors=[CCF,IMAGE,ICCF,ICCF,CCF];targets=["FAA","CAF","WE","CHL","TP"]
    base_shape=(refl-refl.min())/(refl.max()-refl.min())
    for i,(lab,c) in enumerate(zip(targets,colors)):
        y=i*1.1;ax.plot(wave,y+.55*base_shape,color="#C8CDD0",lw=.55);ax.plot([410,990],[y,y],color=c,lw=.65,ls="--")
        ax.text(402,y,lab,ha="right",va="center",fontsize=5.0,color=c,fontweight="bold")
        ax.text(995,y,"replace with IG",ha="left",va="center",fontsize=4.5,color=BASE_DARK)
    ax.set_xlim(390,1060);ax.set_ylim(-.35,4.9);ax.set_yticks([]);ax.set_xlabel("target-specific spectral attribution tracks")
    for sp in ["left","right","top"]:ax.spines[sp].set_visible(False)
    letter(ax,"b",x=-.04)

    sub=gs[1,3:].subgridspec(1,3,wspace=.05)
    for i,(lab,c,cen) in enumerate(zip(["FAA","CHL","TP"],[CCF,ICCF,CCF],[(.34,.42),(.62,.40),(.53,.68)])):
        a=fig.add_subplot(sub[0,i]);a.imshow(rgb);a.set_xticks([]);a.set_yticks([]);[sp.set_visible(False) for sp in a.spines.values()]
        a.add_patch(Circle((cen[0]*rgb.shape[1],cen[1]*rgb.shape[0]),60,fill=False,ec=c,lw=1.0,ls="--"));a.text(.04,.95,lab,transform=a.transAxes,ha="left",va="top",fontsize=5.0,color=c,bbox=dict(fc="white",ec="none",alpha=.7,pad=1))
        if i==0:letter(a,"c",x=-.08)
    fig.text(.74,.375,"spatial attribution placeholders",ha="center",fontsize=4.8,color=WARNING)

    ax=fig.add_subplot(gs[2,:2]);tg=["free_amino_acids","caffeine","water_extract","chlorophyll","tea_polyphenols"];x=np.arange(5);bottom=np.zeros(5)
    for col,lab,c in [("image_bypass","image",IMAGE),("spectral_bypass","spectra",SPECTRA),("cross_attention_fusion","fusion",FUSION)]:
        vals=gates.loc[tg,col].to_numpy(float);ax.bar(x,vals,bottom=bottom,color=c,edgecolor="white",lw=.4,label=lab);bottom+=vals
    ax.set_xticks(x,targets);ax.set_ylim(0,1);ax.set_ylabel("mean gate weight");ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1.01),columnspacing=.6)
    letter(ax,"d",x=-.12);style(ax,"y")

    ax=fig.add_subplot(gs[2,2:4]);fam={"free_amino_acids":CCF,"caffeine":IMAGE,"water_extract":ICCF,"chlorophyll":ICCF,"tea_polyphenols":CCF,"phenol_amino_ratio":FUSION}
    for t,d in pred.groupby("target"):
        ax.scatter(d.u_norm,d.err_norm,s=9,fc=fam[t],ec="none",alpha=.45,label=src.SHORT_TARGETS[src.TARGETS.index(t)])
    bins=pd.qcut(pred.u_norm.rank(method="first"),4,labels=False);trend=pred.assign(bin=bins).groupby("bin").agg(x=("u_norm","median"),y=("err_norm","median"))
    ax.plot(trend.x,trend.y,color=INK,lw=1.1,marker="o",ms=2.6)
    ax.set_xlabel("normalized predictive uncertainty");ax.set_ylabel("normalized absolute error");letter(ax,"e",x=-.14);style(ax,"both")

    ax=fig.add_subplot(gs[2,4:]);ax.axis("off");ax.set_xlim(0,1);ax.set_ylim(0,1);letter(ax,"f",x=-.08)
    labs=["accurate / confident","accurate / uncertain","large error"];cols=[ICCF,IMAGE,WARNING]
    for i,((_,r),lab,c) in enumerate(zip(cases.iterrows(),labs,cols)):
        y=.80-i*.34;ax.plot([.02,.11],[y,y],color=c,lw=2.4);ax.text(.15,y+.05,lab,ha="left",fontsize=5.0,fontweight="bold",color=c)
        ax.text(.15,y-.04,f"{r.sample_id} | {src.SHORT_TARGETS[src.TARGETS.index(r.target)]} | y {r.measured:.3f} | \u0177 {r.predicted:.3f} | \u03c3 {r.predictive_std:.3f}",ha="left",fontsize=4.6,color=TEXT)
    fig.text(.5,.025,"Dashed links, attribution tracks and spatial regions are composition placeholders, not model evidence.",ha="center",fontsize=5.1,color=WARNING)
    save(fig,"Figure6_alternative_linked_explanation_v3_600dpi")


if __name__ == "__main__":
    figure3();figure4();figure5();figure6();print(OUT)
