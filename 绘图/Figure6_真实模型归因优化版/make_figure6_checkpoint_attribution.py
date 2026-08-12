# -*- coding: utf-8 -*-
"""Build Figure 6 from the trained unified CCF-iCCF checkpoints.

The figure uses integrated gradients for image and spectral inputs. Cold- and
hot-dried measurements remain independent test records and are pooled only
when population summaries are calculated.
"""
from __future__ import annotations

import json
import os
import sys
from itertools import combinations
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpecFromSubplotSpec
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT_DIR = HERE / "Figure6_400_1000nm新权重"
MODEL_ROOT = ROOT / "CCF-iCCF模型"
CODE_DIR = MODEL_ROOT / "01_核心代码"
RESULT_DIR = ROOT / "Unified-CCF-iCCF-Net_400_1000nm"
sys.path.insert(0, str(CODE_DIR))

import train_unified_dual_expert as unified  # noqa: E402
import train_ccf_net_pytorch as ccf  # noqa: E402


TARGETS = list(ccf.TARGET_IDS)
TARGET_SHORT = {
    "free_amino_acids": "FAA",
    "caffeine": "CAF",
    "water_extract": "WE",
    "chlorophyll": "CHL",
    "tea_polyphenols": "TP",
}
TARGET_ROUTE = {
    "free_amino_acids": "CCF",
    "caffeine": "CCF + weather",
    "water_extract": "iCCF",
    "chlorophyll": "iCCF",
    "tea_polyphenols": "CCF",
}
TARGET_COLORS = {
    "free_amino_acids": "#2A9D8F",
    "caffeine": "#D97732",
    "water_extract": "#7A6FA8",
    "chlorophyll": "#3A6EA5",
    "tea_polyphenols": "#B05A67",
}
ROUTE_COLORS = {"CCF": "#2A9D8F", "CCF + weather": "#D97732", "iCCF": "#3A6EA5"}
HERO_TARGETS = ["free_amino_acids", "caffeine", "chlorophyll"]
FOLDS = [1, 2, 3, 4]
IG_STEPS_SPECTRUM = 12
IG_STEPS_IMAGE = 24
ATTR_BATCH = 8


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.6,
        "axes.titlesize": 7.2,
        "axes.labelsize": 6.6,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def load_models(device: torch.device) -> list[unified.UnifiedDualExpert]:
    models = []
    for experiment in FOLDS:
        checkpoint = torch.load(
            RESULT_DIR / f"unified_exp{experiment}.pt",
            map_location="cpu",
            weights_only=False,
        )
        model = unified.UnifiedDualExpert()
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        models.append(model)
    return models


def integrated_gradients(
    model: unified.UnifiedDualExpert,
    image: torch.Tensor,
    spectrum: torch.Tensor,
    context: torch.Tensor,
    target_idx: int,
    target_scale: float,
    wrt: str,
    steps: int,
) -> torch.Tensor:
    """Integrated gradients with a zero (training-mean) input baseline."""
    variable = image if wrt == "image" else spectrum
    baseline = torch.zeros_like(variable)
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=variable.device)
    shape = (steps + 1,) + (1,) * variable.ndim
    path = baseline.unsqueeze(0) + alphas.view(shape) * (variable - baseline).unsqueeze(0)
    path = path.flatten(0, 1).requires_grad_(True)
    repeats = steps + 1
    if wrt == "image":
        image_path = path
        spectrum_path = spectrum.repeat(repeats, 1, 1)
    else:
        image_path = image.repeat(repeats, 1, 1, 1)
        spectrum_path = path
    context_path = context.repeat(repeats, 1)
    output, _, _ = model(image_path, spectrum_path, context_path)
    score = (output[:, target_idx] * target_scale).sum()
    gradients = torch.autograd.grad(score, path, retain_graph=False, create_graph=False)[0]
    gradients = gradients.reshape(steps + 1, variable.shape[0], *variable.shape[1:])
    weights = torch.ones(steps + 1, device=variable.device)
    weights[[0, -1]] = 0.5
    average_gradient = (gradients * weights.view(-1, 1, *([1] * (variable.ndim - 1)))).sum(0) / steps
    return (variable - baseline) * average_gradient


def ensemble_spectral_attributions(
    models: list[unified.UnifiedDualExpert],
    data: ccf.PreparedData,
    indices: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Return fold x target x sample x wavelength absolute IG arrays."""
    all_folds = []
    for fold_idx, model in enumerate(models):
        target_arrays = []
        for target_idx, target in enumerate(TARGETS):
            batches = []
            for start in range(0, len(indices), ATTR_BATCH):
                batch_indices = indices[start:start + ATTR_BATCH]
                image = torch.from_numpy(data.images[batch_indices]).to(device)
                spectrum = torch.from_numpy(data.spectra[batch_indices]).to(device)
                context = torch.from_numpy(data.context[batch_indices]).to(device)
                attribution = integrated_gradients(
                    model, image, spectrum, context, target_idx,
                    float(data.target_std[target_idx]), "spectrum", IG_STEPS_SPECTRUM,
                )
                batches.append(attribution.detach().abs().sum(1).cpu().numpy())
                del attribution, image, spectrum, context
            target_arrays.append(np.concatenate(batches, axis=0))
            print(f"spectral IG fold={fold_idx + 1} target={target}", flush=True)
        all_folds.append(np.stack(target_arrays, axis=0))
    return np.stack(all_folds, axis=0).astype(np.float32)


def ensemble_image_attributions(
    models: list[unified.UnifiedDualExpert],
    data: ccf.PreparedData,
    sample_idx: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    result = {}
    image = torch.from_numpy(data.images[[sample_idx]]).to(device)
    spectrum = torch.from_numpy(data.spectra[[sample_idx]]).to(device)
    context = torch.from_numpy(data.context[[sample_idx]]).to(device)
    for target in HERO_TARGETS:
        target_idx = TARGETS.index(target)
        maps = []
        for model in models:
            attribution = integrated_gradients(
                model, image, spectrum, context, target_idx,
                float(data.target_std[target_idx]), "image", IG_STEPS_IMAGE,
            )
            maps.append(attribution.detach().abs().sum(1)[0].cpu().numpy())
        result[target] = np.mean(maps, axis=0).astype(np.float32)
        print(f"image IG target={target}", flush=True)
    return result


def choose_representative_sample(data: ccf.PreparedData, indices: np.ndarray) -> tuple[int, pd.DataFrame]:
    predictions = pd.read_csv(RESULT_DIR / "predictions.csv")
    direct = predictions[predictions["target"].isin(TARGETS)].copy()
    iqr = direct.groupby("target")["measured"].quantile(0.75) - direct.groupby("target")["measured"].quantile(0.25)
    direct["normalized_abs_error"] = (
        (direct["predicted"] - direct["measured"]).abs()
        / direct["target"].map(iqr).replace(0, np.nan)
    )
    per_sample = direct.groupby("sample_id", as_index=False)["normalized_abs_error"].mean()
    cohort_median = float(per_sample["normalized_abs_error"].median())
    selected_id = per_sample.iloc[(per_sample["normalized_abs_error"] - cohort_median).abs().argmin()]["sample_id"]
    sample_idx = int(np.flatnonzero(data.table["sample_id"].astype(str).to_numpy() == str(selected_id))[0])
    selected = direct[direct["sample_id"].astype(str) == str(selected_id)].copy()
    selected["selection_rule"] = "closest sample-level mean normalized absolute error to cohort median"
    selected["cohort_median_normalized_abs_error"] = cohort_median
    selected["sample_mean_normalized_abs_error"] = float(per_sample.loc[per_sample["sample_id"] == selected_id, "normalized_abs_error"].iloc[0])
    return sample_idx, selected


def raw_reflectance(data: ccf.PreparedData, sample_idx: int) -> np.ndarray:
    _, spectra_raw, _ = ccf.load_spectra()
    spectrum_row = int(data.table.iloc[sample_idx]["spectra_row"])
    reflectance = spectra_raw[spectrum_row].astype(float)
    if np.nanmedian(reflectance) <= 2.0:
        reflectance = reflectance * 100.0
    return reflectance


def attribution_stability(fold_attr: np.ndarray) -> np.ndarray:
    """Mean pairwise cosine similarity: target x sample."""
    folds, targets, samples, _ = fold_attr.shape
    normalized = fold_attr / np.linalg.norm(fold_attr, axis=-1, keepdims=True).clip(1e-12)
    similarities = np.empty((targets, samples), dtype=np.float32)
    pairs = list(combinations(range(folds), 2))
    for target_idx in range(targets):
        values = []
        for left, right in pairs:
            values.append(np.sum(normalized[left, target_idx] * normalized[right, target_idx], axis=-1))
        similarities[target_idx] = np.mean(values, axis=0)
    return similarities


def normalized_map(values: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    values = np.maximum(values, 0.0)
    scale = float(np.percentile(values, percentile))
    return np.clip(values / max(scale, 1e-12), 0.0, 1.0)


def add_panel_label(fig: plt.Figure, axes: list[plt.Axes], label: str) -> None:
    boxes = [axis.get_position() for axis in axes]
    x = min(box.x0 for box in boxes) - 0.018
    y = max(box.y1 for box in boxes) + 0.012
    fig.text(x, y, label, fontsize=8.5, fontweight="bold", ha="left", va="bottom")


def render_figure(
    data: ccf.PreparedData,
    test_indices: np.ndarray,
    sample_idx: int,
    selected_predictions: pd.DataFrame,
    spectral_attr: np.ndarray,
    image_attr: dict[str, np.ndarray],
    stability: np.ndarray,
) -> plt.Figure:
    configure_style()
    attr_cmap = LinearSegmentedColormap.from_list("attr", ["#FFF8E7", "#F2A65A", "#B13F3F", "#4A172E"])
    atlas_cmap = LinearSegmentedColormap.from_list("atlas", ["#F7FAFA", "#C9E2DF", "#6AAFA8", "#176B73"])
    fig = plt.figure(figsize=(7.2, 5.65), facecolor="white")
    outer = fig.add_gridspec(2, 2, width_ratios=[1.72, 1.0], height_ratios=[1.0, 0.95], wspace=0.28, hspace=0.35)

    # Panel a: one transparent representative test record, image + spectrum.
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[:, 0], height_ratios=[0.92, 1.22], hspace=0.20)
    gs_images = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_a[0], wspace=0.055)
    axes_images = [fig.add_subplot(gs_images[0, i]) for i in range(4)]
    rgb = ccf.load_cropped_image(str(data.table.iloc[sample_idx]["image_file"]))
    axes_images[0].imshow(rgb)
    axes_images[0].set_title("RGB input", pad=3)
    for axis in axes_images:
        axis.set_xticks([]); axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    prediction_by_target = selected_predictions.set_index("target")
    for axis, target in zip(axes_images[1:], HERO_TARGETS):
        heat = normalized_map(gaussian_filter(image_attr[target], sigma=2.0))
        axis.imshow(rgb)
        axis.imshow(heat, cmap=attr_cmap, vmin=0, vmax=1, alpha=np.where(heat > 0.10, 0.68 * heat + 0.12, 0.0))
        row = prediction_by_target.loc[target]
        axis.set_title(f"{TARGET_SHORT[target]}  |  {TARGET_ROUTE[target]}", pad=3, color=TARGET_COLORS[target], fontweight="bold")
        axis.text(0.5, -0.035, f"y={row['measured']:.3g}   ŷ={row['predicted']:.3g}", transform=axis.transAxes, ha="center", va="top", fontsize=5.4)
    sample_id = str(data.table.iloc[sample_idx]["sample_id"])
    axes_images[0].text(0.5, -0.035, sample_id, transform=axes_images[0].transAxes, ha="center", va="top", fontsize=5.4)

    gs_spec = GridSpecFromSubplotSpec(4, 1, subplot_spec=gs_a[1], height_ratios=[1.35, 0.32, 0.32, 0.32], hspace=0.08)
    ax_spectrum = fig.add_subplot(gs_spec[0])
    track_axes = [fig.add_subplot(gs_spec[i], sharex=ax_spectrum) for i in range(1, 4)]
    wavelength = data.wavelength.astype(float)
    reflectance = raw_reflectance(data, sample_idx)
    ax_spectrum.plot(wavelength, reflectance, color="#273746", lw=1.0)
    ax_spectrum.fill_between(wavelength, reflectance.min(), reflectance, color="#DCE5E8", alpha=0.55, linewidth=0)
    ax_spectrum.set_ylabel("Reflectance (%)")
    ax_spectrum.tick_params(labelbottom=False)
    ax_spectrum.set_xlim(wavelength.min(), wavelength.max())
    ax_spectrum.grid(axis="y", color="#E4E9EB", lw=0.45)
    ensemble_mean = spectral_attr.mean(axis=0)
    test_position = int(np.flatnonzero(test_indices == sample_idx)[0])
    for axis, target in zip(track_axes, HERO_TARGETS):
        target_idx = TARGETS.index(target)
        importance = gaussian_filter1d(ensemble_mean[target_idx, test_position], sigma=5.0)
        importance = normalized_map(importance, percentile=100.0)
        color = TARGET_COLORS[target]
        axis.fill_between(wavelength, 0, importance, color=color, alpha=0.80, linewidth=0)
        axis.plot(wavelength, importance, color=color, lw=0.55)
        axis.text(-0.012, 0.48, TARGET_SHORT[target], transform=axis.transAxes, ha="right", va="center", color=color, fontweight="bold")
        axis.set_ylim(0, 1.05); axis.set_yticks([])
        axis.spines["left"].set_visible(False); axis.spines["bottom"].set_visible(False)
        axis.tick_params(axis="x", length=0)
    track_axes[-1].set_xlabel("Wavelength (nm)")
    track_axes[-1].set_xlim(400, 1000)
    track_axes[-1].set_xticks(np.arange(400, 1001, 100))
    track_axes[-1].spines["bottom"].set_visible(True)
    track_axes[-1].tick_params(axis="x", length=2.5)
    axes_a = axes_images + [ax_spectrum] + track_axes

    # Panel b: population attribution atlas with held-out Rp context.
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.75, 0.55], wspace=0.10)
    ax_atlas = fig.add_subplot(gs_b[0])
    ax_rp = fig.add_subplot(gs_b[1], sharey=ax_atlas)
    population = np.median(spectral_attr, axis=(0, 2))
    population = gaussian_filter1d(population, sigma=5.0, axis=1)
    population = population / population.max(axis=1, keepdims=True).clip(1e-12)
    ax_atlas.imshow(population, aspect="auto", interpolation="nearest", cmap=atlas_cmap, vmin=0, vmax=1,
                    extent=[wavelength.min(), wavelength.max(), len(TARGETS) - 0.5, -0.5])
    row_labels = [f"{TARGET_SHORT[t]} · {TARGET_ROUTE[t]}" for t in TARGETS]
    ax_atlas.set_yticks(np.arange(len(TARGETS))); ax_atlas.set_yticklabels(row_labels)
    ax_atlas.set_xlabel("Wavelength (nm)")
    ax_atlas.set_xlim(400, 1000)
    ax_atlas.set_xticks(np.arange(400, 1001, 100))
    ax_atlas.set_title("Population spectral attribution", loc="left", pad=5)
    ax_atlas.spines["top"].set_visible(False); ax_atlas.spines["right"].set_visible(False)
    metrics = pd.read_csv(RESULT_DIR / "summary_metrics.csv").set_index("target")
    rp = np.array([metrics.loc[target, "Rp"] for target in TARGETS], dtype=float)
    colors = [ROUTE_COLORS[TARGET_ROUTE[target]] for target in TARGETS]
    for y, value, color in zip(np.arange(len(TARGETS)), rp, colors):
        ax_rp.plot([0, value], [y, y], color=color, lw=5.2, solid_capstyle="butt")
    ax_rp.set_xlim(0, 1.0); ax_rp.set_xticks([0, 0.5, 1.0]); ax_rp.set_xlabel("Rp")
    ax_rp.tick_params(axis="y", left=False, labelleft=False)
    for y, value in enumerate(rp):
        ax_rp.text(min(value + 0.025, 0.95), y, f"{value:.2f}", va="center", ha="left", fontsize=5.5)
    ax_rp.spines["left"].set_visible(False)
    axes_b = [ax_atlas, ax_rp]

    # Panel c: explanation stability across the four independently trained checkpoints.
    ax_stability = fig.add_subplot(outer[1, 1])
    positions = np.arange(len(TARGETS))
    rng = np.random.default_rng(24)
    for y, target in enumerate(TARGETS):
        values = stability[y]
        bin_edges = np.linspace(0.0, 1.0, 51)
        density, _ = np.histogram(values, bins=bin_edges, density=True)
        density = gaussian_filter1d(density.astype(float), sigma=1.5)
        density = density / max(float(density.max()), 1e-12)
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        ax_stability.fill_between(centers, y, y - 0.30 * density, color=TARGET_COLORS[target], alpha=0.22, linewidth=0)
        jitter = rng.uniform(0.035, 0.18, size=len(values))
        ax_stability.scatter(values, y + jitter, s=5.0, color=TARGET_COLORS[target], alpha=0.32, linewidth=0, rasterized=True)
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        ax_stability.plot([q1, q3], [y, y], color="#25313A", lw=2.5, solid_capstyle="butt")
        ax_stability.plot(median, y, marker="o", ms=3.2, color="white", markeredgecolor="#25313A", markeredgewidth=0.65, zorder=5)
        ax_stability.text(1.015, y, f"{median:.2f}", va="center", ha="left", fontsize=5.5, color="#25313A")
    ax_stability.set_yticks(positions); ax_stability.set_yticklabels([TARGET_SHORT[t] for t in TARGETS])
    ax_stability.set_xlim(0, 1.08); ax_stability.set_xticks([0, 0.5, 1.0])
    ax_stability.invert_yaxis()
    ax_stability.set_xlabel("Mean pairwise cosine similarity")
    ax_stability.set_title("Cross-checkpoint attribution stability", loc="left", pad=5)
    ax_stability.grid(axis="x", color="#E4E9EB", lw=0.45)
    axes_c = [ax_stability]

    add_panel_label(fig, axes_a, "a")
    add_panel_label(fig, axes_b, "b")
    add_panel_label(fig, axes_c, "c")
    fig.subplots_adjust(left=0.075, right=0.975, top=0.955, bottom=0.085)
    return fig


def export_source_data(
    data: ccf.PreparedData,
    test_indices: np.ndarray,
    sample_idx: int,
    selected_predictions: pd.DataFrame,
    spectral_attr: np.ndarray,
    image_attr: dict[str, np.ndarray],
    stability: np.ndarray,
) -> None:
    selected_predictions.to_csv(OUTPUT_DIR / "representative_sample_metadata.csv", index=False, encoding="utf-8-sig")
    ensemble_mean = spectral_attr.mean(axis=0)
    population = np.median(spectral_attr, axis=(0, 2))
    population_rows = []
    for target_idx, target in enumerate(TARGETS):
        for wavelength, value in zip(data.wavelength, population[target_idx]):
            population_rows.append({"target": target, "wavelength_nm": wavelength, "median_absolute_IG": value})
    pd.DataFrame(population_rows).to_csv(OUTPUT_DIR / "population_spectral_attribution.csv", index=False, encoding="utf-8-sig")
    stability_rows = []
    for target_idx, target in enumerate(TARGETS):
        for local_idx, sample_table_idx in enumerate(test_indices):
            stability_rows.append({
                "sample_id": data.table.iloc[sample_table_idx]["sample_id"],
                "target": target,
                "mean_pairwise_cosine_similarity": stability[target_idx, local_idx],
            })
    pd.DataFrame(stability_rows).to_csv(OUTPUT_DIR / "spectral_attribution_stability.csv", index=False, encoding="utf-8-sig")
    sample_position = int(np.flatnonzero(test_indices == sample_idx)[0])
    representative_rows = []
    reflectance = raw_reflectance(data, sample_idx)
    for wavelength_idx, wavelength in enumerate(data.wavelength):
        row = {"wavelength_nm": wavelength, "reflectance_percent": reflectance[wavelength_idx]}
        for target in HERO_TARGETS:
            target_idx = TARGETS.index(target)
            row[f"{target}_absolute_IG"] = ensemble_mean[target_idx, sample_position, wavelength_idx]
        representative_rows.append(row)
    pd.DataFrame(representative_rows).to_csv(OUTPUT_DIR / "representative_spectrum_and_attribution.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(
        OUTPUT_DIR / "checkpoint_attribution_arrays.npz",
        test_indices=test_indices,
        sample_ids=data.table.iloc[test_indices]["sample_id"].astype(str).to_numpy(),
        target_names=np.asarray(TARGETS),
        wavelength=data.wavelength,
        fold_spectral_absolute_ig=spectral_attr,
        stability=stability,
        representative_sample_index=sample_idx,
        **{f"image_ig_{target}": values for target, values in image_attr.items()},
    )
    metadata = {
        "method": "Integrated Gradients with zero standardized-input baseline",
        "spectral_channels": "SNV, first derivative, second derivative; absolute IG summed across channels",
        "image_channels": "standardized RGB; absolute IG summed across channels",
        "checkpoints": [f"unified_exp{fold}.pt" for fold in FOLDS],
        "test_records": int(len(test_indices)),
        "cold_hot_handling": "independent records, pooled summaries, no averaging",
        "derived_target": "phenol_amino_ratio = tea_polyphenols / free_amino_acids; no independent attribution row",
        "representative_selection": "closest sample-level mean IQR-normalized absolute error to the cohort median",
        "spectral_ig_steps": IG_STEPS_SPECTRUM,
        "image_ig_steps": IG_STEPS_IMAGE,
        "configured_wavelength_range_nm": [ccf.WAVELENGTH_MIN_NM, ccf.WAVELENGTH_MAX_NM],
        "measured_wavelength_min_nm": float(data.wavelength.min()),
        "measured_wavelength_max_nm": float(data.wavelength.max()),
        "wavelength_points": int(data.wavelength.size),
    }
    (OUTPUT_DIR / "attribution_method.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def write_ai_prompt(sample_id: str) -> None:
    prompt = f"""Create a publication-grade scientific multi-panel figure for a Nature Machine Intelligence or Nature Communications paper. This is a mechanism and interpretability figure for a multimodal tea-quality regression model named CCF-iCCF. The figure must be an asymmetric mixed-modality composition, not a dashboard and not a workflow diagram.

SCIENTIFIC CLAIM
The trained CCF-iCCF model shows partially shared but target-weighted spatial and spectral attribution patterns, with moderate explanation stability across four independently trained checkpoints. All displayed heatmaps and numbers must be supplied from real exported model arrays. Never invent attribution hotspots, wavelength bands, confidence intervals, p-values, or model metrics.

CANVAS AND LAYOUT
- Double-column journal figure, approximately 183 mm wide by 144 mm high, white background, landscape orientation.
- Three panels only, labelled with small bold lowercase letters a, b, c at the upper left.
- Panel a is the hero panel and occupies about 63% of the width across the full height.
- Panels b and c form a narrower right column, b above c.
- Use alignment and white space instead of cards, thick boxes, shadows, or decorative frames.

PANEL a - PAIRED LOCAL ATTRIBUTION FOR ONE REAL TEST RECORD
- Use the real representative test record {sample_id}, selected by the predefined rule: its mean IQR-normalized absolute error is closest to the cohort median. Do not describe it as the best sample.
- Top row: four equal square image cells. First cell is the original cropped RGB tea image labelled "RGB input". The next three cells are the same image with checkpoint-ensemble absolute Integrated Gradients overlays for FAA, CAF, and CHL.
- Label the three overlays "FAA | CCF", "CAF | CCF + weather", and "CHL | iCCF". Under each overlay, place the supplied measured value y and predicted value y_pred. Do not fabricate or alter the supplied values.
- Attribution overlay colors: transparent pale yellow at low magnitude, muted orange at medium magnitude, dark burgundy at high magnitude. Preserve visible tea texture below the overlay. Label the scale as within-target normalized absolute IG.
- Bottom area: one measured reflectance curve aligned to three thin attribution tracks. Use the supplied real wavelength axis and reflectance values. The three tracks show checkpoint-ensemble absolute spectral Integrated Gradients for FAA, CAF, and CHL, each normalized within target. Use teal for FAA, muted orange for CAF, and blue for CHL. Keep all tracks perfectly wavelength-aligned. Do not add manually chosen spectral bands.

PANEL b - POPULATION SPECTRAL ATTRIBUTION ATLAS
- Create a compact five-row heatmap using supplied median absolute Integrated Gradients from all 64 independent held-out test records and four checkpoints.
- Rows, in this exact order: "FAA | CCF", "CAF | CCF + weather", "WE | iCCF", "CHL | iCCF", "TP | CCF". Columns follow the real wavelength axis.
- Normalize each row to its own maximum and state "row-normalized median |IG|". Use a restrained sequential palette from near-white through pale aqua to deep teal. No rainbow colors and no invented wavelength-band shading.
- Display only the model-derived 400-1000 nm attribution range. Do not invent chemical bands or extrapolate beyond the trained wavelength interval. Do not visually exaggerate differences between targets when their attribution profiles are partially shared.
- Attach a slim horizontal Rp bar strip to the right, aligned row by row. Use the exact exported held-out Rp values from the new 400-1000 nm model: FAA 0.8707, CAF 0.4614, WE 0.8465, CHL 0.7984, TP 0.7317. Direct-label each bar with two decimals. Teal indicates CCF, muted orange indicates weather-conditioned CCF, and blue indicates iCCF.

PANEL c - CROSS-CHECKPOINT ATTRIBUTION STABILITY
- Draw five horizontal raincloud-style distributions using the supplied 64 sample-level stability values per target.
- Stability is the mean pairwise cosine similarity of absolute spectral Integrated Gradients across the four trained checkpoints.
- For each target, show a soft half-violin or density silhouette, all individual points with low opacity, a thick interquartile segment, a white median dot with dark outline, and the exact median value at the far right.
- Use the same target colors as panel a. X-axis is "Mean pairwise cosine similarity", fixed from 0 to 1. Do not add arbitrary high/low thresholds or significance brackets.

SCIENTIFIC INTEGRITY
- FAA, CAF, WE, CHL and TP are direct targets. Phenol/amino ratio is derived as TP/FAA and must not receive an independent attribution or gate row.
- Cold- and hot-dried measurements are independent records included together in the 64-record pooled test set; they are not separated and not averaged.
- Integrated Gradients are associative explanations, not causal effects. Do not use causal arrows or causal wording.
- All image overlays, spectral heatmaps, stability values and predictions must come from the attached exported arrays and CSV files. If exact numeric or raster data are not available to the image-generation system, preserve the layout but leave a clearly marked data-placement region rather than inventing results.

VISUAL STYLE
- Nature Machine Intelligence / Nature Communications visual standard: restrained, precise, information-dense, low visual noise.
- Pure white background. Flat 2D scientific graphics. No gradients in backgrounds, no 3D perspective, no glow, no drop shadows, no rounded dashboard cards, no PPT-style banners, no decorative icons.
- Use Arial or Helvetica. Horizontal text only. Panel labels 8 pt, plot text 6-7 pt at final print size. Keep all text editable.
- Use thin dark-gray axes, subtle light-gray grid lines only where helpful, and direct labels instead of repeated legends.
- Ensure no line, annotation, or label overlaps another element.

OUTPUT
- Produce an editable vector SVG or PDF plus a 600 dpi TIFF/PNG preview.
- Preserve exact panel geometry and numerical content. The result must read as a formal journal figure, not a presentation slide or infographic."""
    (OUTPUT_DIR / "Figure6_complete_English_AI_prompt.txt").write_text(prompt, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    data, _, _ = unified.prepare_data()
    test_indices = np.flatnonzero(data.test_mask)
    sample_idx, selected_predictions = choose_representative_sample(data, test_indices)
    cache = OUTPUT_DIR / "checkpoint_attribution_arrays.npz"
    if cache.exists():
        packed = np.load(cache, allow_pickle=True)
        spectral_attr = packed["fold_spectral_absolute_ig"].astype(np.float32)
        image_attr = {target: packed[f"image_ig_{target}"].astype(np.float32) for target in HERO_TARGETS}
        stability = packed["stability"].astype(np.float32)
        print("loaded cached checkpoint attributions", flush=True)
    else:
        models = load_models(device)
        spectral_attr = ensemble_spectral_attributions(models, data, test_indices, device)
        image_attr = ensemble_image_attributions(models, data, sample_idx, device)
        stability = attribution_stability(spectral_attr)
        export_source_data(data, test_indices, sample_idx, selected_predictions, spectral_attr, image_attr, stability)

    rgb = ccf.load_cropped_image(str(data.table.iloc[sample_idx]["image_file"]))
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(OUTPUT_DIR / "representative_rgb.png")
    write_ai_prompt(str(data.table.iloc[sample_idx]["sample_id"]))
    if os.environ.get("FIGURE6_EXPORT_ONLY") == "1":
        print(f"saved source outputs to {OUTPUT_DIR}", flush=True)
        return

    figure = render_figure(data, test_indices, sample_idx, selected_predictions, spectral_attr, image_attr, stability)
    for suffix, kwargs in {
        "png": {"dpi": 600},
        "tiff": {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}},
        "svg": {},
        "pdf": {},
    }.items():
        figure.savefig(OUTPUT_DIR / f"Figure6_checkpoint_attribution.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(figure)
    print(f"saved outputs to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
