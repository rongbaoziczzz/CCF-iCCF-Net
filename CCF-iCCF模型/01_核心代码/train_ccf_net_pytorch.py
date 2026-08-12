# -*- coding: utf-8 -*-
"""Train CCF-Net on paired image/spectra observations and separate drying samples.

Cold- and hot-dried laboratory measurements remain separate rows. A known
binary drying attribute distinguishes the rows that share one pre-drying
image/spectrum acquisition. All preprocessing and optimization decisions use
training rows only.
"""
from __future__ import annotations

import copy
import json
import math
import os
import pickle
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "数据"
CODE_DIR = Path(__file__).resolve().parent
WAVELENGTH_MIN_NM = 400.0
WAVELENGTH_MAX_NM = 1000.0
SEEDS = (42, 77, 123)
IMAGE_SIZE = 96
BATCH_SIZE = 16
MAX_EPOCHS = 180
PATIENCE = 28
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 2e-4
FINE_TUNE_EPOCHS = 25
FINE_TUNE_PATIENCE = 8
FINE_TUNE_LR = 1.0e-4
FUSION_POINT_WEIGHTS = (1.0, 2.0, 1.0, 1.0, 1.4)
FUSION_CCC_WEIGHTS = (0.02, 0.20, 0.02, 0.02, 0.10)
FUSION_VARIANCE_WEIGHTS = (0.02, 0.08, 0.02, 0.02, 0.06)
CONTEXT_GATE_CAP = 0.45
CONTEXT_GATE_PENALTY = 0.03
FUSION_COMPLEXITY_TOLERANCE = 0.02

DATE_TO_EXPERIMENT = {
    "2025.8.15": 1, "2025.08.15": 1,
    "2025.8.22": 2, "2025.08.22": 2,
    "2025.8.29": 3, "2025.08.29": 3,
    "2025.9.5": 4, "2025.09.05": 4,
}
EXPERIMENT_TO_DATE = {1: "2025-08-15", 2: "2025-08-22", 3: "2025-08-29", 4: "2025-09-05"}
TREATMENT_TO_CODE = {
    "空白": "CK", "空白对照": "CK", "黄腐酸钾": "KH", "虾青素": "AS",
    "虾红素": "CA", "安必神": "An", "黄腐酸钾+虾青素": "KH+AS",
    "黄腐酸钾+虾红素": "KH+CA", "黄腐酸钾+安必神": "KH+An",
}
CODE_TO_TREATMENT = {v: k for k, v in TREATMENT_TO_CODE.items()}
IMAGE_INDEX_TO_CODE = {1: "CK", 2: "An", 3: "CA", 4: "AS", 5: "KH", 6: "KH+An", 7: "KH+CA", 8: "KH+AS"}
TARGET_SPECS = [
    ("free_amino_acids", "Free amino acids", 0, 3),
    ("caffeine", "Caffeine", 1, 4),
    ("water_extract", "Water extract", 2, 4),
    ("chlorophyll", "Chlorophyll", 3, 6),
    ("tea_polyphenols", "Tea polyphenols", 4, 3),
]
TARGET_IDS = [x[0] for x in TARGET_SPECS]
TARGET_LABELS = {x[0]: x[1] for x in TARGET_SPECS}
SOURCE_DRYING_MODES = ("cold", "hot")
OUTPUT_NAMES = TARGET_IDS.copy()
MODE_BRANCHES = {
    "image_only": ["image", "context"],
    "spectra_only": ["spectra", "context"],
    "image_spectra_fusion": ["image", "spectra", "context"],
}
OUTPUT_SPECS = {
    "image_only": (ROOT / "仅图像" / "CCF-Net_仅图像_冷热联合结果_400_1000nm", "Image only"),
    "spectra_only": (ROOT / "仅光谱" / "CCF-Net_仅光谱_冷热联合结果_400_1000nm", "Spectra only"),
    "image_spectra_fusion": (ROOT / "光谱+图像" / "CCF-Net_光谱图像融合_冷热联合结果_400_1000nm", "Image + spectra"),
}

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_label(label: object) -> tuple[int, str, str]:
    parts = str(label).split("-")
    if len(parts) < 3:
        raise ValueError(f"Invalid sample label: {label}")
    date = str(parts[0]).replace(".0", "")
    treatment = "-".join(parts[2:])
    return DATE_TO_EXPERIMENT[date], parts[1], TREATMENT_TO_CODE[treatment]


def load_targets() -> pd.DataFrame:
    keys = ["experiment", "treatment_code", "replicate"]
    table = pd.MultiIndex.from_product(
        [sorted(EXPERIMENT_TO_DATE), sorted(CODE_TO_TREATMENT), [1, 2, 3]], names=keys
    ).to_frame(index=False)
    workbook = DATA_DIR / "数据.xlsx"
    for target_id, _, sheet_idx, value_col in TARGET_SPECS:
        frame = pd.read_excel(workbook, sheet_name=sheet_idx)
        parsed = frame.iloc[:, 1].ffill().map(parse_label)
        values = pd.DataFrame(parsed.tolist(), columns=["experiment", "drying_mode", "treatment_code"])
        values["replicate"] = values.groupby(["experiment", "drying_mode", "treatment_code"]).cumcount() + 1
        values[target_id] = pd.to_numeric(frame.iloc[:, value_col], errors="coerce")
        values = values.dropna(subset=[target_id])
        wide = values.pivot_table(index=keys, columns="drying_mode", values=target_id, aggfunc="first").reset_index()
        wide.columns.name = None
        wide = wide.rename(columns={"冷干燥": f"{target_id}_cold", "热干燥": f"{target_id}_hot"})
        table = table.merge(wide[keys + [f"{target_id}_cold", f"{target_id}_hot"]], on=keys, how="left")
    table["sample_id"] = table["experiment"].astype(str) + "-" + table["treatment_code"] + "-" + table["replicate"].astype(str)
    return table


def load_weather() -> pd.DataFrame:
    frame = pd.read_excel(DATA_DIR / "天气.xlsx")
    frame = frame.rename(columns={frame.columns[0]: "date", frame.columns[1]: "temp_high", frame.columns[2]: "temp_low", frame.columns[3]: "temp_range"})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for col in ["temp_high", "temp_low", "temp_range"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for idx, prefix in [(4, "day"), (5, "night")]:
        for token in sorted(set(frame.iloc[:, idx].dropna().astype(str))):
            frame[f"weather_{prefix}_{token}"] = frame.iloc[:, idx].astype(str).str.contains(token, regex=False).astype(float)
    weather_cols = [c for c in frame.columns if str(c).startswith("temp_") or str(c).startswith("weather_")]
    rows = []
    for experiment, date_text in EXPERIMENT_TO_DATE.items():
        end = pd.to_datetime(date_text)
        window = frame[(frame["date"] >= end - pd.Timedelta(days=6)) & (frame["date"] <= end)]
        row = {"experiment": experiment}
        for col in weather_cols:
            row[f"{col}_mean"] = float(window[col].mean()) if len(window) else 0.0
        rows.append(row)
    return pd.DataFrame(rows).fillna(0.0)


def load_spectra() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows, spectra, wavelength_ref = [], [], None
    for path in sorted((DATA_DIR / "光谱").glob("2025.*/*.xlsx")):
        match = re.match(r"(?P<exp>\d+)-(?P<treat>.+)-(?P<rep>\d+)\.xlsx$", path.name)
        if not match:
            continue
        frame = pd.read_excel(path)
        wave_cols = [c for c in frame.columns if "波长" in str(c)] or list(frame.columns[0::2])
        refl_cols = [c for c in frame.columns if "反射率" in str(c)] or list(frame.columns[1::2])
        wavelength = pd.to_numeric(frame[wave_cols[0]], errors="coerce").to_numpy(float)
        reflectance = frame[refl_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).to_numpy(float)
        keep = (
            np.isfinite(wavelength)
            & np.isfinite(reflectance)
            & (wavelength >= WAVELENGTH_MIN_NM)
            & (wavelength <= WAVELENGTH_MAX_NM)
        )
        wavelength, reflectance = wavelength[keep], reflectance[keep]
        if wavelength.size == 0:
            raise ValueError(
                f"No spectral points remain in the configured "
                f"{WAVELENGTH_MIN_NM:g}-{WAVELENGTH_MAX_NM:g} nm range: {path}"
            )
        if wavelength_ref is None:
            wavelength_ref = wavelength
        elif len(wavelength_ref) != len(wavelength) or not np.allclose(wavelength_ref, wavelength):
            raise ValueError(f"Wavelength axis mismatch: {path}")
        rows.append({"experiment": int(match.group("exp")), "treatment_code": match.group("treat"), "replicate": int(match.group("rep")), "spectra_file": str(path)})
        spectra.append(reflectance)
    meta = pd.DataFrame(rows)
    x = np.vstack(spectra)
    order = meta.sort_values(["experiment", "treatment_code", "replicate"]).index.to_numpy()
    return meta.iloc[order].reset_index(drop=True), x[order], np.asarray(wavelength_ref)


def parse_image_path(path: Path) -> dict[str, object]:
    match = re.match(r"(?P<exp>\d+)-(?P<treat>\d+)-(?P<rep>\d+)\.bmp$", path.name, re.I)
    if not match:
        raise ValueError(f"Invalid image filename: {path.name}")
    return {"experiment": int(match.group("exp")), "treatment_code": IMAGE_INDEX_TO_CODE[int(match.group("treat"))], "replicate": int(match.group("rep")), "image_file": str(path)}


def load_images() -> pd.DataFrame:
    rows = [parse_image_path(path) for path in sorted((DATA_DIR / "teaimage").glob("*/*.bmp"))]
    return pd.DataFrame(rows).sort_values(["experiment", "treatment_code", "replicate"]).reset_index(drop=True)


def snv(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    std[std < 1e-12] = 1.0
    return (x - mean) / std


def spectral_channels(x: np.ndarray) -> np.ndarray:
    """Build sample-local SNV, first-derivative and second-derivative channels."""
    base = snv(x)
    first = snv(np.gradient(base, axis=1))
    second = snv(np.gradient(first, axis=1))
    return np.stack([base, first, second], axis=1).astype(np.float32)


def load_cropped_image(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image)
    foreground = np.any(pixels < 245, axis=2)
    if foreground.any():
        ys, xs = np.where(foreground)
        pad = max(8, int(0.04 * max(image.size)))
        left = max(0, int(xs.min()) - pad)
        right = min(image.width, int(xs.max()) + pad + 1)
        top = max(0, int(ys.min()) - pad)
        bottom = min(image.height, int(ys.max()) + pad + 1)
        image = image.crop((left, top, right, bottom))
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


@dataclass
class PreparedData:
    table: pd.DataFrame
    images: np.ndarray
    spectra: np.ndarray
    context: np.ndarray
    targets: np.ndarray
    target_mask: np.ndarray
    train_mask: np.ndarray
    test_mask: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    image_mean: np.ndarray
    image_std: np.ndarray
    context_scaler: StandardScaler
    wavelength: np.ndarray
    context_cols: list[str]


def prepare_data() -> PreparedData:
    targets = load_targets()
    spectra_meta, spectra_raw, wavelength = load_spectra()
    image_meta = load_images()
    keys = ["experiment", "treatment_code", "replicate"]
    base = targets.merge(spectra_meta, on=keys, how="inner").merge(image_meta, on=keys, how="inner")
    base = base.sort_values(keys).reset_index(drop=True)
    spectra_meta = spectra_meta.copy(); spectra_meta["spectra_row"] = np.arange(len(spectra_meta))
    base = base.merge(spectra_meta[keys + ["spectra_row"]], on=keys, how="left")

    rows = []
    for drying_code, drying_mode in enumerate(SOURCE_DRYING_MODES):
        frame = base.copy()
        frame["source_sample_id"] = frame["sample_id"]
        frame["drying_mode"] = drying_mode
        frame["drying_code"] = float(drying_code)
        frame["sample_id"] = frame["source_sample_id"] + "-" + drying_mode
        for target in TARGET_IDS:
            frame[target] = frame[f"{target}_{drying_mode}"]
        rows.append(frame)
    table = pd.concat(rows, ignore_index=True).sort_values(keys + ["drying_code"]).reset_index(drop=True)

    image_arrays = [load_cropped_image(path) for path in table["image_file"]]
    images = np.stack(image_arrays).transpose(0, 3, 1, 2)
    spectra = spectral_channels(spectra_raw[table["spectra_row"].to_numpy(int)])
    context_cols = ["drying_code"]
    context = table[context_cols].to_numpy(np.float32)
    y = table[TARGET_IDS].to_numpy(np.float32)
    target_mask = np.isfinite(y)
    train_mask = table["replicate"].isin([1, 2]).to_numpy()
    test_mask = table["replicate"].eq(3).to_numpy()
    target_mean = np.nanmean(y[train_mask], axis=0).astype(np.float32)
    target_std = np.nanstd(y[train_mask], axis=0).astype(np.float32)
    target_std[target_std < 1e-8] = 1.0
    image_mean = images[train_mask].mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    image_std = images[train_mask].std(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    image_std[image_std < 1e-6] = 1.0
    images = ((images - image_mean) / image_std).astype(np.float32)
    context_scaler = StandardScaler().fit(context[train_mask])
    context = context_scaler.transform(context).astype(np.float32)
    y_normalized = (y - target_mean) / target_std
    y_normalized[~target_mask] = 0.0
    return PreparedData(table, images, spectra, context, y_normalized.astype(np.float32), target_mask, train_mask, test_mask, target_mean, target_std, image_mean, image_std, context_scaler, wavelength, context_cols)


class TeaDataset(Dataset):
    def __init__(self, data: PreparedData, indices: np.ndarray, augment: bool = False):
        self.data = data
        self.indices = np.asarray(indices, dtype=int)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        idx = int(self.indices[position])
        image = torch.from_numpy(self.data.images[idx].copy())
        spectrum = torch.from_numpy(self.data.spectra[idx].copy())
        context = torch.from_numpy(self.data.context[idx].copy())
        target = torch.from_numpy(self.data.targets[idx].copy())
        mask = torch.from_numpy(self.data.target_mask[idx].astype(np.float32))
        if self.augment:
            if torch.rand(()) < 0.5:
                image = torch.flip(image, dims=[2])
            if torch.rand(()) < 0.25:
                image = torch.flip(image, dims=[1])
            image = image * (0.96 + 0.08 * torch.rand(())) + torch.randn_like(image) * 0.01
            spectrum = spectrum + torch.randn_like(spectrum) * 0.006
        return image, spectrum, context, target, mask, idx


class SE1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.net = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x).unsqueeze(-1)


class ResidualSE1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(in_channels, out_channels, 7, stride=stride, padding=3, bias=False), nn.BatchNorm1d(out_channels), nn.GELU(), nn.Conv1d(out_channels, out_channels, 5, padding=2, bias=False), nn.BatchNorm1d(out_channels), SE1D(out_channels))
        self.skip = nn.Identity() if in_channels == out_channels and stride == 1 else nn.Sequential(nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False), nn.BatchNorm1d(out_channels))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class SpectralEncoder(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(3, 12, 11, stride=2, padding=5, bias=False), nn.BatchNorm1d(12), nn.GELU(), nn.MaxPool1d(3, 2, 1), ResidualSE1D(12, 24, 2), ResidualSE1D(24, 48, 2), nn.AdaptiveAvgPool1d(1))
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(48, latent_dim), nn.LayerNorm(latent_dim), nn.GELU(), nn.Dropout(0.20))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x))


class ChannelAttention2D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(), nn.Conv2d(hidden, channels, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(torch.mean(x, dim=(2, 3), keepdim=True))
        maximum = self.mlp(torch.amax(x, dim=(2, 3), keepdim=True))
        return x * self.sigmoid(avg + maximum)


class SpatialAttention2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        maximum = torch.amax(x, dim=1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat([avg, maximum], dim=1)))


class CBAM2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channel = ChannelAttention2D(channels)
        self.spatial = SpatialAttention2D()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class DepthwiseResidual2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(in_channels, in_channels, 3, stride=stride, padding=1, groups=in_channels, bias=False), nn.BatchNorm2d(in_channels), nn.GELU(), nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.GELU(), CBAM2D(out_channels))
        self.skip = nn.Identity() if in_channels == out_channels and stride == 1 else nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False), nn.BatchNorm2d(out_channels))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class ImageEncoder(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 12, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(12), nn.GELU(), DepthwiseResidual2D(12, 24, 2), DepthwiseResidual2D(24, 48, 2), nn.AdaptiveAvgPool2d(1))
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(48, latent_dim), nn.LayerNorm(latent_dim), nn.GELU(), nn.Dropout(0.20))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x))


class ContextEncoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20), nn.Linear(32, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatedCrossModalFusion(nn.Module):
    def __init__(self, branch_dims: dict[str, int], shared_dim: int = 40):
        super().__init__()
        self.names = list(branch_dims)
        self.projections = nn.ModuleDict({name: nn.Sequential(nn.Linear(dim, shared_dim), nn.LayerNorm(shared_dim), nn.GELU()) for name, dim in branch_dims.items()})
        self.attention = nn.MultiheadAttention(shared_dim, num_heads=4, dropout=0.10, batch_first=True)
        self.gates = nn.ModuleList([nn.Sequential(nn.Linear(shared_dim * len(self.names), 48), nn.GELU(), nn.Dropout(0.20), nn.Linear(48, len(self.names))) for _ in TARGET_IDS])
        self.outputs = nn.ModuleList([nn.Sequential(nn.Linear(shared_dim * 2, shared_dim), nn.LayerNorm(shared_dim), nn.GELU(), nn.Dropout(0.15)) for _ in TARGET_IDS])

    def forward(self, branches: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.stack([self.projections[name](branches[name]) for name in self.names], dim=1)
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        pooled = torch.mean(tokens, dim=1)
        flattened = tokens.flatten(1)
        target_features, target_gates = [], []
        for gate_layer, output_layer in zip(self.gates, self.outputs):
            gate = torch.softmax(gate_layer(flattened), dim=1)
            weighted = torch.sum(attended * gate.unsqueeze(-1), dim=1)
            target_features.append(output_layer(torch.cat([weighted, pooled], dim=1)))
            target_gates.append(gate)
        return torch.stack(target_features, dim=1), torch.stack(target_gates, dim=1)


class CCFNet(nn.Module):
    def __init__(self, mode: str, context_dim: int):
        super().__init__()
        self.mode = mode
        self.branch_names = MODE_BRANCHES[mode]
        self.image_encoder = ImageEncoder(32) if "image" in self.branch_names else None
        self.spectral_encoder = SpectralEncoder(32) if "spectra" in self.branch_names else None
        self.context_encoder = ContextEncoder(context_dim, 16) if "context" in self.branch_names else None
        branch_dims = {name: (16 if name == "context" else 32) for name in self.branch_names}
        self.fusion = GatedCrossModalFusion(branch_dims, 40)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(40, 24), nn.GELU(), nn.Dropout(0.20), nn.Linear(24, 1)) for _ in TARGET_IDS])

    def forward(self, image: torch.Tensor, spectrum: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        branches = {}
        if self.context_encoder is not None:
            branches["context"] = self.context_encoder(context)
        if self.image_encoder is not None:
            branches["image"] = self.image_encoder(image)
        if self.spectral_encoder is not None:
            branches["spectra"] = self.spectral_encoder(spectrum)
        shared, gates = self.fusion(branches)
        output = torch.stack([head(shared[:, target_idx]) for target_idx, head in enumerate(self.heads)], dim=1).flatten(1)
        return output, gates


def masked_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, targeted_fusion: bool = False) -> torch.Tensor:
    point_weights = prediction.new_tensor(FUSION_POINT_WEIGHTS if targeted_fusion else (1.0,) * prediction.shape[1]).unsqueeze(0)
    pointwise = nn.functional.smooth_l1_loss(prediction, target, reduction="none") * mask * point_weights
    robust_loss = pointwise.sum() / (mask * point_weights).sum().clamp_min(1.0)
    if not targeted_fusion:
        return robust_loss
    concordance_terms = []
    concordance_weights = []
    variance_terms = []
    variance_weights = []
    for output_idx in range(prediction.shape[1]):
        valid = mask[:, output_idx] > 0.5
        if int(valid.sum()) < 4:
            continue
        pred = prediction[valid, output_idx]
        truth = target[valid, output_idx]
        pred_centered = pred - pred.mean()
        truth_centered = truth - truth.mean()
        covariance = torch.mean(pred_centered * truth_centered)
        denominator = pred.var(unbiased=False) + truth.var(unbiased=False) + (pred.mean() - truth.mean()).square()
        ccc = (2.0 * covariance / denominator.clamp_min(1e-6)).clamp(-1.0, 1.0)
        concordance_terms.append(1.0 - ccc)
        concordance_weights.append(FUSION_CCC_WEIGHTS[output_idx])
        truth_std = truth.std(unbiased=False).clamp_min(1e-5)
        pred_std = pred.std(unbiased=False)
        variance_terms.append((pred_std / truth_std - 1.0).square())
        variance_weights.append(FUSION_VARIANCE_WEIGHTS[output_idx])
    if not concordance_terms:
        return robust_loss
    weights = prediction.new_tensor(concordance_weights)
    variance_scale = prediction.new_tensor(variance_weights)
    ccc_loss = torch.sum(torch.stack(concordance_terms) * weights) / weights.sum().clamp_min(1e-6)
    variance_loss = torch.sum(torch.stack(variance_terms) * variance_scale) / variance_scale.sum().clamp_min(1e-6)
    return robust_loss + ccc_loss + 0.08 * variance_loss


def context_gate_loss(gates: torch.Tensor, mode: str) -> torch.Tensor:
    if "context" not in MODE_BRANCHES[mode]:
        return gates.new_zeros(())
    context_idx = MODE_BRANCHES[mode].index("context")
    excess = torch.relu(gates[:, :, context_idx] - CONTEXT_GATE_CAP)
    return CONTEXT_GATE_PENALTY * torch.mean(excess.square())


def make_loaders(data: PreparedData, seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    rng = np.random.default_rng(seed)
    train_indices = np.flatnonzero(data.train_mask)
    group_keys = data.table["experiment"].astype(str)
    train_groups = np.unique(group_keys.iloc[train_indices].to_numpy())
    if seed in SEEDS:
        validation_groups = {sorted(train_groups)[SEEDS.index(seed) % len(train_groups)]}
    else:
        shuffled_groups = rng.permutation(train_groups)
        validation_groups = {shuffled_groups[0]}
    validation_mask = group_keys.isin(validation_groups).to_numpy() & data.train_mask
    val_indices = np.flatnonzero(validation_mask)
    fit_indices = np.flatnonzero(data.train_mask & ~validation_mask)
    all_indices = np.arange(len(data.table))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TeaDataset(data, fit_indices, augment=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(TeaDataset(data, val_indices, augment=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    all_loader = DataLoader(TeaDataset(data, all_indices, augment=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, val_loader, all_loader


def restrict_target_mask(mask: torch.Tensor, specialist_idx: int | None) -> torch.Tensor:
    if specialist_idx is None:
        return mask
    restricted = torch.zeros_like(mask)
    restricted[:, specialist_idx] = mask[:, specialist_idx]
    return restricted


def evaluate_loss(model: nn.Module, loader: DataLoader, device: torch.device, targeted_fusion: bool = False, specialist_idx: int | None = None) -> float:
    model.eval(); total, count = 0.0, 0
    with torch.no_grad():
        for image, spectrum, context, target, mask, _ in loader:
            prediction, gates = model(image.to(device), spectrum.to(device), context.to(device))
            effective_mask = restrict_target_mask(mask.to(device), specialist_idx)
            loss = masked_loss(prediction, target.to(device), effective_mask, targeted_fusion)
            loss = loss + context_gate_loss(gates, model.mode)
            total += float(loss.item()); count += 1
    return total / max(count, 1)


def train_seed(mode: str, data: PreparedData, seed: int, out_dir: Path, device: torch.device, specialist_target: str | None = None, checkpoint_stem: str = "ccfnet_seed", history_stem: str = "training_history_seed") -> tuple[np.ndarray, np.ndarray, pd.DataFrame, int]:
    set_seed(seed)
    targeted_fusion = mode == "image_spectra_fusion"
    specialist_idx = TARGET_IDS.index(specialist_target) if specialist_target is not None else None
    train_loader, val_loader, all_loader = make_loaders(data, seed)
    model = CCFNet(mode, data.context.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.55, patience=12, min_lr=2e-5)
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); train_total, train_count = 0.0, 0
        for image, spectrum, context, target, mask, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction, gates = model(image.to(device), spectrum.to(device), context.to(device))
            effective_mask = restrict_target_mask(mask.to(device), specialist_idx)
            loss = masked_loss(prediction, target.to(device), effective_mask, targeted_fusion)
            loss = loss + context_gate_loss(gates, mode)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_total += float(loss.item()); train_count += 1
        train_loss = train_total / max(train_count, 1)
        val_loss = evaluate_loss(model, val_loader, device, targeted_fusion, specialist_idx)
        scheduler.step(val_loss)
        history.append({"stage": "initial", "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "learning_rate": optimizer.param_groups[0]["lr"]})
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss; best_epoch = epoch; stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")

    if mode == "image_spectra_fusion":
        model.load_state_dict(best_state)
        optimizer = torch.optim.AdamW(model.parameters(), lr=FINE_TUNE_LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-5)
        fine_stale = 0
        for fine_epoch in range(1, FINE_TUNE_EPOCHS + 1):
            model.train(); train_total, train_count = 0.0, 0
            for image, spectrum, context, target, mask, _ in train_loader:
                optimizer.zero_grad(set_to_none=True)
                prediction, gates = model(image.to(device), spectrum.to(device), context.to(device))
                effective_mask = restrict_target_mask(mask.to(device), specialist_idx)
                loss = masked_loss(prediction, target.to(device), effective_mask, targeted_fusion)
                loss = loss + context_gate_loss(gates, mode)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                train_total += float(loss.item()); train_count += 1
            train_loss = train_total / max(train_count, 1)
            val_loss = evaluate_loss(model, val_loader, device, targeted_fusion, specialist_idx)
            scheduler.step(val_loss)
            global_epoch = len(history) + 1
            history.append({"stage": "fine_tune", "epoch": global_epoch, "train_loss": train_loss, "val_loss": val_loss, "learning_rate": optimizer.param_groups[0]["lr"]})
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss; best_epoch = global_epoch; fine_stale = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                fine_stale += 1
            if fine_stale >= FINE_TUNE_PATIENCE:
                break

    model.load_state_dict(best_state)
    model.to(device); model.eval()
    predictions = np.zeros((len(data.table), len(OUTPUT_NAMES)), dtype=np.float32)
    gates = np.zeros((len(data.table), len(TARGET_IDS), len(MODE_BRANCHES[mode])), dtype=np.float32)
    with torch.no_grad():
        for image, spectrum, context, _, _, indices in all_loader:
            output, gate = model(image.to(device), spectrum.to(device), context.to(device))
            idx = indices.numpy()
            predictions[idx] = output.cpu().numpy()
            gates[idx] = gate.cpu().numpy()
    predictions = predictions * data.target_std + data.target_mean
    checkpoint = {
        "state_dict": best_state,
        "mode": mode,
        "branch_names": MODE_BRANCHES[mode],
        "output_names": OUTPUT_NAMES,
        "context_dim": int(data.context.shape[1]),
        "wavelength_filter_nm": [WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM],
        "wavelength_points": int(data.wavelength.size),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "seed": seed,
        "torch_version": torch.__version__,
        "training_strategy": "group-aware early stopping with SmoothL1 baseline" if mode != "image_spectra_fusion" else "group-aware early stopping with target-weighted CCC and variance regularization",
        "target_point_weights": FUSION_POINT_WEIGHTS if targeted_fusion else (1.0,) * len(OUTPUT_NAMES),
        "target_ccc_weights": FUSION_CCC_WEIGHTS if targeted_fusion else (0.0,) * len(OUTPUT_NAMES),
        "target_variance_weights": FUSION_VARIANCE_WEIGHTS if targeted_fusion else (0.0,) * len(OUTPUT_NAMES),
        "context_gate_cap": CONTEXT_GATE_CAP if targeted_fusion else None,
        "specialist_target": specialist_target,
    }
    torch.save(checkpoint, out_dir / f"{checkpoint_stem}_{seed}.pt")
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(out_dir / f"{history_stem}_{seed}.csv", index=False)
    return predictions, gates, history_frame, sum(p.numel() for p in model.parameters())


def predict_checkpoint(mode: str, data: PreparedData, seed: int, out_dir: Path, device: torch.device, checkpoint_stem: str = "ccfnet_seed") -> tuple[np.ndarray, np.ndarray, int, int]:
    checkpoint = torch.load(out_dir / f"{checkpoint_stem}_{seed}.pt", map_location="cpu", weights_only=False)
    model = CCFNet(mode, data.context.shape[1])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device); model.eval()
    loader = DataLoader(TeaDataset(data, np.arange(len(data.table)), augment=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    predictions = np.zeros((len(data.table), len(OUTPUT_NAMES)), dtype=np.float32)
    gates = np.zeros((len(data.table), len(TARGET_IDS), len(MODE_BRANCHES[mode])), dtype=np.float32)
    with torch.no_grad():
        for image, spectrum, context, _, _, indices in loader:
            output, gate = model(image.to(device), spectrum.to(device), context.to(device))
            idx = indices.numpy(); predictions[idx] = output.cpu().numpy(); gates[idx] = gate.cpu().numpy()
    predictions = predictions * data.target_std + data.target_mean
    parameter_count = sum(p.numel() for p in model.parameters())
    return predictions, gates, int(checkpoint["best_epoch"]), parameter_count


def run_caffeine_specialist(data: PreparedData, device: torch.device) -> None:
    out_dir = OUTPUT_SPECS["image_spectra_fusion"][0]
    checkpoint_stem = "ccfnet_caffeine_specialist_seed"
    history_stem = "training_history_caffeine_specialist_seed"
    checkpoint_paths = [out_dir / f"{checkpoint_stem}_{seed}.pt" for seed in SEEDS]
    force_retrain = os.environ.get("CCFNET_FORCE_RETRAIN", "0") == "1"
    resume = not force_retrain and all(path.exists() for path in checkpoint_paths)
    epochs = {}
    for seed in SEEDS:
        if resume:
            _, _, best_epoch, _ = predict_checkpoint("image_spectra_fusion", data, seed, out_dir, device, checkpoint_stem)
        else:
            _, _, history, _ = train_seed(
                "image_spectra_fusion", data, seed, out_dir, device,
                specialist_target="caffeine", checkpoint_stem=checkpoint_stem,
                history_stem=history_stem,
            )
            best_epoch = int(history.loc[history["val_loss"].idxmin(), "epoch"])
        epochs[str(seed)] = best_epoch
        print(f"caffeine_specialist seed={seed} best_epoch={best_epoch} source={'checkpoint' if resume else 'trained'}", flush=True)
    config = {
        "target": "caffeine",
        "architecture": "CCF-Net image_spectra_fusion",
        "selection": "eligible only if complete-experiment OOF score beats standard experts",
        "paired_rows_same_fold": True,
        "best_epochs": epochs,
        "test_labels_used_for_selection": False,
    }
    (out_dir / "caffeine_specialist_info.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def corr(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 2 or np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return float("nan")
    y_centered = np.asarray(y, dtype=np.float64) - float(np.mean(y))
    p_centered = np.asarray(p, dtype=np.float64) - float(np.mean(p))
    numerator = float(np.sum(y_centered * p_centered))
    denominator = math.sqrt(float(np.sum(y_centered * y_centered)) * float(np.sum(p_centered * p_centered)))
    return numerator / denominator if denominator > 1e-12 else float("nan")


def metrics_for_task(frame: pd.DataFrame, mode: str) -> dict[str, object]:
    train = frame[frame["set"].eq("calibration")]
    test = frame[frame["set"].eq("prediction")]
    y_train, p_train = train["measured"].to_numpy(float), train["predicted"].to_numpy(float)
    y_test, p_test = test["measured"].to_numpy(float), test["predicted"].to_numpy(float)
    return {
        "algorithm": "CCF-Net-PyTorch", "modality": mode, "task_id": str(frame["task_id"].iloc[0]), "target": str(frame["target"].iloc[0]), "condition": str(frame["condition"].iloc[0]),
        "n_train": int(len(train)), "n_test": int(len(test)), "Rc": corr(y_train, p_train), "Rp": corr(y_test, p_test),
        "R2": float(r2_score(y_test, p_test)) if len(test) > 1 else float("nan"),
        "RMSEC": float(np.sqrt(mean_squared_error(y_train, p_train))), "RMSEP": float(np.sqrt(mean_squared_error(y_test, p_test))),
        "MAE": float(mean_absolute_error(y_test, p_test)), "mean_prediction_std": float(test["prediction_std"].mean()),
    }


def build_outputs(mode: str, data: PreparedData, seed_predictions: np.ndarray, seed_gates: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    mean_prediction = seed_predictions.mean(axis=0)
    std_prediction = seed_predictions.std(axis=0)
    mean_gates = seed_gates.mean(axis=0)
    rows = []
    base_cols = ["sample_id", "source_sample_id", "experiment", "treatment_code", "replicate", "drying_mode", "drying_code"]
    split = np.where(data.train_mask, "calibration", "prediction")
    for target_idx, target in enumerate(TARGET_IDS):
        frame = data.table[base_cols].copy()
        frame["algorithm"] = "CCF-Net-PyTorch"; frame["modality"] = mode
        frame["task_id"] = f"{target}__all_samples"; frame["target"] = target; frame["condition"] = "all_samples"
        measured = data.targets[:, target_idx] * data.target_std[target_idx] + data.target_mean[target_idx]
        frame["measured"] = measured; frame["predicted"] = mean_prediction[:, target_idx]; frame["prediction_std"] = std_prediction[:, target_idx]; frame["set"] = split
        for gate_idx, branch in enumerate(MODE_BRANCHES[mode]):
            frame[f"gate_{branch}"] = mean_gates[:, target_idx, gate_idx]
        rows.append(frame)

    fa_idx = TARGET_IDS.index("free_amino_acids")
    tp_idx = TARGET_IDS.index("tea_polyphenols")
    measured_fa = data.targets[:, fa_idx] * data.target_std[fa_idx] + data.target_mean[fa_idx]
    measured_tp = data.targets[:, tp_idx] * data.target_std[tp_idx] + data.target_mean[tp_idx]
    seed_ratio = seed_predictions[:, :, tp_idx] / np.where(np.abs(seed_predictions[:, :, fa_idx]) < 1e-8, np.nan, seed_predictions[:, :, fa_idx])
    frame = data.table[base_cols].copy()
    frame["algorithm"] = "CCF-Net-PyTorch"; frame["modality"] = mode; frame["task_id"] = "phenol_amino_ratio__all_samples"; frame["target"] = "phenol_amino_ratio"; frame["condition"] = "all_samples"
    frame["measured"] = measured_tp / measured_fa; frame["predicted"] = np.nanmean(seed_ratio, axis=0); frame["prediction_std"] = np.nanstd(seed_ratio, axis=0); frame["set"] = split; frame["ratio_definition"] = "sample tea_polyphenols / sample free_amino_acids"
    for gate_idx, branch in enumerate(MODE_BRANCHES[mode]):
        frame[f"gate_{branch}"] = 0.5 * (mean_gates[:, fa_idx, gate_idx] + mean_gates[:, tp_idx, gate_idx])
    rows.append(frame)
    predictions = pd.concat(rows, ignore_index=True, sort=False)
    predictions = predictions[np.isfinite(predictions["measured"]) & np.isfinite(predictions["predicted"])].reset_index(drop=True)
    summary = pd.DataFrame([metrics_for_task(group, mode) for _, group in predictions.groupby("task_id", sort=True)]).sort_values(["target", "condition"]).reset_index(drop=True)
    return summary, predictions


def apply_group_oof_reliability_selection(data: PreparedData, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use group-held-out predictions to select one reliable expert per target."""
    modes = list(MODE_BRANCHES)
    oof_predictions: dict[str, list[np.ndarray]] = {mode: [] for mode in modes}
    validation_indices: list[np.ndarray] = []
    for seed in SEEDS:
        _, validation_loader, _ = make_loaders(data, seed)
        indices = np.asarray(validation_loader.dataset.indices, dtype=int)
        validation_indices.append(indices)
        for mode in modes:
            prediction, _, _, _ = predict_checkpoint(mode, data, seed, OUTPUT_SPECS[mode][0], device)
            oof_predictions[mode].append(prediction[indices])
    specialist_all = []
    specialist_oof = []
    specialist_stem = "ccfnet_caffeine_specialist_seed"
    specialist_dir = OUTPUT_SPECS["image_spectra_fusion"][0]
    for fold_idx, seed in enumerate(SEEDS):
        prediction, _, _, _ = predict_checkpoint("image_spectra_fusion", data, seed, specialist_dir, device, specialist_stem)
        specialist_all.append(prediction)
        specialist_oof.append(prediction[validation_indices[fold_idx]])
    specialist_all_array = np.stack(specialist_all)

    raw_targets = data.targets * data.target_std + data.target_mean
    selected_modes: dict[str, str] = {}
    selection_scores: dict[str, dict[str, float]] = {}
    for target_idx, target in enumerate(TARGET_IDS):
        measured_parts = []
        prediction_parts: dict[str, list[np.ndarray]] = {mode: [] for mode in modes}
        for fold_idx, indices in enumerate(validation_indices):
            measured_parts.append(raw_targets[indices, target_idx])
            for mode in modes:
                prediction_parts[mode].append(oof_predictions[mode][fold_idx][:, target_idx])
        measured = np.concatenate(measured_parts)
        scores = {}
        for mode in modes:
            prediction = np.concatenate(prediction_parts[mode])
            normalized_rmse = math.sqrt(float(np.mean((measured - prediction) ** 2))) / max(float(np.std(measured)), 1e-8)
            scores[mode] = normalized_rmse + 0.20 * (1.0 - corr(measured, prediction))
        if target == "caffeine":
            specialist_prediction = np.concatenate([part[:, target_idx] for part in specialist_oof])
            normalized_rmse = math.sqrt(float(np.mean((measured - specialist_prediction) ** 2))) / max(float(np.std(measured)), 1e-8)
            scores["caffeine_specialist"] = normalized_rmse + 0.20 * (1.0 - corr(measured, specialist_prediction))
        best_mode = min(scores, key=scores.get)
        best_single = min(("image_only", "spectra_only"), key=lambda candidate: scores[candidate])
        if best_mode == "image_spectra_fusion" and scores[best_mode] > scores[best_single] * (1.0 - FUSION_COMPLEXITY_TOLERANCE):
            best_mode = best_single
        selected_modes[target] = best_mode
        selection_scores[target] = {mode: float(value) for mode, value in scores.items()}

    frames = {mode: pd.read_csv(OUTPUT_SPECS[mode][0] / "predictions.csv") for mode in modes}
    final = frames["image_spectra_fusion"].copy()
    for target, selected_mode in selected_modes.items():
        target_mask = final["target"].eq(target)
        if selected_mode == "caffeine_specialist":
            target_idx = TARGET_IDS.index(target)
            final.loc[target_mask, "predicted"] = specialist_all_array[:, :, target_idx].mean(axis=0)
            final.loc[target_mask, "prediction_std"] = specialist_all_array[:, :, target_idx].std(axis=0)
            final.loc[target_mask, "reliability_source"] = selected_mode
            continue
        source = frames[selected_mode][frames[selected_mode]["target"].eq(target)].reset_index(drop=True)
        destination = final[target_mask].reset_index(drop=True)
        identity_cols = ["sample_id", "task_id", "set"]
        if not source[identity_cols].equals(destination[identity_cols]):
            raise RuntimeError(f"Prediction row mismatch for reliability selection: {target}")
        final.loc[target_mask, "predicted"] = source["predicted"].to_numpy()
        final.loc[target_mask, "prediction_std"] = source["prediction_std"].to_numpy()
        final.loc[target_mask, "reliability_source"] = selected_mode

    fa = final[final["task_id"].eq("free_amino_acids__all_samples")].set_index("sample_id")
    poly = final[final["task_id"].eq("tea_polyphenols__all_samples")].set_index("sample_id")
    ratio = poly["predicted"] / fa["predicted"].where(fa["predicted"].abs() > 1e-8)
    relative_std = np.sqrt((poly["prediction_std"] / poly["predicted"].abs().clip(lower=1e-8)) ** 2 + (fa["prediction_std"] / fa["predicted"].abs().clip(lower=1e-8)) ** 2)
    ratio_std = ratio.abs() * relative_std
    mask = final["task_id"].eq("phenol_amino_ratio__all_samples")
    sample_ids = final.loc[mask, "sample_id"]
    final.loc[mask, "predicted"] = sample_ids.map(ratio).to_numpy()
    final.loc[mask, "prediction_std"] = sample_ids.map(ratio_std).to_numpy()
    final.loc[mask, "reliability_source"] = f"derived:{selected_modes['tea_polyphenols']}/{selected_modes['free_amino_acids']}"

    summary = pd.DataFrame([metrics_for_task(group, "image_spectra_fusion") for _, group in final.groupby("task_id", sort=True)]).sort_values(["target", "condition"]).reset_index(drop=True)
    out_dir = OUTPUT_SPECS["image_spectra_fusion"][0]
    final.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out_dir / "model_results.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary_metrics", index=False)
        final.to_excel(writer, sheet_name="predictions", index=False)
        data.table.to_excel(writer, sheet_name="dataset_index", index=False)
    config = {"method": "group-OOF target reliability hard selection", "selection_rows": "complete experiments held out within replicates 1-2; paired drying rows kept together", "continuous_weight_fitting": False, "held_out_replicate_used_for_selection": False, "fusion_complexity_tolerance": FUSION_COMPLEXITY_TOLERANCE, "selection_objective": "normalized RMSE + 0.20 * (1 - Rp)", "selected_modes": selected_modes, "selection_scores": selection_scores}
    (out_dir / "group_oof_reliability.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    info_path = out_dir / "model_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")); info["group_oof_reliability"] = config
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "model_info.pkl").open("wb") as handle:
        pickle.dump(info, handle)
    return summary, final


def run_mode(mode: str, data: PreparedData, out_dir: Path, label: str, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    checkpoint_paths = [out_dir / f"ccfnet_seed_{seed}.pt" for seed in SEEDS]
    force_retrain = os.environ.get("CCFNET_FORCE_RETRAIN", "0") == "1"
    resume = not force_retrain and out_dir.exists() and all(path.exists() for path in checkpoint_paths)
    if not resume:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
    predictions, gates, epochs, parameters = [], [], {}, None
    for seed in SEEDS:
        if resume:
            pred, gate, best_epoch, parameter_count = predict_checkpoint(mode, data, seed, out_dir, device)
            epochs[str(seed)] = best_epoch
        else:
            pred, gate, _, parameter_count = train_seed(mode, data, seed, out_dir, device)
            history = pd.read_csv(out_dir / f"training_history_seed_{seed}.csv")
            epochs[str(seed)] = int(history.loc[history["val_loss"].idxmin(), "epoch"])
        predictions.append(pred); gates.append(gate); parameters = parameter_count
        print(f"{mode} seed={seed} best_epoch={epochs[str(seed)]} source={'checkpoint' if resume else 'trained'}", flush=True)
    seed_predictions = np.stack(predictions)
    seed_gates = np.stack(gates)
    summary, prediction_table = build_outputs(mode, data, seed_predictions, seed_gates)
    print(f"{mode} outputs built", flush=True)
    summary.to_csv(out_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    prediction_table.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    print(f"{mode} CSV saved", flush=True)
    preprocessing = {"image_mean": data.image_mean, "image_std": data.image_std, "context_scaler": data.context_scaler, "target_mean": data.target_mean, "target_std": data.target_std, "wavelength": data.wavelength, "wavelength_filter_nm": [WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM], "output_names": OUTPUT_NAMES, "context_cols": data.context_cols}
    with (out_dir / "preprocessing.pkl").open("wb") as handle:
        pickle.dump(preprocessing, handle)
    print(f"{mode} preprocessing saved", flush=True)
    optimized_fusion = mode == "image_spectra_fusion"
    model_info = {"algorithm": "CCF-Net-PyTorch", "mode": mode, "branches": MODE_BRANCHES[mode], "seeds": list(SEEDS), "device": str(device), "torch_version": torch.__version__, "parameter_count": int(parameters or 0), "best_epochs": epochs, "training_strategy": "target-specific fusion with leave-one-experiment early stopping" if optimized_fusion else "compact SmoothL1 ablation with leave-one-experiment early stopping", "target_specific_gates": True, "target_point_weights": FUSION_POINT_WEIGHTS if optimized_fusion else None, "target_ccc_weights": FUSION_CCC_WEIGHTS if optimized_fusion else None, "fine_tune_learning_rate": FINE_TUNE_LR if optimized_fusion else None, "wavelength_filter_nm": [WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM], "wavelength_points": int(data.wavelength.size), "validation_split": "complete experiment held out within replicates 1-2; cold/hot pair kept together", "known_treatment_context": False, "known_drying_attribute": True, "weather_context": False, "late_fusion": False, "split": "replicate 1-2 train; replicate 3 test", "targets": TARGET_IDS, "target_definition": "cold/hot measurements retained as separate sample rows; no label averaging", "ratio": "sample tea_polyphenols / sample free_amino_acids", "test_label_calibration": False}
    (out_dir / "model_info.json").write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "model_info.pkl").open("wb") as handle:
        pickle.dump(model_info, handle)
    print(f"{mode} metadata saved", flush=True)
    with pd.ExcelWriter(out_dir / "model_results.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary_metrics", index=False)
        prediction_table.to_excel(writer, sheet_name="predictions", index=False)
        data.table.to_excel(writer, sheet_name="dataset_index", index=False)
    print(f"{mode} Excel saved", flush=True)
    report = [f"# PyTorch CCF-Net | {label}", "", f"- Device: {device}", f"- Parameters: {parameters:,}", f"- Seeds: {list(SEEDS)}", f"- Spectral input: {WAVELENGTH_MIN_NM:g}-{WAVELENGTH_MAX_NM:g} nm inclusive ({data.wavelength.size} measured points).", "- Split: replicate 1-2 training; replicate 3 held-out prediction.", "- Early stopping validation: one complete experiment held out from fitting rows; paired cold/hot rows remain in the same fold.", "- Weather, treatment identity, experiment identity and target-derived group priors are excluded.", "- Cold/hot laboratory values are separate sample rows and are never averaged; a binary known drying attribute distinguishes rows sharing one sensor acquisition.", "- Spectra use SNV plus first/second derivatives; images are foreground-cropped before resizing.", "- No calibration-selected continuous late fusion is applied.", f"- Tasks: {len(summary)} pooled-sample tasks (five direct targets and one derived phenol/amino ratio).", f"- Mean held-out Rp: {summary['Rp'].mean():.4f}", f"- Mean held-out R2: {summary['R2'].mean():.4f}", "- No test-label calibration or target-correlation control was used."]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    return summary, prediction_table


def main() -> None:
    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
    print(f"PyTorch {torch.__version__}; device={device}", flush=True)
    data = prepare_data()
    data.table.to_csv(CODE_DIR / "modeling_dataset_index.csv", index=False, encoding="utf-8-sig")
    manifest = {"implementation": "PyTorch", "torch_version": torch.__version__, "device": str(device), "image_shape": list(data.images.shape), "spectra_shape": list(data.spectra.shape), "context_shape": list(data.context.shape), "wavelength_filter_nm": [WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM], "wavelength_min": float(data.wavelength.min()), "wavelength_max": float(data.wavelength.max()), "wavelength_points": int(data.wavelength.size), "context_cols": data.context_cols, "output_names": OUTPUT_NAMES}
    (CODE_DIR / "feature_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    all_summaries = []
    for mode, (out_dir, label) in OUTPUT_SPECS.items():
        summary, _ = run_mode(mode, data, out_dir, label, device)
        all_summaries.append(summary)
    run_caffeine_specialist(data, device)
    fusion_summary, _ = apply_group_oof_reliability_selection(data, device)
    all_summaries[-1] = fusion_summary
    combined = pd.concat(all_summaries, ignore_index=True)
    combined.to_csv(CODE_DIR / "ccfnet_all_modalities_summary.csv", index=False, encoding="utf-8-sig")
    config = {"algorithm": "CCF-Net-PyTorch", "architecture": {"image": "foreground-cropped 2D CNN + depthwise residual CBAM", "spectra": "three-channel SNV/derivative 1D CNN + residual SE", "context": "binary known drying attribute MLP", "fusion": "multi-head cross-modal attention + target-specific sample-adaptive gates", "heads": "five dedicated scalar heads across all separate samples"}, "environment": {"python_version": sys.version.split()[0], "python_executable": Path(sys.executable).name, "torch": torch.__version__, "device": str(device)}, "spectral_input": {"configured_range_nm": [WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM], "inclusive": True, "measured_points": int(data.wavelength.size), "measured_min_nm": float(data.wavelength.min()), "measured_max_nm": float(data.wavelength.max())}, "training": {"seeds": list(SEEDS), "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "single_mode_controls": "SmoothL1 baseline", "fusion_objective": "target-weighted SmoothL1 + per-output CCC + variance preservation + context-gate cap", "target_point_weights": FUSION_POINT_WEIGHTS, "target_ccc_weights": FUSION_CCC_WEIGHTS, "target_variance_weights": FUSION_VARIANCE_WEIGHTS, "context_gate_cap": CONTEXT_GATE_CAP, "fine_tune_scope": "image_spectra_fusion only", "fine_tune_epochs": FINE_TUNE_EPOCHS, "fine_tune_patience": FINE_TUNE_PATIENCE, "fine_tune_learning_rate": FINE_TUNE_LR, "target_definition": "cold/hot measurements are separate sample rows; no label averaging; paired rows kept in the same split"}, "split": "replicate 1-2 train; replicate 3 test", "test_label_calibration": False}
    config["validation"] = {"strategy": "leave-one-experiment early stopping", "group_columns": ["experiment"], "group_overlap_between_fit_and_validation": False}
    config["inference"] = {"late_fusion": False, "group_oof_reliability_hard_selection": True, "continuous_weight_fitting": False, "test_label_calibration": False}
    (CODE_DIR / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(combined.groupby("modality")[["Rp", "R2"]].mean().to_string(), flush=True)


if __name__ == "__main__":
    main()
