# -*- coding: utf-8 -*-
"""Reviewer-driven CCF-iCCF retraining with literature-guided bands and shadow robustness."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
DEFAULT_PACKAGE_ROOT = HERE.parent if (HERE.parent / "CCF-iCCF模型").exists() else None

TARGETS = [
    "free_amino_acids",
    "caffeine",
    "water_extract",
    "chlorophyll",
    "tea_polyphenols",
]

BAND_PROFILES = {
    "narrow": {
        "free_amino_acids": [(850.0, 1000.0)],
        "caffeine": [(820.0, 1000.0)],
        "water_extract": [(900.0, 1000.0)],
        "chlorophyll": [(530.0, 575.0), (665.0, 735.0)],
        "tea_polyphenols": [(510.0, 620.0), (800.0, 1000.0)],
    },
    "balanced": {
        "free_amino_acids": [(760.0, 1000.0)],
        "caffeine": [(750.0, 1000.0)],
        "water_extract": [(850.0, 1000.0)],
        "chlorophyll": [(515.0, 590.0), (650.0, 750.0)],
        "tea_polyphenols": [(500.0, 650.0), (730.0, 1000.0)],
    },
    "broad": {
        "free_amino_acids": [(700.0, 1000.0)],
        "caffeine": [(700.0, 1000.0)],
        "water_extract": [(730.0, 1000.0)],
        "chlorophyll": [(500.0, 610.0), (630.0, 760.0)],
        "tea_polyphenols": [(480.0, 670.0), (700.0, 1000.0)],
    },
    "reviewer": {
        "free_amino_acids": [(760.0, 1000.0, 1.0)],
        "caffeine": [(780.0, 1000.0, 1.0)],
        "water_extract": [(850.0, 1000.0, 1.0)],
        "chlorophyll": [(510.0, 610.0, 1.0), (640.0, 760.0, 0.55)],
        "tea_polyphenols": [(500.0, 660.0, 0.85), (760.0, 1000.0, 1.0)],
    },
    "reviewer_broad": {
        "free_amino_acids": [(730.0, 1000.0, 1.0)],
        "caffeine": [(740.0, 1000.0, 1.0)],
        "water_extract": [(820.0, 1000.0, 1.0)],
        "chlorophyll": [(510.0, 610.0, 1.0), (640.0, 760.0, 0.65)],
        "tea_polyphenols": [(500.0, 670.0, 0.85), (720.0, 1000.0, 1.0)],
    },
}

FOLDS = ((42, 1), (77, 2), (123, 3), (202, 4))
SHADOW_INVARIANCE_WEIGHT = 0.08
SPECTRAL_INVARIANCE_WEIGHT = 0.04
WEIGHT_DECAY = 6e-4


def configure_imports(package_root: Path):
    code_dir = package_root / "CCF-iCCF模型" / "01_核心代码"
    reliability_dir = package_root / "光谱可靠性重训"
    sys.path.insert(0, str(code_dir))
    sys.path.insert(0, str(reliability_dir))
    import postprocess_unified_dual_expert as postprocess
    import train_ccf_net_pytorch as ccf
    import train_unified_dual_expert as baseline
    from spectral_reliability import noise_aware_spectral_channels
    return ccf, baseline, postprocess, noise_aware_spectral_channels


def interval_mask(wavelength: np.ndarray, intervals, taper_nm: float = 24.0) -> np.ndarray:
    mask = np.zeros_like(wavelength, dtype=np.float32)
    for interval in intervals:
        low, high = float(interval[0]), float(interval[1])
        weight = float(interval[2]) if len(interval) == 3 else 1.0
        inside = (wavelength >= low) & (wavelength <= high)
        candidate = np.zeros_like(wavelength, dtype=np.float32)
        candidate[inside] = weight
        left = (wavelength >= low) & (wavelength < low + taper_nm)
        right = (wavelength > high - taper_nm) & (wavelength <= high)
        if left.any():
            x = (wavelength[left] - low) / taper_nm
            candidate[left] = weight * (0.5 - 0.5 * np.cos(np.pi * x))
        if right.any():
            x = (high - wavelength[right]) / taper_nm
            candidate[right] = weight * (0.5 - 0.5 * np.cos(np.pi * x))
        mask = np.maximum(mask, candidate)
    return mask


def build_band_masks(wavelength: np.ndarray, profile: str) -> np.ndarray:
    config = BAND_PROFILES[profile]
    masks = np.stack([interval_mask(wavelength, config[target]) for target in TARGETS])
    if np.any(masks.sum(axis=1) < 8):
        raise ValueError("A target band mask retained too few measured wavelengths")
    return masks.astype(np.float32)


def build_tissue_masks(data) -> tuple[np.ndarray, pd.DataFrame]:
    raw = data.images * data.image_std + data.image_mean
    raw = np.clip(raw.transpose(0, 2, 3, 1), 0.0, 1.0)
    masks = []
    rows = []
    for index, rgb in enumerate(raw):
        maximum = rgb.max(axis=2)
        minimum = rgb.min(axis=2)
        saturation = (maximum - minimum) / np.maximum(maximum, 1e-6)
        luminance = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        excess_green = 2.0 * rgb[:, :, 1] - rgb[:, :, 0] - rgb[:, :, 2]
        foreground = (maximum < 0.975) & (saturation > 0.055) & (excess_green > -0.12)
        if foreground.any():
            dark_cut = max(0.055, float(np.quantile(luminance[foreground], 0.04)))
        else:
            dark_cut = 0.055
        tissue = foreground & (luminance >= dark_cut)
        tissue = binary_opening(tissue, iterations=1)
        tissue = binary_closing(tissue, iterations=1)
        soft = gaussian_filter(tissue.astype(np.float32), sigma=0.9)
        soft = np.clip(soft, 0.0, 1.0)
        masks.append(soft[None, :, :])
        rows.append(
            {
                "sample_index": index,
                "sample_id": str(data.table.iloc[index]["sample_id"]),
                "tissue_fraction": float(tissue.mean()),
                "suppressed_fraction": float(1.0 - tissue.mean()),
                "dark_cut_luminance": dark_cut,
            }
        )
    return np.stack(masks).astype(np.float32), pd.DataFrame(rows)


def prepare_data(package_root: Path, ccf, baseline, noise_aware_spectral_channels):
    data, weather, weather_columns = baseline.prepare_data()
    _, raw_spectra, wavelength = ccf.load_spectra()
    if not np.allclose(wavelength, data.wavelength):
        raise ValueError("Wavelength axis mismatch")
    spectrum_rows = data.table["spectra_row"].to_numpy(int)
    data.spectra = noise_aware_spectral_channels(raw_spectra[spectrum_rows], data.wavelength)
    tissue_masks, mask_summary = build_tissue_masks(data)
    data.images = (data.images * tissue_masks).astype(np.float32)
    data.tissue_masks = tissue_masks
    return data, weather, weather_columns, mask_summary


class ReviewerTeaDataset(Dataset):
    def __init__(self, data, indices: np.ndarray, reliability: np.ndarray, augment: bool = False):
        self.data = data
        self.indices = np.asarray(indices, dtype=int)
        self.reliability = torch.from_numpy(reliability.astype(np.float32)).view(1, -1)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position: int):
        index = int(self.indices[position])
        image = torch.from_numpy(self.data.images[index].copy())
        tissue = torch.from_numpy(self.data.tissue_masks[index].copy())
        spectrum = torch.from_numpy(self.data.spectra[index].copy())
        context = torch.from_numpy(self.data.context[index].copy())
        target = torch.from_numpy(self.data.targets[index].copy())
        target_mask = torch.from_numpy(self.data.target_mask[index].astype(np.float32))
        if self.augment:
            if torch.rand(()) < 0.5:
                image = torch.flip(image, dims=[2]); tissue = torch.flip(tissue, dims=[2])
            if torch.rand(()) < 0.25:
                image = torch.flip(image, dims=[1]); tissue = torch.flip(tissue, dims=[1])
            image = image * (0.97 + 0.06 * torch.rand(()))
            image = image + torch.randn_like(image) * 0.008 * tissue
            spectrum = spectrum + torch.randn_like(spectrum) * 0.003 * self.reliability
        return image, spectrum, context, target, target_mask, tissue, index


class LiteratureBandDualExpert(nn.Module):
    def __init__(self, ccf, baseline, band_masks: np.ndarray):
        super().__init__()
        self.ccf_expert = ccf.CCFNet("image_spectra_fusion", 1)
        import train_iccfnet as iccf
        self.iccf_expert = iccf.ICCFNet(1)
        self.weather_encoder = nn.Sequential(nn.Linear(4, 16), nn.LayerNorm(16), nn.GELU(), nn.Dropout(0.15))
        self.caffeine_weather_residual = nn.Linear(16, 1)
        nn.init.zeros_(self.caffeine_weather_residual.weight)
        nn.init.zeros_(self.caffeine_weather_residual.bias)
        self.scale_raw = nn.Parameter(torch.zeros(5))
        self.bias = nn.Parameter(torch.zeros(5))
        self.register_buffer("target_band_masks", torch.from_numpy(band_masks).view(5, 1, -1))

    def target_spectrum(self, spectrum: torch.Tensor, target_index: int) -> torch.Tensor:
        return spectrum * self.target_band_masks[target_index].unsqueeze(0)

    def forward_target(self, image, spectrum, context, target_index: int):
        drying = context[:, :1]
        weather = context[:, 1:]
        masked_spectrum = self.target_spectrum(spectrum, target_index)
        if target_index in (0, 1, 4):
            ccf_mean, _ = self.ccf_expert(image, masked_spectrum, drying)
            value = ccf_mean[:, target_index]
            if target_index == 1:
                value = value + 0.20 * torch.tanh(
                    self.caffeine_weather_residual(self.weather_encoder(weather)).squeeze(1)
                )
        else:
            iccf_mean, _, _ = self.iccf_expert(image, masked_spectrum, drying)
            value = iccf_mean[:, target_index]
        scale = 1.0 + 0.10 * torch.tanh(self.scale_raw[target_index])
        return value * scale + self.bias[target_index]

    def forward(self, image, spectrum, context):
        drying = context[:, :1]
        weather = context[:, 1:]
        ccf_faa, gates_faa = self.ccf_expert(image, self.target_spectrum(spectrum, 0), drying)
        ccf_caf, gates_caf = self.ccf_expert(image, self.target_spectrum(spectrum, 1), drying)
        iccf_we, logvar_we, gates_we = self.iccf_expert(image, self.target_spectrum(spectrum, 2), drying)
        iccf_chl, logvar_chl, gates_chl = self.iccf_expert(image, self.target_spectrum(spectrum, 3), drying)
        ccf_tp, gates_tp = self.ccf_expert(image, self.target_spectrum(spectrum, 4), drying)
        caffeine = ccf_caf[:, 1] + 0.20 * torch.tanh(self.caffeine_weather_residual(self.weather_encoder(weather)).squeeze(1))
        routed = torch.stack([ccf_faa[:, 0], caffeine, iccf_we[:, 2], iccf_chl[:, 3], ccf_tp[:, 4]], dim=1)
        scale = 1.0 + 0.10 * torch.tanh(self.scale_raw).unsqueeze(0)
        output = routed * scale + self.bias.unsqueeze(0)
        logvar = torch.zeros_like(output)
        logvar[:, 2] = logvar_we[:, 2]
        logvar[:, 3] = logvar_chl[:, 3]
        selected_gates = torch.stack(
            [gates_faa[:, 0], gates_caf[:, 1], gates_we[:, 2], gates_chl[:, 3], gates_tp[:, 4]], dim=1
        )
        return output, logvar, {"selected_gates": selected_gates}


def initialize_model(package_root: Path, experiment: int, device, ccf, baseline, band_masks):
    source_dir = package_root / "Unified-CCF-iCCF-Net_spectral_reliability"
    checkpoint = torch.load(source_dir / f"unified_exp{experiment}.pt", map_location="cpu", weights_only=False)
    model = LiteratureBandDualExpert(ccf, baseline, band_masks)
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    allowed_missing = {"target_band_masks"}
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(device)


def parameter_groups(model: nn.Module):
    slow, medium, fast = [], [], []
    for name, parameter in model.named_parameters():
        if name.startswith("weather_encoder") or name.startswith("caffeine_weather_residual") or name in ("scale_raw", "bias"):
            fast.append(parameter)
        elif "heads" in name or "gates" in name or "fusion" in name or "cross_attention" in name:
            medium.append(parameter)
        else:
            slow.append(parameter)
    return [
        {"params": slow, "lr": 8e-6},
        {"params": medium, "lr": 4e-5},
        {"params": fast, "lr": 2e-4},
    ]


def make_loaders(data, seed, experiment, reliability, batch_size):
    groups = data.table["experiment"].to_numpy(int)
    validation = data.train_mask & (groups == experiment)
    fit = data.train_mask & ~validation
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(ReviewerTeaDataset(data, np.flatnonzero(fit), reliability, True), batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    val = DataLoader(ReviewerTeaDataset(data, np.flatnonzero(validation), reliability, False), batch_size=batch_size, shuffle=False, num_workers=0)
    all_loader = DataLoader(ReviewerTeaDataset(data, np.arange(len(data.table)), reliability, False), batch_size=batch_size, shuffle=False, num_workers=0)
    return train, val, all_loader, np.flatnonzero(validation)


def robustness_loss(model, image, spectrum, context, tissue, reference_mean):
    nuisance = image + torch.randn_like(image) * 0.18 * (1.0 - tissue)
    nuisance_mean, _, _ = model(nuisance, spectrum, context)
    shadow = nn.functional.smooth_l1_loss(nuisance_mean, reference_mean.detach())
    out_of_band_noise = torch.randn_like(spectrum) * 0.04
    spectral_mean, _, _ = model(image, spectrum + out_of_band_noise, context)
    spectral = nn.functional.smooth_l1_loss(spectral_mean, reference_mean.detach())
    return shadow, spectral


def evaluate(model, loader, baseline, device):
    model.eval(); total = 0.0; count = 0
    with torch.no_grad():
        for image, spectrum, context, target, mask, tissue, _ in loader:
            mean, logvar, _ = model(image.to(device), spectrum.to(device), context.to(device))
            loss = baseline.loss_function(mean, logvar, target.to(device), mask.to(device), model)
            total += float(loss.item()); count += 1
    return total / max(count, 1)


def predict(model, loader, data, device):
    mean = np.zeros((len(data.table), 5), np.float32)
    variance = np.zeros_like(mean)
    model.eval()
    with torch.no_grad():
        for image, spectrum, context, _, _, _, indices in loader:
            output, logvar, _ = model(image.to(device), spectrum.to(device), context.to(device))
            idx = indices.numpy(); mean[idx] = output.cpu().numpy(); variance[idx] = torch.exp(logvar).cpu().numpy()
    return mean * data.target_std + data.target_mean, variance * np.square(data.target_std)


def train_fold(args, data, reliability, band_masks, seed, experiment, output_dir, device, ccf, baseline):
    ccf.set_seed(seed)
    train_loader, validation_loader, all_loader, validation_indices = make_loaders(data, seed, experiment, reliability, ccf.BATCH_SIZE)
    model = initialize_model(args.package_root, experiment, device, ccf, baseline, band_masks)
    optimizer = torch.optim.AdamW(parameter_groups(model), weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4, min_lr=2e-6)
    best_score = float("inf"); best_epoch = 0; stale = 0; best_state = None; history = []
    for epoch in range(1, args.max_epochs + 1):
        model.train(); train_total = 0.0; batches = 0
        for image, spectrum, context, target, mask, tissue, _ in train_loader:
            image = image.to(device); spectrum = spectrum.to(device); context = context.to(device)
            target = target.to(device); mask = mask.to(device); tissue = tissue.to(device)
            optimizer.zero_grad(set_to_none=True)
            mean, logvar, _ = model(image, spectrum, context)
            supervised = baseline.loss_function(mean, logvar, target, mask, model)
            shadow, spectral = robustness_loss(model, image, spectrum, context, tissue, mean)
            loss = supervised + SHADOW_INVARIANCE_WEIGHT * shadow + SPECTRAL_INVARIANCE_WEIGHT * spectral
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 3.0); optimizer.step()
            train_total += float(loss.item()); batches += 1
        validation_loss = evaluate(model, validation_loader, baseline, device)
        scheduler.step(validation_loss)
        history.append({
            "epoch": epoch,
            "train_loss": train_total / max(batches, 1),
            "validation_loss": validation_loss,
            "lr_slow": optimizer.param_groups[0]["lr"],
            "lr_medium": optimizer.param_groups[1]["lr"],
            "lr_fast": optimizer.param_groups[2]["lr"],
        })
        if validation_loss < best_score - 1e-5:
            best_score = validation_loss; best_epoch = epoch; stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    mean, variance = predict(model, all_loader, data, device)
    torch.save(
        {
            "state_dict": best_state,
            "seed": seed,
            "validation_experiment": experiment,
            "best_epoch": best_epoch,
            "best_validation_loss": best_score,
            "band_profile": args.profile,
            "target_band_intervals_nm": BAND_PROFILES[args.profile],
            "shadow_invariance_weight": SHADOW_INVARIANCE_WEIGHT,
            "spectral_invariance_weight": SPECTRAL_INVARIANCE_WEIGHT,
            "wavelength_points": int(data.wavelength.size),
        },
        output_dir / f"unified_exp{experiment}.pt",
    )
    pd.DataFrame(history).to_csv(output_dir / f"training_history_exp{experiment}.csv", index=False)
    print(f"profile={args.profile} fold={experiment} best_epoch={best_epoch} val={best_score:.6f}", flush=True)
    return mean, variance, validation_indices, best_score


def load_fold(args, data, reliability, band_masks, seed, experiment, output_dir, device, ccf, baseline):
    _, _, all_loader, validation_indices = make_loaders(data, seed, experiment, reliability, ccf.BATCH_SIZE)
    checkpoint = torch.load(output_dir / f"unified_exp{experiment}.pt", map_location="cpu", weights_only=False)
    model = LiteratureBandDualExpert(ccf, baseline, band_masks)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    mean, variance = predict(model, all_loader, data, device)
    return mean, variance, validation_indices, float(checkpoint["best_validation_loss"])


def run(args):
    package_root = args.package_root
    ccf, baseline, postprocess, noise_aware_spectral_channels = configure_imports(package_root)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}; profile={args.profile}; output={output_dir}", flush=True)
    data, weather, weather_columns, mask_summary = prepare_data(package_root, ccf, baseline, noise_aware_spectral_channels)
    reliability = np.ones_like(data.wavelength, dtype=np.float32)
    band_masks = build_band_masks(data.wavelength, args.profile)
    mask_summary.to_csv(output_dir / "image_tissue_mask_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"wavelength_nm": data.wavelength, **{target: band_masks[i] for i, target in enumerate(TARGETS)}}).to_csv(output_dir / "target_band_masks.csv", index=False)
    weather.to_csv(output_dir / "compressed_weather_by_experiment.csv", index=False, encoding="utf-8-sig")
    outputs = []
    selected = [item for item in FOLDS if item[1] in args.folds]
    for seed, experiment in selected:
        checkpoint = output_dir / f"unified_exp{experiment}.pt"
        if checkpoint.exists() and not args.force:
            outputs.append(load_fold(args, data, reliability, band_masks, seed, experiment, output_dir, device, ccf, baseline))
        else:
            outputs.append(train_fold(args, data, reliability, band_masks, seed, experiment, output_dir, device, ccf, baseline))
    np.savez_compressed(
        output_dir / "raw_four_fold_predictions.npz",
        fold_predictions=np.stack([item[0] for item in outputs]),
        fold_variances=np.stack([item[1] for item in outputs]),
        fold_indices=np.stack([item[2] for item in outputs]),
        truth=data.targets * data.target_std + data.target_mean,
        test_mask=data.test_mask,
        experiment=data.table["experiment"].to_numpy(int),
        sample_id=data.table["sample_id"].astype(str).to_numpy(),
    )
    pd.DataFrame([{"profile": args.profile, "fold": exp, "best_validation_loss": item[3]} for item, (_, exp) in zip(outputs, selected)]).to_csv(output_dir / "validation_summary.csv", index=False)
    config = {
        "algorithm": "CCF-iCCF-Net reviewer revision: literature-guided target-specific spectral bands and shadow-robust image input",
        "profile": args.profile,
        "target_band_intervals_nm": BAND_PROFILES[args.profile],
        "spectral_range_nm": [float(data.wavelength.min()), float(data.wavelength.max())],
        "spectral_channels": ["smoothed SNV", "first derivative", "second derivative"],
        "image_preprocessing": "foreground tissue mask with darkest 4% tissue candidate suppression; excluded pixels set to training mean",
        "robustness": {
            "shadow_nuisance_amplitude": 0.18,
            "shadow_invariance_weight": SHADOW_INVARIANCE_WEIGHT,
            "spectral_invariance_weight": SPECTRAL_INVARIANCE_WEIGHT,
        },
        "selection": "candidate profiles compared using leave-one-experiment validation only; prediction labels not used for profile selection",
        "folds": [exp for _, exp in selected],
        "weather_features": weather_columns,
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    if len(selected) == len(FOLDS) and not args.skip_postprocess:
        postprocess.OUT = output_dir
        postprocess.main()
    print("reviewer-revision training complete", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=DEFAULT_PACKAGE_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--profile", choices=sorted(BAND_PROFILES), default="balanced")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--max-epochs", type=int, default=70)
    parser.add_argument("--patience", type=int, default=14)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-postprocess", action="store_true")
    args = parser.parse_args()
    if args.package_root is None:
        parser.error("--package-root is required when the script is outside the CCF-iCCF-Net folder")
    args.package_root = args.package_root.resolve()
    if args.output_dir is None:
        args.output_dir = args.package_root / f"Unified-CCF-iCCF-Net_literature_bands_shadow_{args.profile}"
    else:
        args.output_dir = args.output_dir.resolve()
    return args


if __name__ == "__main__":
    run(parse_args())





