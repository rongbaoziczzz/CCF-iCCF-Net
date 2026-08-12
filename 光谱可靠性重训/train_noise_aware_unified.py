# -*- coding: utf-8 -*-
"""Retrain CCF-iCCF with noise-aware spectral preprocessing and robustness."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from spectral_reliability import (
    noise_aware_spectral_channels,
    spectral_reliability_weights,
)


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
MODEL_ROOT = PACKAGE_ROOT
CODE_DIR = PACKAGE_ROOT / "CCF-iCCF模型" / "01_核心代码"
BASELINE_DIR = PACKAGE_ROOT / "Unified-CCF-iCCF-Net_400_1000nm"
DEFAULT_OUT = PACKAGE_ROOT / "Unified-CCF-iCCF-Net_spectral_reliability"
sys.path.insert(0, str(CODE_DIR))

import postprocess_unified_dual_expert as postprocess
import train_ccf_net_pytorch as ccf
import train_unified_dual_expert as baseline


UnifiedDualExpert = baseline.UnifiedDualExpert
FOLDS = baseline.FOLDS
EDGE_INVARIANCE_WEIGHT = 0.10
EDGE_PERTURBATION_SCALE = 0.035
WEIGHT_DECAY = 6e-4


def repository_output_path(value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        raise ValueError("--output-dir must be a repository-relative path")
    resolved = (PACKAGE_ROOT / candidate).resolve()
    try:
        resolved.relative_to(PACKAGE_ROOT)
    except ValueError as error:
        raise ValueError("--output-dir must remain inside the repository") from error
    return resolved


def prepare_data():
    data, weather, weather_columns = baseline.prepare_data()
    _, raw_spectra, wavelength = ccf.load_spectra()
    if not np.allclose(wavelength, data.wavelength):
        raise ValueError("Wavelength axis changed between data-loading passes")
    spectrum_rows = data.table["spectra_row"].to_numpy(int)
    data.spectra = noise_aware_spectral_channels(
        raw_spectra[spectrum_rows], data.wavelength
    )
    return data, weather, weather_columns


class NoiseAwareTeaDataset(Dataset):
    def __init__(self, data, indices: np.ndarray, augment: bool = False):
        self.data = data
        self.indices = np.asarray(indices, dtype=int)
        self.augment = augment
        self.reliability = torch.from_numpy(
            spectral_reliability_weights(data.wavelength)
        ).view(1, -1)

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
            image = image * (0.96 + 0.08 * torch.rand(()))
            image = image + torch.randn_like(image) * 0.01
            spectrum = spectrum + torch.randn_like(spectrum) * 0.004 * self.reliability
        return image, spectrum, context, target, mask, idx


def make_loaders(data, seed: int, experiment: int):
    groups = data.table["experiment"].to_numpy(int)
    validation_mask = data.train_mask & (groups == experiment)
    fit_mask = data.train_mask & ~validation_mask
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        NoiseAwareTeaDataset(data, np.flatnonzero(fit_mask), augment=True),
        batch_size=ccf.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    validation_loader = DataLoader(
        NoiseAwareTeaDataset(data, np.flatnonzero(validation_mask), augment=False),
        batch_size=ccf.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    all_loader = DataLoader(
        NoiseAwareTeaDataset(data, np.arange(len(data.table)), augment=False),
        batch_size=ccf.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, validation_loader, all_loader, np.flatnonzero(validation_mask)


def edge_noise_profile(data, device: torch.device) -> torch.Tensor:
    weights = spectral_reliability_weights(data.wavelength)
    return torch.from_numpy((1.0 - weights) * EDGE_PERTURBATION_SCALE).to(device).view(1, 1, -1)


def deterministic_edge_perturbation(data, device: torch.device) -> torch.Tensor:
    positions = torch.arange(len(data.wavelength), device=device, dtype=torch.float32)
    pattern = torch.sin(positions * 1.713) + 0.5 * torch.sin(positions * 0.371)
    pattern = pattern / pattern.abs().max().clamp_min(1e-6)
    channel_scale = torch.tensor([0.75, 1.0, 1.0], device=device).view(1, 3, 1)
    return edge_noise_profile(data, device) * pattern.view(1, 1, -1) * channel_scale


def initialize_model(experiment: int, device: torch.device) -> UnifiedDualExpert:
    checkpoint = torch.load(
        BASELINE_DIR / f"unified_exp{experiment}.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = UnifiedDualExpert()
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device)


def parameter_groups(model: nn.Module):
    slow, medium, fast = [], [], []
    for name, parameter in model.named_parameters():
        if (
            name.startswith("weather_encoder")
            or name.startswith("caffeine_weather_residual")
            or name in ("scale_raw", "bias")
        ):
            fast.append(parameter)
        elif (
            "spectral" in name
            or "heads" in name
            or "gates" in name
            or "fusion" in name
            or "cross_attention" in name
        ):
            medium.append(parameter)
        else:
            slow.append(parameter)
    return [
        {"params": slow, "lr": 2e-5},
        {"params": medium, "lr": 8e-5},
        {"params": fast, "lr": 2e-4},
    ]


def evaluate(model, loader, data, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_sensitivity = 0.0
    count = 0
    perturbation = deterministic_edge_perturbation(data, device)
    with torch.no_grad():
        for image, spectrum, context, target, mask, _ in loader:
            image = image.to(device)
            spectrum = spectrum.to(device)
            context = context.to(device)
            target = target.to(device)
            mask = mask.to(device)
            mean, logvar, _ = model(image, spectrum, context)
            perturbed_mean, _, _ = model(image, spectrum + perturbation, context)
            total_loss += float(
                baseline.loss_function(mean, logvar, target, mask, model).item()
            )
            total_sensitivity += float(
                nn.functional.smooth_l1_loss(perturbed_mean, mean).item()
            )
            count += 1
    return total_loss / max(count, 1), total_sensitivity / max(count, 1)


def predict(model, loader, data, device: torch.device):
    return baseline.predict(model, loader, data, device)


def train_fold(
    data,
    seed: int,
    experiment: int,
    device: torch.device,
    output_dir: Path,
    max_epochs: int,
    patience: int,
):
    ccf.set_seed(seed)
    train_loader, validation_loader, all_loader, validation_indices = make_loaders(
        data, seed, experiment
    )
    model = initialize_model(experiment, device)
    optimizer = torch.optim.AdamW(parameter_groups(model), weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6, min_lr=5e-6
    )
    edge_scale = edge_noise_profile(data, device)
    best_score = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total, count = 0.0, 0
        for image, spectrum, context, target, mask, _ in train_loader:
            image = image.to(device)
            spectrum = spectrum.to(device)
            context = context.to(device)
            target = target.to(device)
            mask = mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            mean, logvar, _ = model(image, spectrum, context)
            random_edge_noise = torch.randn_like(spectrum) * edge_scale
            noisy_mean, _, _ = model(image, spectrum + random_edge_noise, context)
            supervised = baseline.loss_function(mean, logvar, target, mask, model)
            invariance = nn.functional.smooth_l1_loss(noisy_mean, mean.detach())
            loss = supervised + EDGE_INVARIANCE_WEIGHT * invariance
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            total += float(loss.item())
            count += 1

        validation_loss, edge_sensitivity = evaluate(
            model, validation_loader, data, device
        )
        selection_score = validation_loss + EDGE_INVARIANCE_WEIGHT * edge_sensitivity
        scheduler.step(selection_score)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / max(count, 1),
                "validation_loss": validation_loss,
                "validation_edge_sensitivity": edge_sensitivity,
                "selection_score": selection_score,
                "lr_slow": optimizer.param_groups[0]["lr"],
                "lr_medium": optimizer.param_groups[1]["lr"],
                "lr_fast": optimizer.param_groups[2]["lr"],
            }
        )
        if selection_score < best_score - 1e-5:
            best_score = selection_score
            best_epoch = epoch
            stale = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"fold={experiment} epoch={epoch} val={validation_loss:.4f} "
                f"edge={edge_sensitivity:.6f} score={selection_score:.4f}",
                flush=True,
            )
        if stale >= patience:
            break

    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for fold {experiment}")
    model.load_state_dict(best_state)
    mean, variance = predict(model, all_loader, data, device)
    torch.save(
        {
            "state_dict": best_state,
            "seed": seed,
            "validation_experiment": experiment,
            "best_epoch": best_epoch,
            "best_selection_score": best_score,
            "wavelength_filter_nm": [400.0, 1000.0],
            "wavelength_points": int(data.wavelength.size),
            "spectral_preprocessing": "triangular smoothing + SNV/derivatives + reliability weighting",
            "edge_invariance_weight": EDGE_INVARIANCE_WEIGHT,
            "edge_perturbation_scale": EDGE_PERTURBATION_SCALE,
        },
        output_dir / f"unified_exp{experiment}.pt",
    )
    pd.DataFrame(history).to_csv(
        output_dir / f"training_history_exp{experiment}.csv", index=False
    )
    print(
        f"noise-aware fold={experiment} best_epoch={best_epoch} score={best_score:.4f}",
        flush=True,
    )
    return mean, variance, validation_indices


def load_fold(data, seed, experiment, device, output_dir):
    _, _, all_loader, validation_indices = make_loaders(data, seed, experiment)
    checkpoint = torch.load(
        output_dir / f"unified_exp{experiment}.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = UnifiedDualExpert()
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    mean, variance = predict(model, all_loader, data, device)
    return mean, variance, validation_indices


def run(args) -> None:
    output_dir = repository_output_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}; output={output_dir}", flush=True)
    data, weather, weather_columns = prepare_data()
    weather.to_csv(
        output_dir / "compressed_weather_by_experiment.csv",
        index=False,
        encoding="utf-8-sig",
    )
    selected_folds = [item for item in FOLDS if item[1] in args.folds]
    outputs = []
    for seed, experiment in selected_folds:
        checkpoint = output_dir / f"unified_exp{experiment}.pt"
        if checkpoint.exists() and not args.force:
            outputs.append(load_fold(data, seed, experiment, device, output_dir))
            print(f"loaded existing fold={experiment}", flush=True)
        else:
            outputs.append(
                train_fold(
                    data,
                    seed,
                    experiment,
                    device,
                    output_dir,
                    args.max_epochs,
                    args.patience,
                )
            )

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
    config = {
        "algorithm": "Unified CCF-iCCF-Net with noise-aware spectral reliability",
        "initialization": "fold-matched baseline unified checkpoints",
        "joint_fine_tuning": True,
        "folds": [experiment for _, experiment in selected_folds],
        "spectral_preprocessing": {
            "range_nm": [400.0, 1000.0],
            "smoothing": "31-point symmetric triangular filter",
            "channels": ["SNV", "first derivative", "second derivative"],
            "reliability_high_weight_nm": [[500.0, 600.0], [670.0, 730.0]],
            "downweighted_edge_nm": [[400.0, 500.0], [900.0, 1000.0]],
            "minimum_edge_weight": 0.18,
        },
        "robustness": {
            "edge_perturbation_scale": EDGE_PERTURBATION_SCALE,
            "edge_invariance_weight": EDGE_INVARIANCE_WEIGHT,
        },
        "cold_hot_handling": "independent rows; same fold; pooled Rp; no averaging",
        "test_label_selection": False,
        "weather_features": weather_columns,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not args.skip_postprocess and len(selected_folds) == len(FOLDS):
        postprocess.OUT = output_dir
        postprocess.main()
    print("noise-aware retraining complete", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=DEFAULT_OUT.name)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-postprocess", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
