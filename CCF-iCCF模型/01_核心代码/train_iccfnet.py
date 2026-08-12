# -*- coding: utf-8 -*-
"""Train the proposed iCCF-Net with TCN, bypass experts and uncertainty heads."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

import train_ccf_net_pytorch as ccf


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "iCCF-Net_400_1000nm"
FOLDS = ((42, 1), (77, 2), (123, 3), (202, 4))
MAX_EPOCHS = 200
PATIENCE = 28
LEARNING_RATE = 6e-4
WEIGHT_DECAY = 6e-4
MODALITY_DROPOUT = 0.15


class TCNResidual(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels), nn.GELU(), nn.Dropout(0.10),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels), ccf.SE1D(channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.body(x))


class SpectralTCNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(3, 16, 11, stride=4, padding=5, bias=False), nn.BatchNorm1d(16), nn.GELU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2, bias=False), nn.BatchNorm1d(32), nn.GELU(),
            TCNResidual(32, 1), TCNResidual(32, 2), TCNResidual(32, 4),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(32, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20))

    def forward(self, x):
        return self.proj(self.features(x))


def uncertainty_head(in_dim: int):
    return nn.Sequential(nn.Linear(in_dim, 24), nn.GELU(), nn.Dropout(0.20), nn.Linear(24, 2))


class ICCFNet(nn.Module):
    def __init__(self, context_dim: int):
        super().__init__()
        self.image_encoder = ccf.ImageEncoder(32)
        self.spectral_encoder = SpectralTCNEncoder()
        self.context_encoder = ccf.ContextEncoder(context_dim, 16)
        self.image_token = nn.Sequential(nn.Linear(32, 40), nn.LayerNorm(40), nn.GELU())
        self.spectral_token = nn.Sequential(nn.Linear(32, 40), nn.LayerNorm(40), nn.GELU())
        self.cross_attention = nn.MultiheadAttention(40, num_heads=4, dropout=0.10, batch_first=True)
        self.image_heads = nn.ModuleList([uncertainty_head(48) for _ in ccf.TARGET_IDS])
        self.spectral_heads = nn.ModuleList([uncertainty_head(48) for _ in ccf.TARGET_IDS])
        self.fusion_heads = nn.ModuleList([uncertainty_head(96) for _ in ccf.TARGET_IDS])
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(80, 48), nn.GELU(), nn.Dropout(0.20), nn.Linear(48, 3))
            for _ in ccf.TARGET_IDS
        ])

    def forward(self, image, spectrum, context):
        image_feature = self.image_encoder(image)
        spectral_feature = self.spectral_encoder(spectrum)
        context_feature = self.context_encoder(context)
        if self.training:
            keep = torch.rand((image_feature.shape[0], 2), device=image_feature.device) > MODALITY_DROPOUT
            missing_both = ~keep.any(dim=1)
            keep[missing_both, torch.randint(0, 2, (int(missing_both.sum()),), device=keep.device)] = True
            image_feature = image_feature * keep[:, 0:1].to(image_feature.dtype)
            spectral_feature = spectral_feature * keep[:, 1:2].to(spectral_feature.dtype)

        image_token = self.image_token(image_feature)
        spectral_token = self.spectral_token(spectral_feature)
        tokens = torch.stack([image_token, spectral_token], dim=1)
        reversed_tokens = torch.flip(tokens, dims=[1])
        attended, _ = self.cross_attention(tokens, reversed_tokens, reversed_tokens, need_weights=False)
        gate_input = torch.cat([image_feature, spectral_feature, context_feature], dim=1)
        image_input = torch.cat([image_feature, context_feature], dim=1)
        spectral_input = torch.cat([spectral_feature, context_feature], dim=1)
        fusion_input = torch.cat([attended.flatten(1), context_feature], dim=1)

        means, variances, gates = [], [], []
        for target_idx in range(len(ccf.TARGET_IDS)):
            image_out = self.image_heads[target_idx](image_input)
            spectral_out = self.spectral_heads[target_idx](spectral_input)
            fusion_out = self.fusion_heads[target_idx](fusion_input)
            expert = torch.stack([image_out, spectral_out, fusion_out], dim=1)
            gate = torch.softmax(self.gates[target_idx](gate_input), dim=1)
            expert_mean = expert[:, :, 0]
            expert_var = torch.exp(expert[:, :, 1].clamp(-5.0, 3.0))
            mean = torch.sum(gate * expert_mean, dim=1)
            variance = torch.sum(gate * (expert_var + expert_mean.square()), dim=1) - mean.square()
            means.append(mean); variances.append(variance.clamp_min(1e-5)); gates.append(gate)
        return torch.stack(means, dim=1), torch.log(torch.stack(variances, dim=1)), torch.stack(gates, dim=1)


def loss_function(mean, logvar, target, mask, gates):
    logvar = logvar.clamp(-5.0, 3.0)
    weights = mean.new_tensor(ccf.FUSION_POINT_WEIGHTS).unsqueeze(0)
    effective = mask * weights
    nll = 0.5 * (torch.exp(-logvar) * (target - mean).square() + logvar)
    nll = torch.sum(nll * effective) / effective.sum().clamp_min(1.0)
    smooth = nn.functional.smooth_l1_loss(mean, target, reduction="none")
    smooth = torch.sum(smooth * effective) / effective.sum().clamp_min(1.0)
    ccc_terms = []
    for target_idx in range(mean.shape[1]):
        valid = mask[:, target_idx] > 0.5
        if int(valid.sum()) < 4:
            continue
        pred = mean[valid, target_idx]; truth = target[valid, target_idx]
        covariance = torch.mean((pred - pred.mean()) * (truth - truth.mean()))
        denominator = pred.var(unbiased=False) + truth.var(unbiased=False) + (pred.mean() - truth.mean()).square()
        ccc_terms.append(1.0 - (2.0 * covariance / denominator.clamp_min(1e-6)).clamp(-1.0, 1.0))
    ccc_loss = torch.stack(ccc_terms).mean() if ccc_terms else mean.new_zeros(())
    entropy_regularizer = torch.mean(torch.sum(gates * torch.log(gates.clamp_min(1e-6)), dim=2))
    return nll + 0.25 * smooth + 0.10 * ccc_loss + 0.005 * entropy_regularizer


def make_loaders(data, seed, validation_experiment):
    experiment = data.table["experiment"].to_numpy(int)
    validation = data.train_mask & (experiment == validation_experiment)
    fit = data.train_mask & ~validation
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(ccf.TeaDataset(data, np.flatnonzero(fit), augment=True), batch_size=ccf.BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(ccf.TeaDataset(data, np.flatnonzero(validation), augment=False), batch_size=ccf.BATCH_SIZE, shuffle=False, num_workers=0)
    all_loader = DataLoader(ccf.TeaDataset(data, np.arange(len(data.table)), augment=False), batch_size=ccf.BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, val_loader, all_loader, np.flatnonzero(validation)


def evaluate(model, loader, device):
    model.eval(); total, count = 0.0, 0
    with torch.no_grad():
        for image, spectrum, context, target, mask, _ in loader:
            mean, logvar, gates = model(image.to(device), spectrum.to(device), context.to(device))
            total += float(loss_function(mean, logvar, target.to(device), mask.to(device), gates).item()); count += 1
    return total / max(count, 1)


def predict(model, loader, data, device):
    mean = np.zeros((len(data.table), len(ccf.TARGET_IDS)), np.float32)
    variance = np.zeros_like(mean)
    gates = np.zeros((len(data.table), len(ccf.TARGET_IDS), 3), np.float32)
    model.eval()
    with torch.no_grad():
        for image, spectrum, context, _, _, indices in loader:
            output, logvar, gate = model(image.to(device), spectrum.to(device), context.to(device))
            idx = indices.numpy(); mean[idx] = output.cpu().numpy(); variance[idx] = torch.exp(logvar).cpu().numpy(); gates[idx] = gate.cpu().numpy()
    mean = mean * data.target_std + data.target_mean
    variance = variance * np.square(data.target_std)
    return mean, variance, gates


def train_fold(data, seed, experiment, device):
    ccf.set_seed(seed)
    train_loader, val_loader, all_loader, validation_indices = make_loaders(data, seed, experiment)
    model = ICCFNet(data.context.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.55, patience=10, min_lr=2e-5)
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); train_total, count = 0.0, 0
        for image, spectrum, context, target, mask, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            mean, logvar, gates = model(image.to(device), spectrum.to(device), context.to(device))
            loss = loss_function(mean, logvar, target.to(device), mask.to(device), gates)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 3.0); optimizer.step()
            train_total += float(loss.item()); count += 1
        val_loss = evaluate(model, val_loader, device)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_total / max(count, 1), "validation_loss": val_loss, "learning_rate": optimizer.param_groups[0]["lr"]})
        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    mean, variance, gates = predict(model, all_loader, data, device)
    checkpoint = {"state_dict": best_state, "seed": seed, "validation_experiment": experiment, "best_epoch": best_epoch, "best_validation_loss": best_loss, "context_dim": int(data.context.shape[1]), "wavelength_filter_nm": [ccf.WAVELENGTH_MIN_NM, ccf.WAVELENGTH_MAX_NM], "wavelength_points": int(data.wavelength.size)}
    torch.save(checkpoint, OUT / f"iccfnet_exp{experiment}.pt")
    pd.DataFrame(history).to_csv(OUT / f"training_history_exp{experiment}.csv", index=False)
    print(f"iCCF fold experiment={experiment} best_epoch={best_epoch} val={best_loss:.4f}", flush=True)
    return mean, variance, gates, validation_indices


def load_fold(data, seed, experiment, device):
    _, _, all_loader, validation_indices = make_loaders(data, seed, experiment)
    checkpoint = torch.load(OUT / f"iccfnet_exp{experiment}.pt", map_location="cpu", weights_only=False)
    model = ICCFNet(data.context.shape[1]); model.load_state_dict(checkpoint["state_dict"]); model.to(device)
    mean, variance, gates = predict(model, all_loader, data, device)
    print(f"iCCF fold experiment={experiment} best_epoch={checkpoint['best_epoch']} source=checkpoint", flush=True)
    return mean, variance, gates, validation_indices


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = ccf.prepare_data()
    outputs = []
    for seed, experiment in FOLDS:
        path = OUT / f"iccfnet_exp{experiment}.pt"
        outputs.append(load_fold(data, seed, experiment, device) if path.exists() else train_fold(data, seed, experiment, device))
    np.savez_compressed(
        OUT / "raw_four_fold_predictions.npz",
        fold_predictions=np.stack([item[0] for item in outputs]),
        fold_variances=np.stack([item[1] for item in outputs]),
        fold_gates=np.stack([item[2] for item in outputs]),
        fold_indices=np.stack([item[3] for item in outputs]),
        truth=data.targets * data.target_std + data.target_mean,
        test_mask=data.test_mask,
        experiment=data.table["experiment"].to_numpy(int),
        sample_id=data.table["sample_id"].astype(str).to_numpy(),
    )
    config = {
        "algorithm": "iCCF-Net",
        "implemented_ideas": ["spectral dilated TCN", "gated cross-attention", "image/spectral bypass experts", "modality dropout", "heteroscedastic mean and uncertainty output", "multi-task NLL+SmoothL1+CCC"],
        "inputs": "image + SNV/derivative spectrum + drying code, matching original CCF-Net",
        "spectral_input": {"configured_range_nm": [ccf.WAVELENGTH_MIN_NM, ccf.WAVELENGTH_MAX_NM], "inclusive": True, "measured_points": int(data.wavelength.size), "measured_min_nm": float(data.wavelength.min()), "measured_max_nm": float(data.wavelength.max())},
        "folds": [{"seed": seed, "validation_experiment": experiment} for seed, experiment in FOLDS],
        "cold_hot_handling": "independent rows; same fold; pooled Rp; no averaging",
        "test_label_selection": False,
    }
    (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("raw iCCF predictions saved", flush=True)


if __name__ == "__main__":
    main()
