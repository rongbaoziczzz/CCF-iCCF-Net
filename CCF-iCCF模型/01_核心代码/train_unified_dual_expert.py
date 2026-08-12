# -*- coding: utf-8 -*-
"""Jointly fine-tune a unified CCF/iCCF fixed-task dual-expert model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

import train_ccf_net_pytorch as ccf
import train_iccfnet as iccf


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Unified-CCF-iCCF-Net_400_1000nm"
FOLDS = ((42, 1), (77, 2), (123, 3), (202, 4))
MAX_EPOCHS = 120
PATIENCE = 22
WEIGHT_DECAY = 6e-4


def compressed_weather():
    frame = pd.read_excel(ROOT / "数据" / "天气.xlsx")
    frame = frame.rename(columns={frame.columns[0]: "date", frame.columns[1]: "temp_high", frame.columns[2]: "temp_low", frame.columns[3]: "temp_range", frame.columns[4]: "day_weather", frame.columns[5]: "night_weather"})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in ("temp_high", "temp_low", "temp_range"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["mean_temperature"] = 0.5 * (frame["temp_high"] + frame["temp_low"])
    frame["rain"] = (frame["day_weather"].astype(str).str.contains("雨") | frame["night_weather"].astype(str).str.contains("雨")).astype(float)
    frame["sunny"] = frame["day_weather"].astype(str).str.contains("晴").astype(float)
    rows = []
    for experiment, date_text in ccf.EXPERIMENT_TO_DATE.items():
        end = pd.to_datetime(date_text)
        window = frame[(frame["date"] >= end - pd.Timedelta(days=6)) & (frame["date"] <= end)]
        rows.append({"experiment": experiment, "mean_temperature_7d": window["mean_temperature"].mean(), "diurnal_range_7d": window["temp_range"].mean(), "rain_fraction_7d": window["rain"].mean(), "sunny_fraction_7d": window["sunny"].mean()})
    return pd.DataFrame(rows)


def prepare_data():
    data = ccf.prepare_data()
    weather = compressed_weather(); columns = [column for column in weather.columns if column != "experiment"]
    table = data.table.copy(); table["_order"] = np.arange(len(table))
    table = table.merge(weather, on="experiment", how="left", sort=False).sort_values("_order").drop(columns="_order").reset_index(drop=True)
    scaler = StandardScaler().fit(table.loc[data.train_mask, columns])
    weather_context = scaler.transform(table[columns]).astype(np.float32)
    context = np.concatenate([data.context, weather_context], axis=1)
    prepared = ccf.PreparedData(table, data.images, data.spectra, context, data.targets, data.target_mask, data.train_mask, data.test_mask, data.target_mean, data.target_std, data.image_mean, data.image_std, data.context_scaler, data.wavelength, ["drying_code", *columns])
    return prepared, weather, columns


class UnifiedDualExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.ccf_expert = ccf.CCFNet("image_spectra_fusion", 1)
        self.iccf_expert = iccf.ICCFNet(1)
        self.weather_encoder = nn.Sequential(nn.Linear(4, 16), nn.LayerNorm(16), nn.GELU(), nn.Dropout(0.15))
        self.caffeine_weather_residual = nn.Linear(16, 1)
        nn.init.zeros_(self.caffeine_weather_residual.weight); nn.init.zeros_(self.caffeine_weather_residual.bias)
        self.scale_raw = nn.Parameter(torch.zeros(5))
        self.bias = nn.Parameter(torch.zeros(5))

    def forward(self, image, spectrum, context):
        drying = context[:, :1]; weather = context[:, 1:]
        ccf_mean, ccf_gates = self.ccf_expert(image, spectrum, drying)
        iccf_mean, iccf_logvar, iccf_gates = self.iccf_expert(image, spectrum, drying)
        caffeine = ccf_mean[:, 1] + 0.20 * torch.tanh(self.caffeine_weather_residual(self.weather_encoder(weather)).squeeze(1))
        routed = torch.stack([ccf_mean[:, 0], caffeine, iccf_mean[:, 2], iccf_mean[:, 3], ccf_mean[:, 4]], dim=1)
        scale = 1.0 + 0.10 * torch.tanh(self.scale_raw).unsqueeze(0)
        output = routed * scale + self.bias.unsqueeze(0)
        logvar = torch.zeros_like(output)
        logvar[:, 2] = iccf_logvar[:, 2]; logvar[:, 3] = iccf_logvar[:, 3]
        return output, logvar, {"ccf_gates": ccf_gates, "iccf_gates": iccf_gates}


def ccf_checkpoint(experiment):
    ccf_dir = ROOT / "光谱+图像" / "CCF-Net_光谱图像融合_冷热联合结果_400_1000nm"
    if experiment in (1, 2, 3):
        seed = dict((exp, seed) for seed, exp in FOLDS)[experiment]
        return ccf_dir / f"ccfnet_seed_{seed}.pt"
    return ccf_dir / "ccfnet_oof_exp4" / "image_spectra_fusion" / "ccfnet_seed_1001.pt"


def initialize_model(experiment, device):
    model = UnifiedDualExpert()
    ccf_state = torch.load(ccf_checkpoint(experiment), map_location="cpu", weights_only=False)["state_dict"]
    iccf_state = torch.load(ROOT / "iCCF-Net_400_1000nm" / f"iccfnet_exp{experiment}.pt", map_location="cpu", weights_only=False)["state_dict"]
    model.ccf_expert.load_state_dict(ccf_state); model.iccf_expert.load_state_dict(iccf_state)
    return model.to(device)


def make_loaders(data, seed, experiment):
    groups = data.table["experiment"].to_numpy(int)
    validation = data.train_mask & (groups == experiment); fit = data.train_mask & ~validation
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(ccf.TeaDataset(data, np.flatnonzero(fit), augment=True), batch_size=ccf.BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
    val = DataLoader(ccf.TeaDataset(data, np.flatnonzero(validation), augment=False), batch_size=ccf.BATCH_SIZE, shuffle=False, num_workers=0)
    all_loader = DataLoader(ccf.TeaDataset(data, np.arange(len(data.table)), augment=False), batch_size=ccf.BATCH_SIZE, shuffle=False, num_workers=0)
    return train, val, all_loader, np.flatnonzero(validation)


def loss_function(mean, logvar, target, mask, model):
    weights = mean.new_tensor(ccf.FUSION_POINT_WEIGHTS).unsqueeze(0); effective = mask * weights
    smooth = nn.functional.smooth_l1_loss(mean, target, reduction="none")
    smooth = torch.sum(smooth * effective) / effective.sum().clamp_min(1.0)
    ccc_terms = []
    for target_idx in range(mean.shape[1]):
        valid = mask[:, target_idx] > 0.5
        if int(valid.sum()) >= 4:
            pred, truth = mean[valid, target_idx], target[valid, target_idx]
            covariance = torch.mean((pred - pred.mean()) * (truth - truth.mean()))
            denominator = pred.var(unbiased=False) + truth.var(unbiased=False) + (pred.mean() - truth.mean()).square()
            ccc_terms.append(1.0 - (2.0 * covariance / denominator.clamp_min(1e-6)).clamp(-1.0, 1.0))
    ccc_loss = torch.stack(ccc_terms).mean() if ccc_terms else mean.new_zeros(())
    selected = mask[:, 2:4]
    nll = 0.5 * (torch.exp(-logvar[:, 2:4].clamp(-5, 3)) * (target[:, 2:4] - mean[:, 2:4]).square() + logvar[:, 2:4].clamp(-5, 3))
    nll = torch.sum(nll * selected) / selected.sum().clamp_min(1.0)
    regularization = 0.01 * model.bias.square().mean() + 0.01 * model.scale_raw.square().mean()
    return smooth + 0.10 * ccc_loss + 0.10 * nll + regularization


def evaluate(model, loader, device):
    model.eval(); total, count = 0.0, 0
    with torch.no_grad():
        for image, spectrum, context, target, mask, _ in loader:
            mean, logvar, _ = model(image.to(device), spectrum.to(device), context.to(device))
            total += float(loss_function(mean, logvar, target.to(device), mask.to(device), model).item()); count += 1
    return total / max(count, 1)


def predict(model, loader, data, device):
    mean = np.zeros((len(data.table), 5), np.float32); variance = np.zeros_like(mean)
    model.eval()
    with torch.no_grad():
        for image, spectrum, context, _, _, indices in loader:
            output, logvar, _ = model(image.to(device), spectrum.to(device), context.to(device))
            idx = indices.numpy(); mean[idx] = output.cpu().numpy(); variance[idx] = torch.exp(logvar).cpu().numpy()
    return mean * data.target_std + data.target_mean, variance * np.square(data.target_std)


def parameter_groups(model):
    slow, medium, fast = [], [], []
    for name, parameter in model.named_parameters():
        if name.startswith("weather_encoder") or name.startswith("caffeine_weather_residual") or name in ("scale_raw", "bias"):
            fast.append(parameter)
        elif "heads" in name or "gates" in name or "fusion" in name or "cross_attention" in name:
            medium.append(parameter)
        else:
            slow.append(parameter)
    return [{"params": slow, "lr": 1e-5}, {"params": medium, "lr": 5e-5}, {"params": fast, "lr": 3e-4}]


def train_fold(data, seed, experiment, device):
    ccf.set_seed(seed); train, val, all_loader, validation_indices = make_loaders(data, seed, experiment)
    model = initialize_model(experiment, device)
    optimizer = torch.optim.AdamW(parameter_groups(model), weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8, min_lr=5e-6)
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None; history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); total, count = 0.0, 0
        for image, spectrum, context, target, mask, _ in train:
            optimizer.zero_grad(set_to_none=True)
            mean, logvar, _ = model(image.to(device), spectrum.to(device), context.to(device))
            loss = loss_function(mean, logvar, target.to(device), mask.to(device), model)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 3.0); optimizer.step(); total += float(loss.item()); count += 1
        val_loss = evaluate(model, val, device); scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": total / max(count, 1), "validation_loss": val_loss, "lr_slow": optimizer.param_groups[0]["lr"], "lr_medium": optimizer.param_groups[1]["lr"], "lr_fast": optimizer.param_groups[2]["lr"]})
        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch, stale = val_loss, epoch, 0; best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state); mean, variance = predict(model, all_loader, data, device)
    torch.save({"state_dict": best_state, "seed": seed, "validation_experiment": experiment, "best_epoch": best_epoch, "best_validation_loss": best_loss, "wavelength_filter_nm": [ccf.WAVELENGTH_MIN_NM, ccf.WAVELENGTH_MAX_NM], "wavelength_points": int(data.wavelength.size)}, OUT / f"unified_exp{experiment}.pt")
    pd.DataFrame(history).to_csv(OUT / f"training_history_exp{experiment}.csv", index=False)
    print(f"unified fold experiment={experiment} best_epoch={best_epoch} val={best_loss:.4f}", flush=True)
    return mean, variance, validation_indices


def load_fold(data, seed, experiment, device):
    _, _, all_loader, validation_indices = make_loaders(data, seed, experiment)
    checkpoint = torch.load(OUT / f"unified_exp{experiment}.pt", map_location="cpu", weights_only=False)
    model = UnifiedDualExpert(); model.load_state_dict(checkpoint["state_dict"]); model.to(device)
    mean, variance = predict(model, all_loader, data, device)
    print(f"unified fold experiment={experiment} best_epoch={checkpoint['best_epoch']} source=checkpoint", flush=True)
    return mean, variance, validation_indices


def main():
    OUT.mkdir(parents=True, exist_ok=True); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, weather, weather_columns = prepare_data(); weather.to_csv(OUT / "compressed_weather_by_experiment.csv", index=False, encoding="utf-8-sig")
    outputs = []
    for seed, experiment in FOLDS:
        path = OUT / f"unified_exp{experiment}.pt"
        outputs.append(load_fold(data, seed, experiment, device) if path.exists() else train_fold(data, seed, experiment, device))
    np.savez_compressed(OUT / "raw_four_fold_predictions.npz", fold_predictions=np.stack([item[0] for item in outputs]), fold_variances=np.stack([item[1] for item in outputs]), fold_indices=np.stack([item[2] for item in outputs]), truth=data.targets * data.target_std + data.target_mean, test_mask=data.test_mask, experiment=data.table["experiment"].to_numpy(int), sample_id=data.table["sample_id"].astype(str).to_numpy())
    config = {"algorithm": "Unified CCF-iCCF-Net", "routing": {"free_amino_acids": "CCF expert", "caffeine": "weather-conditioned CCF head", "water_extract": "iCCF expert", "chlorophyll": "iCCF expert", "tea_polyphenols": "CCF expert", "phenol_amino_ratio": "derived"}, "inputs": "image + 400-1000 nm spectrum + drying code + four compressed weather variables", "spectral_input": {"configured_range_nm": [ccf.WAVELENGTH_MIN_NM, ccf.WAVELENGTH_MAX_NM], "inclusive": True, "measured_points": int(data.wavelength.size), "measured_min_nm": float(data.wavelength.min()), "measured_max_nm": float(data.wavelength.max())}, "initialization": "fold-matched 400-1000 nm CCF and iCCF checkpoints", "joint_fine_tuning": True, "cold_hot_handling": "independent rows; same fold; pooled Rp; no averaging", "test_label_selection": False, "weather_features": weather_columns}
    (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("unified raw predictions saved", flush=True)


if __name__ == "__main__":
    main()
