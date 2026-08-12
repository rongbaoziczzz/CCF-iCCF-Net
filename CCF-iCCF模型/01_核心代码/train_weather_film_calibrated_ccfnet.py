# -*- coding: utf-8 -*-
"""Train weather-FiLM CCF-Net with calibration-reference batch offsets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

import train_ccf_net_pytorch as ccf


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "CCF-Net_weather_film_calibrated"
FOLDS = ((42, 1), (77, 2), (123, 3), (202, 4))
SHRINKAGE = 0.50


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 1e-12 and np.std(p) > 1e-12 else float("nan")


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
        rows.append({
            "experiment": experiment,
            "mean_temperature_7d": float(window["mean_temperature"].mean()),
            "diurnal_range_7d": float(window["temp_range"].mean()),
            "rain_fraction_7d": float(window["rain"].mean()),
            "sunny_fraction_7d": float(window["sunny"].mean()),
        })
    return pd.DataFrame(rows)


def prepare_data():
    data = ccf.prepare_data()
    weather = compressed_weather()
    columns = [column for column in weather.columns if column != "experiment"]
    table = data.table.copy()
    table["_order"] = np.arange(len(table))
    table = table.merge(weather, on="experiment", how="left", sort=False).sort_values("_order").drop(columns="_order").reset_index(drop=True)
    scaler = StandardScaler().fit(table.loc[data.train_mask, columns])
    context = scaler.transform(table[columns]).astype(np.float32)
    prepared = ccf.PreparedData(
        table=table, images=data.images, spectra=data.spectra, context=context,
        targets=data.targets, target_mask=data.target_mask,
        train_mask=data.train_mask, test_mask=data.test_mask,
        target_mean=data.target_mean, target_std=data.target_std,
        image_mean=data.image_mean, image_std=data.image_std,
        context_scaler=scaler, wavelength=data.wavelength, context_cols=columns,
    )
    return prepared, weather, columns


class WeatherFiLMCCFNet(nn.Module):
    def __init__(self, mode: str, context_dim: int):
        super().__init__()
        self.mode = mode
        self.branch_names = ["image", "spectra"]
        self.image_encoder = ccf.ImageEncoder(32)
        self.spectral_encoder = ccf.SpectralEncoder(32)
        self.context_encoder = None
        self.fusion = ccf.GatedCrossModalFusion({"image": 32, "spectra": 32}, shared_dim=40)
        self.weather_encoder = nn.Sequential(
            nn.Linear(context_dim, 16), nn.LayerNorm(16), nn.GELU(), nn.Dropout(0.15),
        )
        self.film = nn.ModuleList([nn.Linear(16, 80) for _ in ccf.TARGET_IDS])
        for layer in self.film:
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(40, 24), nn.GELU(), nn.Dropout(0.20), nn.Linear(24, 1))
            for _ in ccf.TARGET_IDS
        ])

    def forward(self, image, spectrum, context):
        branches = {"image": self.image_encoder(image), "spectra": self.spectral_encoder(spectrum)}
        shared, gates = self.fusion(branches)
        weather = self.weather_encoder(context)
        outputs = []
        for target_idx, (film, head) in enumerate(zip(self.film, self.heads)):
            modulation = film(weather)
            gamma = 1.0 + 0.15 * torch.tanh(modulation[:, :40])
            beta = 0.15 * torch.tanh(modulation[:, 40:])
            outputs.append(head(shared[:, target_idx] * gamma + beta))
        return torch.stack(outputs, dim=1).flatten(1), gates


def metrics(y, p):
    return {"Rp": corr(y, p), "R2": float(r2_score(y, p)), "RMSEP": float(np.sqrt(mean_squared_error(y, p)))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, weather, weather_columns = prepare_data()
    weather.to_csv(OUT / "compressed_weather_by_experiment.csv", index=False, encoding="utf-8-sig")
    old_model, old_seeds = ccf.CCFNet, ccf.SEEDS
    old_branches = ccf.MODE_BRANCHES["image_spectra_fusion"]
    ccf.CCFNet = WeatherFiLMCCFNet
    ccf.SEEDS = tuple(seed for seed, _ in FOLDS)
    ccf.MODE_BRANCHES["image_spectra_fusion"] = ["image", "spectra"]
    try:
        fold_predictions, fold_gates, fold_indices, checkpoints = [], [], [], []
        for seed, experiment in FOLDS:
            checkpoint_path = OUT / f"ccfnet_seed_{seed}.pt"
            if checkpoint_path.exists():
                prediction, gate, _, _ = ccf.predict_checkpoint("image_spectra_fusion", data, seed, OUT, device)
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            else:
                prediction, gate, _, _ = ccf.train_seed("image_spectra_fusion", data, seed, OUT, device)
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            _, validation_loader, _ = ccf.make_loaders(data, seed)
            indices = np.asarray(validation_loader.dataset.indices, dtype=int)
            fold_predictions.append(prediction); fold_gates.append(gate); fold_indices.append(indices); checkpoints.append(checkpoint)
            print(f"fold experiment={experiment} seed={seed} best_epoch={checkpoint['best_epoch']}", flush=True)

        stack = np.stack(fold_predictions)
        base_prediction = stack.mean(axis=0)
        truth = data.targets * data.target_std + data.target_mean
        np.savez_compressed(
            OUT / "raw_four_fold_predictions.npz",
            fold_predictions=stack,
            fold_indices=np.stack(fold_indices),
            truth=truth,
            test_mask=data.test_mask,
            experiment=data.table["experiment"].to_numpy(int),
            sample_id=data.table["sample_id"].astype(str).to_numpy(),
        )
        print("raw four-fold predictions saved for stable post-processing", flush=True)
        return
        calibrated = base_prediction.copy()
        offset_rows, oof_rows = [], []
        for target_idx, target in enumerate(ccf.TARGET_IDS):
            for (seed, experiment), fold_prediction, indices in zip(FOLDS, fold_predictions, fold_indices):
                residual = truth[indices, target_idx] - fold_prediction[indices, target_idx]
                offset = SHRINKAGE * float(np.mean(residual))
                calibrated[data.table["experiment"].to_numpy(int) == experiment, target_idx] += offset
                offset_rows.append({"target": target, "experiment": experiment, "shrinkage": SHRINKAGE, "raw_oof_residual_mean": float(np.mean(residual)), "applied_offset": offset})
                for idx in indices:
                    oof_rows.append({"sample_id": data.table.loc[idx, "sample_id"], "experiment": experiment, "target": target, "measured": truth[idx, target_idx], "predicted": fold_prediction[idx, target_idx]})

        test = data.test_mask
        summary_rows, prediction_rows = [], []
        for target_idx, target in enumerate(ccf.TARGET_IDS):
            row = {"target": target, **metrics(truth[test, target_idx], calibrated[test, target_idx]), "base_Rp_before_batch_calibration": corr(truth[test, target_idx], base_prediction[test, target_idx])}
            summary_rows.append(row)
            for idx in np.flatnonzero(test):
                prediction_rows.append({"sample_id": data.table.loc[idx, "sample_id"], "experiment": int(data.table.loc[idx, "experiment"]), "target": target, "measured": truth[idx, target_idx], "base_predicted": base_prediction[idx, target_idx], "predicted": calibrated[idx, target_idx]})

        amino_idx = ccf.TARGET_IDS.index("free_amino_acids")
        poly_idx = ccf.TARGET_IDS.index("tea_polyphenols")
        ratio_truth = truth[:, poly_idx] / truth[:, amino_idx]
        ratio_base = base_prediction[:, poly_idx] / base_prediction[:, amino_idx]
        ratio_calibrated = calibrated[:, poly_idx] / calibrated[:, amino_idx]
        summary_rows.append({"target": "phenol_amino_ratio", **metrics(ratio_truth[test], ratio_calibrated[test]), "base_Rp_before_batch_calibration": corr(ratio_truth[test], ratio_base[test])})
        for idx in np.flatnonzero(test):
            prediction_rows.append({"sample_id": data.table.loc[idx, "sample_id"], "experiment": int(data.table.loc[idx, "experiment"]), "target": "phenol_amino_ratio", "measured": ratio_truth[idx], "base_predicted": ratio_base[idx], "predicted": ratio_calibrated[idx]})

        pd.DataFrame(summary_rows).to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(prediction_rows).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(oof_rows).to_csv(OUT / "oof_predictions.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(offset_rows).to_csv(OUT / "batch_calibration_offsets.csv", index=False, encoding="utf-8-sig")
        config = {
            "algorithm": "CCF-Net with bounded weather FiLM and calibration-reference batch offsets",
            "weather_features": weather_columns, "weather_film_bounds": {"gamma": "1 +/- 0.15", "beta": "+/- 0.15 normalized target units"},
            "batch_offset_source": "mean residual from complete-experiment OOF predictions on replicate 1-2 reference measurements",
            "batch_offset_shrinkage": SHRINKAGE, "drying_code_used": False,
            "cold_hot_handling": "independent records; pooled Rp; no averaging",
            "folds": [{"seed": seed, "validation_experiment": experiment} for seed, experiment in FOLDS],
            "test_label_selection": False,
            "scope": "calibration-assisted prediction for batches with replicate 1-2 reference measurements; not zero-shot new-batch generalization",
        }
        (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)
    finally:
        ccf.CCFNet, ccf.SEEDS = old_model, old_seeds
        ccf.MODE_BRANCHES["image_spectra_fusion"] = old_branches


if __name__ == "__main__":
    main()
