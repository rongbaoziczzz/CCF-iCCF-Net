# -*- coding: utf-8 -*-
"""Train CCF-Net with weather context and no drying-condition input."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

import train_ccf_net_pytorch as ccf


ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "CCF-Net_weather_no_drying"
OUT_SPECS = {
    "image_only": (OUT_ROOT / "image_only", "Image + weather"),
    "spectra_only": (OUT_ROOT / "spectra_only", "Spectrum + weather"),
    "image_spectra_fusion": (OUT_ROOT / "fusion", "Image + spectrum + weather"),
}


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    if np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def prepare_weather_data():
    data = ccf.prepare_data()
    weather = ccf.load_weather()
    weather_cols = [column for column in weather.columns if column != "experiment"]
    table = data.table.copy()
    table["_row_order"] = np.arange(len(table))
    table = table.merge(weather, on="experiment", how="left", sort=False).sort_values("_row_order").drop(columns="_row_order").reset_index(drop=True)
    scaler = StandardScaler().fit(table.loc[data.train_mask, weather_cols])
    context = scaler.transform(table[weather_cols]).astype(np.float32)
    prepared = ccf.PreparedData(
        table=table, images=data.images, spectra=data.spectra, context=context,
        targets=data.targets, target_mask=data.target_mask,
        train_mask=data.train_mask, test_mask=data.test_mask,
        target_mean=data.target_mean, target_std=data.target_std,
        image_mean=data.image_mean, image_std=data.image_std,
        context_scaler=scaler, wavelength=data.wavelength, context_cols=weather_cols,
    )
    return prepared, weather, weather_cols


def build_selected_oof(data, device, selected_modes):
    direct_truth = data.targets * data.target_std + data.target_mean
    rows = []
    for seed in ccf.SEEDS:
        _, validation_loader, _ = ccf.make_loaders(data, seed)
        indices = np.asarray(validation_loader.dataset.indices, dtype=int)
        cache = {}
        for mode in sorted(set(selected_modes.values())):
            if mode == "caffeine_specialist":
                prediction, _, _, _ = ccf.predict_checkpoint(
                    "image_spectra_fusion", data, seed, OUT_SPECS["image_spectra_fusion"][0], device,
                    "ccfnet_caffeine_specialist_seed",
                )
            else:
                prediction, _, _, _ = ccf.predict_checkpoint(mode, data, seed, OUT_SPECS[mode][0], device)
            cache[mode] = prediction
        for idx in indices:
            selected_values = {}
            for target_idx, target in enumerate(ccf.TARGET_IDS):
                value = float(cache[selected_modes[target]][idx, target_idx])
                selected_values[target] = value
                rows.append({
                    "index": int(idx), "sample_id": data.table.loc[idx, "sample_id"],
                    "experiment": int(data.table.loc[idx, "experiment"]),
                    "target": target, "measured": float(direct_truth[idx, target_idx]),
                    "predicted": value,
                })
            rows.append({
                "index": int(idx), "sample_id": data.table.loc[idx, "sample_id"],
                "experiment": int(data.table.loc[idx, "experiment"]),
                "target": "phenol_amino_ratio",
                "measured": float(direct_truth[idx, ccf.TARGET_IDS.index("tea_polyphenols")] / direct_truth[idx, ccf.TARGET_IDS.index("free_amino_acids")]),
                "predicted": float(selected_values["tea_polyphenols"] / selected_values["free_amino_acids"]),
            })
    frame = pd.DataFrame(rows).sort_values(["target", "index"]).reset_index(drop=True)
    metrics = []
    for target, subset in frame.groupby("target"):
        fold_rp = [corr(fold["measured"], fold["predicted"]) for _, fold in subset.groupby("experiment")]
        metrics.append({
            "target": target, "OOF_Rp": corr(subset["measured"], subset["predicted"]),
            "OOF_mean_fold_Rp": float(np.nanmean(fold_rp)),
            "OOF_negative_folds": int(sum(value < 0 for value in fold_rp if np.isfinite(value))),
        })
    return frame, pd.DataFrame(metrics)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, weather, weather_cols = prepare_weather_data()
    weather.to_csv(OUT_ROOT / "weather_features_by_experiment.csv", index=False, encoding="utf-8-sig")

    old_specs = ccf.OUTPUT_SPECS
    ccf.OUTPUT_SPECS = OUT_SPECS
    try:
        summaries = []
        for mode in ("image_only", "spectra_only", "image_spectra_fusion"):
            summary, _ = ccf.run_mode(mode, data, OUT_SPECS[mode][0], OUT_SPECS[mode][1], device)
            summaries.append(summary)
        ccf.run_caffeine_specialist(data, device)
        fusion_summary, _ = ccf.apply_group_oof_reliability_selection(data, device)
        summaries[-1] = fusion_summary
        combined = pd.concat(summaries, ignore_index=True)
        combined.to_csv(OUT_ROOT / "all_modalities_summary.csv", index=False, encoding="utf-8-sig")

        selection = json.loads((OUT_SPECS["image_spectra_fusion"][0] / "group_oof_reliability.json").read_text(encoding="utf-8"))
        oof_predictions, oof_metrics = build_selected_oof(data, device, selection["selected_modes"])
        oof_predictions.to_csv(OUT_ROOT / "selected_oof_predictions.csv", index=False, encoding="utf-8-sig")
        oof_metrics.to_csv(OUT_ROOT / "selected_oof_metrics.csv", index=False, encoding="utf-8-sig")

        config = {
            "algorithm": "CCF-Net weather context without drying-condition input",
            "weather_window": "7 days ending on each experiment date",
            "weather_features": weather_cols,
            "context_dimension": len(weather_cols),
            "drying_code_used_as_input": False,
            "cold_hot_handling": "independent rows; pooled Rp; no averaging",
            "split": "replicate 1-2 train; replicate 3 test",
            "validation": "one complete experiment held out for each seed",
            "test_label_selection": False,
            "warning": "weather is constant within experiment and may identify experimental batch in the replicate split",
        }
        (OUT_ROOT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        report_table = fusion_summary[["target", "Rp", "R2", "RMSEP"]].merge(oof_metrics, on="target", how="left")
        report_table.to_csv(OUT_ROOT / "fusion_selected_metrics.csv", index=False, encoding="utf-8-sig")
        print(report_table.to_string(index=False), flush=True)
    finally:
        ccf.OUTPUT_SPECS = old_specs


if __name__ == "__main__":
    main()
