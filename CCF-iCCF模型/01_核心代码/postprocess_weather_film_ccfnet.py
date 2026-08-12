# -*- coding: utf-8 -*-
"""Stable statistical post-processing for weather-FiLM CCF-Net predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "CCF-Net_weather_film_calibrated"
FOLDS = ((42, 1), (77, 2), (123, 3), (202, 4))
TARGETS = ("free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols")
SHRINKAGE = 0.50


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 1e-12 and np.std(p) > 1e-12 else float("nan")


def metrics(y, p):
    return {"Rp": corr(y, p), "R2": float(r2_score(y, p)), "RMSEP": float(np.sqrt(mean_squared_error(y, p)))}


def main():
    packed = np.load(OUT / "raw_four_fold_predictions.npz", allow_pickle=True)
    stack = packed["fold_predictions"].astype(float)
    fold_indices = packed["fold_indices"].astype(int)
    truth = packed["truth"].astype(float)
    test = packed["test_mask"].astype(bool)
    experiments = packed["experiment"].astype(int)
    sample_ids = packed["sample_id"].astype(str)
    base_prediction = stack.mean(axis=0)
    calibrated = base_prediction.copy()
    offset_rows, oof_rows = [], []
    for target_idx, target in enumerate(TARGETS):
        for fold_idx, (_, experiment) in enumerate(FOLDS):
            indices = fold_indices[fold_idx]
            residual = truth[indices, target_idx] - stack[fold_idx, indices, target_idx]
            offset = SHRINKAGE * float(np.mean(residual))
            calibrated[experiments == experiment, target_idx] += offset
            offset_rows.append({"target": target, "experiment": experiment, "shrinkage": SHRINKAGE, "raw_oof_residual_mean": float(np.mean(residual)), "applied_offset": offset})
            for idx in indices:
                oof_rows.append({"sample_id": sample_ids[idx], "experiment": experiment, "target": target, "measured": truth[idx, target_idx], "predicted": stack[fold_idx, idx, target_idx]})

    summary_rows, prediction_rows = [], []
    for target_idx, target in enumerate(TARGETS):
        summary_rows.append({"target": target, **metrics(truth[test, target_idx], calibrated[test, target_idx]), "base_Rp_before_batch_calibration": corr(truth[test, target_idx], base_prediction[test, target_idx])})
        for idx in np.flatnonzero(test):
            prediction_rows.append({"sample_id": sample_ids[idx], "experiment": experiments[idx], "target": target, "measured": truth[idx, target_idx], "base_predicted": base_prediction[idx, target_idx], "predicted": calibrated[idx, target_idx]})

    amino_idx = TARGETS.index("free_amino_acids")
    poly_idx = TARGETS.index("tea_polyphenols")
    ratio_truth = truth[:, poly_idx] / truth[:, amino_idx]
    ratio_base = base_prediction[:, poly_idx] / base_prediction[:, amino_idx]
    ratio_calibrated = calibrated[:, poly_idx] / calibrated[:, amino_idx]
    summary_rows.append({"target": "phenol_amino_ratio", **metrics(ratio_truth[test], ratio_calibrated[test]), "base_Rp_before_batch_calibration": corr(ratio_truth[test], ratio_base[test])})
    for idx in np.flatnonzero(test):
        prediction_rows.append({"sample_id": sample_ids[idx], "experiment": experiments[idx], "target": "phenol_amino_ratio", "measured": ratio_truth[idx], "base_predicted": ratio_base[idx], "predicted": ratio_calibrated[idx]})

    oof = pd.DataFrame(oof_rows)
    oof_metrics = []
    for target, subset in oof.groupby("target"):
        fold_rp = [corr(fold["measured"], fold["predicted"]) for _, fold in subset.groupby("experiment")]
        oof_metrics.append({"target": target, "OOF_Rp_before_batch_calibration": corr(subset["measured"], subset["predicted"]), "OOF_mean_fold_Rp": float(np.nanmean(fold_rp)), "OOF_negative_folds": int(sum(value < 0 for value in fold_rp if np.isfinite(value)))})

    pd.DataFrame(summary_rows).to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    oof.to_csv(OUT / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oof_metrics).to_csv(OUT / "oof_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(offset_rows).to_csv(OUT / "batch_calibration_offsets.csv", index=False, encoding="utf-8-sig")
    weather = pd.read_csv(OUT / "compressed_weather_by_experiment.csv", encoding="utf-8-sig")
    config = {
        "algorithm": "CCF-Net with bounded weather FiLM and calibration-reference batch offsets",
        "weather_features": [column for column in weather.columns if column != "experiment"],
        "weather_film_bounds": {"gamma": "1 +/- 0.15", "beta": "+/- 0.15 normalized target units"},
        "batch_offset_source": "mean residual from complete-experiment OOF predictions on replicate 1-2 reference measurements",
        "batch_offset_shrinkage": SHRINKAGE, "drying_code_used": False,
        "cold_hot_handling": "independent records; pooled Rp; no averaging",
        "test_label_selection": False,
        "scope": "calibration-assisted prediction for known batches; not zero-shot new-batch generalization",
    }
    (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(pd.DataFrame(oof_metrics).to_string(index=False))


if __name__ == "__main__":
    main()
