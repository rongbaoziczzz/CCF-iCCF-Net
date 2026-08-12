# -*- coding: utf-8 -*-
"""Calculate iCCF-Net OOF/test metrics and uncertainty from saved predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "iCCF-Net_original_inputs"
TARGETS = ("free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols")


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 1e-12 and np.std(p) > 1e-12 else float("nan")


def main():
    packed = np.load(OUT / "raw_four_fold_predictions.npz", allow_pickle=True)
    predictions = packed["fold_predictions"].astype(float)
    variances = packed["fold_variances"].astype(float)
    gates = packed["fold_gates"].astype(float)
    fold_indices = packed["fold_indices"].astype(int)
    truth = packed["truth"].astype(float)
    test = packed["test_mask"].astype(bool)
    experiments = packed["experiment"].astype(int)
    sample_ids = packed["sample_id"].astype(str)
    mean_prediction = predictions.mean(axis=0)
    total_variance = variances.mean(axis=0) + predictions.var(axis=0)
    rows, oof_rows, summary_rows, oof_metrics = [], [], [], []

    for target_idx, target in enumerate(TARGETS):
        y, p = truth[test, target_idx], mean_prediction[test, target_idx]
        summary_rows.append({"target": target, "Rp": corr(y, p), "R2": float(r2_score(y, p)), "RMSEP": float(np.sqrt(mean_squared_error(y, p))), "mean_predictive_std": float(np.mean(np.sqrt(total_variance[test, target_idx])))})
        for idx in np.flatnonzero(test):
            rows.append({"sample_id": sample_ids[idx], "experiment": experiments[idx], "target": target, "measured": truth[idx, target_idx], "predicted": mean_prediction[idx, target_idx], "predictive_std": np.sqrt(total_variance[idx, target_idx])})
        target_oof = []
        for fold_idx, indices in enumerate(fold_indices):
            for idx in indices:
                item = {"sample_id": sample_ids[idx], "experiment": experiments[idx], "target": target, "measured": truth[idx, target_idx], "predicted": predictions[fold_idx, idx, target_idx]}
                oof_rows.append(item); target_oof.append(item)
        frame = pd.DataFrame(target_oof)
        fold_rp = [corr(fold["measured"], fold["predicted"]) for _, fold in frame.groupby("experiment")]
        oof_metrics.append({"target": target, "OOF_Rp": corr(frame["measured"], frame["predicted"]), "OOF_mean_fold_Rp": float(np.nanmean(fold_rp)), "OOF_negative_folds": int(sum(value < 0 for value in fold_rp if np.isfinite(value)))})

    amino_idx, poly_idx = TARGETS.index("free_amino_acids"), TARGETS.index("tea_polyphenols")
    ratio_truth = truth[:, poly_idx] / truth[:, amino_idx]
    fold_ratio = predictions[:, :, poly_idx] / predictions[:, :, amino_idx]
    ratio_prediction = fold_ratio.mean(axis=0)
    y, p = ratio_truth[test], ratio_prediction[test]
    summary_rows.append({"target": "phenol_amino_ratio", "Rp": corr(y, p), "R2": float(r2_score(y, p)), "RMSEP": float(np.sqrt(mean_squared_error(y, p))), "mean_predictive_std": float("nan")})
    for idx in np.flatnonzero(test):
        rows.append({"sample_id": sample_ids[idx], "experiment": experiments[idx], "target": "phenol_amino_ratio", "measured": ratio_truth[idx], "predicted": ratio_prediction[idx], "predictive_std": np.nan})
    ratio_oof = []
    for fold_idx, indices in enumerate(fold_indices):
        for idx in indices:
            item = {"sample_id": sample_ids[idx], "experiment": experiments[idx], "target": "phenol_amino_ratio", "measured": ratio_truth[idx], "predicted": fold_ratio[fold_idx, idx]}
            oof_rows.append(item); ratio_oof.append(item)
    frame = pd.DataFrame(ratio_oof)
    fold_rp = [corr(fold["measured"], fold["predicted"]) for _, fold in frame.groupby("experiment")]
    oof_metrics.append({"target": "phenol_amino_ratio", "OOF_Rp": corr(frame["measured"], frame["predicted"]), "OOF_mean_fold_Rp": float(np.nanmean(fold_rp)), "OOF_negative_folds": int(sum(value < 0 for value in fold_rp if np.isfinite(value)))})

    pd.DataFrame(summary_rows).to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oof_rows).to_csv(OUT / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oof_metrics).to_csv(OUT / "oof_metrics.csv", index=False, encoding="utf-8-sig")
    mean_gates = gates.mean(axis=(0, 1))
    gate_rows = [{"target": target, "image_bypass": mean_gates[idx, 0], "spectral_bypass": mean_gates[idx, 1], "cross_attention_fusion": mean_gates[idx, 2]} for idx, target in enumerate(TARGETS)]
    pd.DataFrame(gate_rows).to_csv(OUT / "mean_expert_gates.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(pd.DataFrame(oof_metrics).to_string(index=False))


if __name__ == "__main__":
    main()
