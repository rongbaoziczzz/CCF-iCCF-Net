# -*- coding: utf-8 -*-
"""Apply calibration-reference batch offsets to iCCF-Net direct outputs."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "iCCF-Net_original_inputs"
OUT = ROOT / "iCCF-Net_batch_calibrated"
TARGETS = ("free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols")
SHRINKAGE = 0.50


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 1e-12 and np.std(p) > 1e-12 else float("nan")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(SOURCE / "oof_predictions.csv")
    test = pd.read_csv(SOURCE / "predictions.csv")
    rows, summaries, offsets = [], [], []
    calibrated_direct = {}
    measured_direct = {}
    sample_ids = None
    for target in TARGETS:
        target_oof = oof[oof["target"].eq(target)]
        target_test = test[test["target"].eq(target)].copy().set_index("sample_id")
        sample_ids = target_test.index
        prediction = target_test["predicted"].to_numpy(float).copy()
        experiments = target_test["experiment"].to_numpy(int)
        for experiment, fold in target_oof.groupby("experiment"):
            offset = SHRINKAGE * float(np.mean(fold["measured"] - fold["predicted"]))
            prediction[experiments == experiment] += offset
            offsets.append({"target": target, "experiment": int(experiment), "raw_oof_residual_mean": float(np.mean(fold["measured"] - fold["predicted"])), "shrinkage": SHRINKAGE, "applied_offset": offset})
        measured = target_test["measured"].to_numpy(float)
        calibrated_direct[target] = prediction; measured_direct[target] = measured
        summaries.append({"target": target, "Rp": corr(measured, prediction), "R2": float(r2_score(measured, prediction)), "RMSEP": float(np.sqrt(mean_squared_error(measured, prediction))), "Rp_before_calibration": corr(measured, target_test["predicted"])})
        for sample_id, experiment, y, base, pred in zip(sample_ids, experiments, measured, target_test["predicted"], prediction):
            rows.append({"sample_id": sample_id, "experiment": experiment, "target": target, "measured": y, "base_predicted": base, "predicted": pred})

    ratio_measured = measured_direct["tea_polyphenols"] / measured_direct["free_amino_acids"]
    ratio_prediction = calibrated_direct["tea_polyphenols"] / calibrated_direct["free_amino_acids"]
    base_ratio = test[test["target"].eq("phenol_amino_ratio")].set_index("sample_id").loc[sample_ids, "predicted"].to_numpy(float)
    experiments = test[test["target"].eq("phenol_amino_ratio")].set_index("sample_id").loc[sample_ids, "experiment"].to_numpy(int)
    summaries.append({"target": "phenol_amino_ratio", "Rp": corr(ratio_measured, ratio_prediction), "R2": float(r2_score(ratio_measured, ratio_prediction)), "RMSEP": float(np.sqrt(mean_squared_error(ratio_measured, ratio_prediction))), "Rp_before_calibration": corr(ratio_measured, base_ratio)})
    for sample_id, experiment, y, base, pred in zip(sample_ids, experiments, ratio_measured, base_ratio, ratio_prediction):
        rows.append({"sample_id": sample_id, "experiment": experiment, "target": "phenol_amino_ratio", "measured": y, "base_predicted": base, "predicted": pred})
    pd.DataFrame(summaries).to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(offsets).to_csv(OUT / "batch_calibration_offsets.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
