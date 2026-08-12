# -*- coding: utf-8 -*-
"""OOF-gated fusion of the original and weather-FiLM calibrated CCF-Net."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
OLD_DIR = ROOT / "光谱+图像" / "CCF-Net_光谱图像融合_冷热联合结果"
NEW_DIR = ROOT / "CCF-Net_weather_film_calibrated"
OUT = ROOT / "CCF-Net_old_weather_fusion"
TARGETS = ("free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols", "phenol_amino_ratio")
SHRINKAGE = 0.50
WEIGHTS = np.arange(0.0, 1.0001, 0.05)  # old-model weight


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 1e-12 and np.std(p) > 1e-12 else float("nan")


def diagnostics(frame, prediction):
    work = frame[["experiment", "measured"]].copy()
    work["prediction"] = prediction
    fold_rp, fold_nrmse = [], []
    for _, fold in work.groupby("experiment"):
        fold_rp.append(corr(fold["measured"], fold["prediction"]))
        fold_nrmse.append(float(np.sqrt(mean_squared_error(fold["measured"], fold["prediction"])) / max(np.std(fold["measured"]), 1e-8)))
    negative = int(sum(value < 0 for value in fold_rp if np.isfinite(value)))
    score = float(np.mean(fold_nrmse) + 0.20 * (1.0 - np.nanmean(fold_rp)) + 0.10 * np.nanstd(fold_rp) + 0.08 * negative)
    return {"score": score, "Rp": corr(work["measured"], work["prediction"]), "mean_fold_Rp": float(np.nanmean(fold_rp)), "negative_folds": negative, "fold_Rp": fold_rp}


def choose_weight(frame):
    old = frame["old"].to_numpy(float); new = frame["new"].to_numpy(float)
    scores = [diagnostics(frame, weight * old + (1.0 - weight) * new)["score"] for weight in WEIGHTS]
    return float(WEIGHTS[int(np.argmin(scores))])


def cross_calibrate_new_oof(frame):
    frame = frame.copy().reset_index(drop=True)
    frame["replicate"] = frame["sample_id"].str.extract(r"-(\d+)-(?:cold|hot)$")[0].astype(int)
    calibrated = np.full(len(frame), np.nan)
    offsets = []
    for experiment in sorted(frame["experiment"].unique()):
        for validation_replicate, calibration_replicate in ((1, 2), (2, 1)):
            validation = frame["experiment"].eq(experiment) & frame["replicate"].eq(validation_replicate)
            calibration = frame["experiment"].eq(experiment) & frame["replicate"].eq(calibration_replicate)
            offset = SHRINKAGE * float(np.mean(frame.loc[calibration, "measured"] - frame.loc[calibration, "predicted"]))
            calibrated[validation] = frame.loc[validation, "predicted"] + offset
            offsets.append({"experiment": int(experiment), "calibration_replicate": calibration_replicate, "validation_replicate": validation_replicate, "applied_offset": offset})
    frame["predicted_calibrated"] = calibrated
    return frame, offsets


def build_new_oof():
    base = pd.read_csv(NEW_DIR / "oof_predictions.csv")
    calibrated_parts, offset_rows = [], []
    for target, subset in base.groupby("target"):
        calibrated, offsets = cross_calibrate_new_oof(subset)
        calibrated_parts.append(calibrated)
        for row in offsets:
            row["target"] = target
            offset_rows.append(row)
    direct = pd.concat(calibrated_parts, ignore_index=True)
    tea = direct[direct["target"].eq("tea_polyphenols")].set_index("sample_id")
    amino = direct[direct["target"].eq("free_amino_acids")].set_index("sample_id")
    ratio = tea[["experiment", "measured", "replicate"]].copy()
    ratio["measured"] = tea["measured"] / amino["measured"]
    ratio["predicted_calibrated"] = tea["predicted_calibrated"] / amino["predicted_calibrated"]
    ratio["target"] = "phenol_amino_ratio"
    ratio = ratio.reset_index()
    return pd.concat([direct, ratio], ignore_index=True, sort=False), pd.DataFrame(offset_rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old_oof_all = pd.read_csv(OLD_DIR / "ccfnet_consensus" / "oof_components.csv")
    new_oof_all, cross_offsets = build_new_oof()
    old_test_all = pd.read_csv(OLD_DIR / "predictions.csv")
    new_test_all = pd.read_csv(NEW_DIR / "predictions.csv")
    summaries, predictions, configs = [], [], {}

    for target in TARGETS:
        old_oof = old_oof_all[old_oof_all["target"].eq(target)][["sample_id", "experiment", "measured", "CCF-Net"]].rename(columns={"CCF-Net": "old"})
        new_oof = new_oof_all[new_oof_all["target"].eq(target)][["sample_id", "predicted_calibrated"]].rename(columns={"predicted_calibrated": "new"})
        frame = old_oof.merge(new_oof, on="sample_id", how="inner").sort_values("sample_id").reset_index(drop=True)
        if len(frame) != 128:
            raise RuntimeError(f"OOF row mismatch for {target}: {len(frame)}")

        nested_prediction = np.full(len(frame), np.nan)
        fold_weights = {}
        for experiment in sorted(frame["experiment"].unique()):
            fit = frame[frame["experiment"].ne(experiment)].reset_index(drop=True)
            weight = choose_weight(fit)
            validation = frame["experiment"].eq(experiment).to_numpy()
            nested_prediction[validation] = weight * frame.loc[validation, "old"] + (1.0 - weight) * frame.loc[validation, "new"]
            fold_weights[str(int(experiment))] = weight

        nested = diagnostics(frame, nested_prediction)
        old_diag = diagnostics(frame, frame["old"].to_numpy(float))
        new_diag = diagnostics(frame, frame["new"].to_numpy(float))
        best_component = "old" if old_diag["score"] <= new_diag["score"] else "new"
        best_diag = old_diag if best_component == "old" else new_diag
        accepted = (
            nested["score"] <= best_diag["score"] * 0.99
            and nested["mean_fold_Rp"] >= best_diag["mean_fold_Rp"] - 0.02
            and nested["negative_folds"] <= best_diag["negative_folds"]
        )
        old_weight = choose_weight(frame) if accepted else (1.0 if best_component == "old" else 0.0)

        old_test = old_test_all[(old_test_all["target"].eq(target)) & old_test_all["set"].eq("prediction")].set_index("sample_id")
        new_test = new_test_all[new_test_all["target"].eq(target)].set_index("sample_id")
        sample_ids = old_test.index
        y = old_test.loc[sample_ids, "measured"].to_numpy(float)
        old_p = old_test.loc[sample_ids, "predicted"].to_numpy(float)
        new_p = new_test.loc[sample_ids, "predicted"].to_numpy(float)
        fused = old_weight * old_p + (1.0 - old_weight) * new_p
        summaries.append({
            "target": target, "old_weight": old_weight, "continuous_blend_accepted": accepted,
            "OOF_nested_Rp": nested["Rp"], "OOF_old_Rp": old_diag["Rp"], "OOF_new_Rp": new_diag["Rp"],
            "OOF_nested_mean_fold_Rp": nested["mean_fold_Rp"], "OOF_nested_negative_folds": nested["negative_folds"],
            "test_Rp_fused": corr(y, fused), "test_Rp_old": corr(y, old_p), "test_Rp_new": corr(y, new_p),
            "test_R2_fused": float(r2_score(y, fused)), "test_RMSEP_fused": float(np.sqrt(mean_squared_error(y, fused))),
        })
        for sample_id, measured, old_value, new_value, fused_value in zip(sample_ids, y, old_p, new_p, fused):
            predictions.append({"sample_id": sample_id, "target": target, "measured": measured, "old_prediction": old_value, "new_prediction": new_value, "predicted": fused_value, "old_weight": old_weight})
        configs[target] = {"old_weight": old_weight, "continuous_blend_accepted": bool(accepted), "fallback_component": best_component, "fold_weights": fold_weights, "selection_uses_replicate3_labels": False, "nested_diagnostics": nested, "old_diagnostics": old_diag, "new_diagnostics": new_diag}

    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(predictions).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    cross_offsets.to_csv(OUT / "cross_fitted_batch_offsets.csv", index=False, encoding="utf-8-sig")
    config = {
        "method": "nested complete-experiment OOF gated convex fusion",
        "experts": ["original CCF-Net", "weather-FiLM calibration-assisted CCF-Net"],
        "weight_grid": WEIGHTS.tolist(), "batch_cross_calibration": "replicate 1 calibrates replicate 2 and vice versa",
        "batch_offset_shrinkage": SHRINKAGE, "test_label_selection": False,
        "cold_hot_handling": "independent records; pooled Rp; no averaging",
        "confirmatory_status": "exploratory because replicate 3 has been inspected in earlier development",
        "targets": configs,
    }
    (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
