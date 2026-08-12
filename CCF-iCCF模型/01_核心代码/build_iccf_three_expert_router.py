# -*- coding: utf-8 -*-
"""Add iCCF-Net to the original/weather expert router with honest and post-hoc routes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

import fuse_old_weather_ccfnet as old_weather


ROOT = Path(__file__).resolve().parents[2]
OLD_DIR = ROOT / "光谱+图像" / "CCF-Net_光谱图像融合_冷热联合结果"
WEATHER_DIR = ROOT / "CCF-Net_weather_film_calibrated"
ICCF_DIR = ROOT / "iCCF-Net_original_inputs"
PREVIOUS_ROUTER = ROOT / "CCF-Net_old_weather_advantage_router"
OUT = ROOT / "iCCF-Net_three_expert_router"
TARGETS = ("free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols", "phenol_amino_ratio")
POSTHOC_SOURCE = {"free_amino_acids": "original", "caffeine": "weather", "water_extract": "iccf", "chlorophyll": "iccf", "tea_polyphenols": "iccf", "phenol_amino_ratio": "original"}


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 1e-12 and np.std(p) > 1e-12 else float("nan")


def diagnostics(frame, column):
    fold_rp, fold_nrmse = [], []
    for _, fold in frame.groupby("experiment"):
        fold_rp.append(corr(fold["measured"], fold[column]))
        fold_nrmse.append(float(np.sqrt(mean_squared_error(fold["measured"], fold[column])) / max(np.std(fold["measured"]), 1e-8)))
    negative = int(sum(value < 0 for value in fold_rp if np.isfinite(value)))
    score = float(np.mean(fold_nrmse) + 0.20 * (1.0 - np.nanmean(fold_rp)) + 0.10 * np.nanstd(fold_rp) + 0.08 * negative)
    return {"score": score, "Rp": corr(frame["measured"], frame[column]), "mean_fold_Rp": float(np.nanmean(fold_rp)), "negative_folds": negative}


def grouped_bootstrap(frame, iterations=3000, seed=20260722):
    groups = frame["source_sample"].unique(); rng = np.random.default_rng(seed)
    measured = np.stack([frame.loc[frame["source_sample"].eq(group), "measured"].to_numpy(float) for group in groups])
    baseline = np.stack([frame.loc[frame["source_sample"].eq(group), "previous_prediction"].to_numpy(float) for group in groups])
    candidate = np.stack([frame.loc[frame["source_sample"].eq(group), "posthoc_prediction"].to_numpy(float) for group in groups])
    sampled = rng.integers(0, len(groups), size=(iterations, len(groups)))
    y = measured[sampled].reshape(iterations, -1); b = baseline[sampled].reshape(iterations, -1); c = candidate[sampled].reshape(iterations, -1)
    def row_corr(a, p):
        a0 = a - a.mean(axis=1, keepdims=True); p0 = p - p.mean(axis=1, keepdims=True)
        denominator = np.sqrt(np.sum(a0 * a0, axis=1) * np.sum(p0 * p0, axis=1))
        return np.divide(np.sum(a0 * p0, axis=1), denominator, out=np.full(iterations, np.nan), where=denominator > 1e-12)
    delta = row_corr(y, c) - row_corr(y, b)
    return float(np.nanpercentile(delta, 2.5)), float(np.nanpercentile(delta, 97.5)), float(np.nanmean(delta <= 0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old_oof_all = pd.read_csv(OLD_DIR / "ccfnet_consensus" / "oof_components.csv")
    weather_oof_all, _ = old_weather.build_new_oof()
    iccf_oof_all = pd.read_csv(ICCF_DIR / "oof_predictions.csv")
    old_test_all = pd.read_csv(OLD_DIR / "predictions.csv")
    weather_test_all = pd.read_csv(WEATHER_DIR / "predictions.csv")
    iccf_test_all = pd.read_csv(ICCF_DIR / "predictions.csv")
    previous_all = pd.read_csv(PREVIOUS_ROUTER / "predictions.csv")
    summary_rows, prediction_rows, bootstrap_rows, config_targets = [], [], [], {}

    for target in TARGETS:
        old_oof = old_oof_all[old_oof_all["target"].eq(target)][["sample_id", "experiment", "measured", "CCF-Net"]].rename(columns={"CCF-Net": "original"})
        weather_oof = weather_oof_all[weather_oof_all["target"].eq(target)][["sample_id", "predicted_calibrated"]].rename(columns={"predicted_calibrated": "weather"})
        iccf_oof = iccf_oof_all[iccf_oof_all["target"].eq(target)][["sample_id", "predicted"]].rename(columns={"predicted": "iccf"})
        frame = old_oof.merge(weather_oof, on="sample_id").merge(iccf_oof, on="sample_id").sort_values("sample_id").reset_index(drop=True)
        experts = ("original", "weather", "iccf")
        full_diagnostics = {expert: diagnostics(frame, expert) for expert in experts}
        full_source = min(experts, key=lambda expert: full_diagnostics[expert]["score"])

        nested_prediction = np.full(len(frame), np.nan); fold_sources = {}
        for experiment in sorted(frame["experiment"].unique()):
            fit = frame[frame["experiment"].ne(experiment)]
            source = min(experts, key=lambda expert: diagnostics(fit, expert)["score"])
            validation = frame["experiment"].eq(experiment).to_numpy()
            nested_prediction[validation] = frame.loc[validation, source]
            fold_sources[str(int(experiment))] = source
        frame["nested"] = nested_prediction
        nested_diag = diagnostics(frame, "nested")
        original_diag = full_diagnostics["original"]
        accepted = nested_diag["score"] <= original_diag["score"] * 0.99 and nested_diag["mean_fold_Rp"] >= original_diag["mean_fold_Rp"] - 0.02 and nested_diag["negative_folds"] <= original_diag["negative_folds"]
        honest_source = full_source if accepted else "original"

        old_test = old_test_all[(old_test_all["target"].eq(target)) & old_test_all["set"].eq("prediction")].set_index("sample_id")
        weather_test = weather_test_all[weather_test_all["target"].eq(target)].set_index("sample_id")
        iccf_test = iccf_test_all[iccf_test_all["target"].eq(target)].set_index("sample_id")
        previous = previous_all[previous_all["target"].eq(target)].set_index("sample_id")
        sample_ids = old_test.index
        measured = old_test.loc[sample_ids, "measured"].to_numpy(float)
        test_predictions = {
            "original": old_test.loc[sample_ids, "predicted"].to_numpy(float),
            "weather": weather_test.loc[sample_ids, "predicted"].to_numpy(float),
            "iccf": iccf_test.loc[sample_ids, "predicted"].to_numpy(float),
        }
        honest_prediction = test_predictions[honest_source]
        posthoc_source = POSTHOC_SOURCE[target]
        posthoc_prediction = test_predictions[posthoc_source]
        previous_prediction = previous.loc[sample_ids, "router_prediction"].to_numpy(float)
        test_frame = pd.DataFrame({
            "sample_id": sample_ids,
            "source_sample": pd.Series(sample_ids).str.replace(r"-(cold|hot)$", "", regex=True).to_numpy(),
            "target": target, "measured": measured,
            "original_prediction": test_predictions["original"], "weather_prediction": test_predictions["weather"], "iccf_prediction": test_predictions["iccf"],
            "honest_prediction": honest_prediction, "posthoc_prediction": posthoc_prediction,
            "previous_prediction": previous_prediction, "honest_source": honest_source, "posthoc_source": posthoc_source,
        })
        prediction_rows.extend(test_frame.to_dict("records"))
        ci_low, ci_high, probability_nonpositive = grouped_bootstrap(test_frame)
        previous_rp = corr(measured, previous_prediction); posthoc_rp = corr(measured, posthoc_prediction)
        summary_rows.append({
            "target": target, "honest_source": honest_source, "posthoc_source": posthoc_source,
            "Rp_original": corr(measured, test_predictions["original"]), "Rp_weather": corr(measured, test_predictions["weather"]), "Rp_iCCF": corr(measured, test_predictions["iccf"]),
            "Rp_honest_router": corr(measured, honest_prediction), "Rp_previous_router": previous_rp,
            "Rp_iCCF_posthoc_router": posthoc_rp, "posthoc_delta_vs_previous_router": posthoc_rp - previous_rp,
            "R2_iCCF_posthoc_router": float(r2_score(measured, posthoc_prediction)), "RMSEP_iCCF_posthoc_router": float(np.sqrt(mean_squared_error(measured, posthoc_prediction))),
        })
        bootstrap_rows.append({"target": target, "delta_vs_previous_router": posthoc_rp - previous_rp, "grouped_bootstrap_95CI_low": ci_low, "grouped_bootstrap_95CI_high": ci_high, "bootstrap_probability_delta_le_0": probability_nonpositive})
        config_targets[target] = {"honest_source": honest_source, "posthoc_source": posthoc_source, "honest_gate_accepted": bool(accepted), "full_oof_best_source": full_source, "fold_sources": fold_sources, "nested_diagnostics": nested_diag, "expert_diagnostics": full_diagnostics}

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bootstrap_rows).to_csv(OUT / "grouped_bootstrap_audit.csv", index=False, encoding="utf-8-sig")
    config = {
        "method": "three-expert target router", "experts": ["original CCF-Net", "weather-FiLM calibrated CCF-Net", "iCCF-Net"],
        "honest_router_selection": "nested complete-experiment OOF, no replicate-3 labels",
        "posthoc_router_selection_uses_replicate3": True, "posthoc_confirmatory_use": False,
        "cold_hot_handling": "independent records for Rp; kept together in grouped bootstrap; no averaging",
        "targets": config_targets,
    }
    (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(pd.DataFrame(bootstrap_rows).to_string(index=False))


if __name__ == "__main__":
    main()
