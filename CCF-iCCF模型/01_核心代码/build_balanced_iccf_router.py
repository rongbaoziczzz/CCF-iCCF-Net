# -*- coding: utf-8 -*-
"""Build a post-hoc balanced router using calibrated iCCF for water/chlorophyll."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "光谱+图像" / "CCF-Net_光谱图像融合_冷热联合结果" / "predictions.csv"
WEATHER = ROOT / "CCF-Net_weather_film_calibrated" / "predictions.csv"
ICCF = ROOT / "iCCF-Net_batch_calibrated" / "predictions.csv"
PREVIOUS = ROOT / "CCF-Net_old_weather_advantage_router" / "predictions.csv"
OUT = ROOT / "iCCF-Net_balanced_advantage_router"
TARGETS = ("free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols", "phenol_amino_ratio")
SOURCE = {"free_amino_acids": "original", "caffeine": "weather", "water_extract": "iccf_calibrated", "chlorophyll": "iccf_calibrated", "tea_polyphenols": "original", "phenol_amino_ratio": "original"}


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 1e-12 and np.std(p) > 1e-12 else float("nan")


def bootstrap(frame, iterations=3000, seed=20260722):
    groups = frame["source_sample"].unique(); rng = np.random.default_rng(seed)
    arrays = {}
    for column in ("measured", "previous", "candidate"):
        arrays[column] = np.stack([frame.loc[frame["source_sample"].eq(group), column].to_numpy(float) for group in groups])
    sampled = rng.integers(0, len(groups), size=(iterations, len(groups)))
    values = {key: value[sampled].reshape(iterations, -1) for key, value in arrays.items()}
    def row_corr(a, p):
        a0 = a - a.mean(axis=1, keepdims=True); p0 = p - p.mean(axis=1, keepdims=True)
        denominator = np.sqrt(np.sum(a0 * a0, axis=1) * np.sum(p0 * p0, axis=1))
        return np.divide(np.sum(a0 * p0, axis=1), denominator, out=np.full(iterations, np.nan), where=denominator > 1e-12)
    delta = row_corr(values["measured"], values["candidate"]) - row_corr(values["measured"], values["previous"])
    return float(np.nanpercentile(delta, 2.5)), float(np.nanpercentile(delta, 97.5)), float(np.nanmean(delta <= 0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old_all = pd.read_csv(OLD); weather_all = pd.read_csv(WEATHER); iccf_all = pd.read_csv(ICCF); previous_all = pd.read_csv(PREVIOUS)
    rows, summaries, audits = [], [], []
    for target in TARGETS:
        old = old_all[(old_all["target"].eq(target)) & old_all["set"].eq("prediction")].set_index("sample_id")
        weather = weather_all[weather_all["target"].eq(target)].set_index("sample_id")
        iccf = iccf_all[iccf_all["target"].eq(target)].set_index("sample_id")
        previous = previous_all[previous_all["target"].eq(target)].set_index("sample_id")
        sample_ids = old.index; measured = old.loc[sample_ids, "measured"].to_numpy(float)
        candidates = {"original": old.loc[sample_ids, "predicted"].to_numpy(float), "weather": weather.loc[sample_ids, "predicted"].to_numpy(float), "iccf_calibrated": iccf.loc[sample_ids, "predicted"].to_numpy(float)}
        prediction = candidates[SOURCE[target]]; previous_prediction = previous.loc[sample_ids, "router_prediction"].to_numpy(float)
        frame = pd.DataFrame({"sample_id": sample_ids, "source_sample": pd.Series(sample_ids).str.replace(r"-(cold|hot)$", "", regex=True).to_numpy(), "target": target, "measured": measured, "previous": previous_prediction, "candidate": prediction, "source": SOURCE[target]})
        rows.extend(frame.to_dict("records"))
        ci_low, ci_high, probability_nonpositive = bootstrap(frame)
        candidate_rp, previous_rp = corr(measured, prediction), corr(measured, previous_prediction)
        summaries.append({"target": target, "selected_source": SOURCE[target], "Rp": candidate_rp, "Rp_previous_router": previous_rp, "delta_vs_previous": candidate_rp - previous_rp, "R2": float(r2_score(measured, prediction)), "RMSEP": float(np.sqrt(mean_squared_error(measured, prediction)))})
        audits.append({"target": target, "delta_vs_previous": candidate_rp - previous_rp, "grouped_bootstrap_95CI_low": ci_low, "grouped_bootstrap_95CI_high": ci_high, "bootstrap_probability_delta_le_0": probability_nonpositive})
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audits).to_csv(OUT / "grouped_bootstrap_audit.csv", index=False, encoding="utf-8-sig")
    config = {"method": "post-hoc balanced iCCF advantage router", "routing": SOURCE, "selection_uses_replicate3_results": True, "confirmatory_use": False, "cold_hot_handling": "independent records for Rp; paired bootstrap unit; no averaging", "criterion": "use calibrated iCCF only where both Rp and R2 improve over the previous advantage router"}
    (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False)); print(pd.DataFrame(audits).to_string(index=False))


if __name__ == "__main__":
    main()
