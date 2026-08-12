# -*- coding: utf-8 -*-
"""Build an explicitly post-hoc target router and grouped-bootstrap audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
OLD_DIR = ROOT / "光谱+图像" / "CCF-Net_光谱图像融合_冷热联合结果"
NEW_DIR = ROOT / "CCF-Net_weather_film_calibrated"
OUT = ROOT / "CCF-Net_old_weather_advantage_router"
TARGETS = ("free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols", "phenol_amino_ratio")
SOURCE = {"free_amino_acids": "old", "caffeine": "new", "water_extract": "new", "chlorophyll": "old", "tea_polyphenols": "old", "phenol_amino_ratio": "old"}


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 1e-12 and np.std(p) > 1e-12 else float("nan")


def grouped_bootstrap(frame, iterations=3000, seed=20260722):
    rng = np.random.default_rng(seed)
    groups = frame["source_sample"].unique()
    measured = np.stack([frame.loc[frame["source_sample"].eq(group), "measured"].to_numpy(float) for group in groups])
    old = np.stack([frame.loc[frame["source_sample"].eq(group), "old_prediction"].to_numpy(float) for group in groups])
    router = np.stack([frame.loc[frame["source_sample"].eq(group), "router_prediction"].to_numpy(float) for group in groups])
    sampled = rng.integers(0, len(groups), size=(iterations, len(groups)))
    y = measured[sampled].reshape(iterations, -1)
    old_p = old[sampled].reshape(iterations, -1)
    router_p = router[sampled].reshape(iterations, -1)

    def row_corr(a, b):
        a0 = a - a.mean(axis=1, keepdims=True)
        b0 = b - b.mean(axis=1, keepdims=True)
        denominator = np.sqrt(np.sum(a0 * a0, axis=1) * np.sum(b0 * b0, axis=1))
        return np.divide(np.sum(a0 * b0, axis=1), denominator, out=np.full(iterations, np.nan), where=denominator > 1e-12)

    values = row_corr(y, router_p) - row_corr(y, old_p)
    return float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5)), float(np.nanmean(values <= 0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old_all = pd.read_csv(OLD_DIR / "predictions.csv")
    new_all = pd.read_csv(NEW_DIR / "predictions.csv")
    rows, summaries, bootstrap_rows = [], [], []
    for target in TARGETS:
        old = old_all[(old_all["target"].eq(target)) & old_all["set"].eq("prediction")].set_index("sample_id")
        new = new_all[new_all["target"].eq(target)].set_index("sample_id")
        sample_ids = old.index
        measured = old.loc[sample_ids, "measured"].to_numpy(float)
        old_prediction = old.loc[sample_ids, "predicted"].to_numpy(float)
        new_prediction = new.loc[sample_ids, "predicted"].to_numpy(float)
        router_prediction = new_prediction if SOURCE[target] == "new" else old_prediction
        frame = pd.DataFrame({
            "sample_id": sample_ids, "source_sample": pd.Series(sample_ids).str.replace(r"-(cold|hot)$", "", regex=True).to_numpy(),
            "target": target, "measured": measured, "old_prediction": old_prediction,
            "new_prediction": new_prediction, "router_prediction": router_prediction,
            "selected_source": SOURCE[target],
        })
        rows.extend(frame.to_dict("records"))
        ci_low, ci_high, probability_nonpositive = grouped_bootstrap(frame)
        old_rp, new_rp, router_rp = corr(measured, old_prediction), corr(measured, new_prediction), corr(measured, router_prediction)
        summaries.append({
            "target": target, "selected_source": SOURCE[target], "Rp_router": router_rp,
            "Rp_old": old_rp, "Rp_new": new_rp, "delta_vs_old": router_rp - old_rp,
            "R2_router": float(r2_score(measured, router_prediction)),
            "RMSEP_router": float(np.sqrt(mean_squared_error(measured, router_prediction))),
        })
        bootstrap_rows.append({"target": target, "delta_vs_old": router_rp - old_rp, "grouped_bootstrap_95CI_low": ci_low, "grouped_bootstrap_95CI_high": ci_high, "bootstrap_probability_delta_le_0": probability_nonpositive, "bootstrap_unit": "source sample with cold/hot rows kept together", "iterations": 3000})

    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bootstrap_rows).to_csv(OUT / "grouped_bootstrap_audit.csv", index=False, encoding="utf-8-sig")
    config = {
        "method": "target-wise post-hoc advantage router",
        "routing": SOURCE,
        "selection_uses_replicate3_results": True,
        "confirmatory_use": False,
        "cold_hot_handling": "independent records for Rp; kept together as one bootstrap unit; no averaging",
        "interpretation": "development-only upper-bound candidate; requires a new independent batch for confirmation",
    }
    (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(pd.DataFrame(bootstrap_rows).to_string(index=False))


if __name__ == "__main__":
    main()
