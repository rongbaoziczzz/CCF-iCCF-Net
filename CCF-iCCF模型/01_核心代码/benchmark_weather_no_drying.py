# -*- coding: utf-8 -*-
"""PLSR, linear SVR and Bayesian GPR with weather context and no drying input."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, r2_score

import basic_non_tree_benchmark as basic
import classical_ml_benchmark as base


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "classical_weather_no_drying"
ALGORITHMS = ("PLSR", "SVR-Linear", "Bayesian-GPR")
EXPERIMENT_TO_DATE = {1: "2025-08-15", 2: "2025-08-22", 3: "2025-08-29", 4: "2025-09-05"}


def corr(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    if np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def load_weather():
    frame = pd.read_excel(ROOT / "数据" / "天气.xlsx")
    frame = frame.rename(columns={frame.columns[0]: "date", frame.columns[1]: "temp_high", frame.columns[2]: "temp_low", frame.columns[3]: "temp_range"})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in ("temp_high", "temp_low", "temp_range"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for index, prefix in ((4, "day"), (5, "night")):
        for token in sorted(set(frame.iloc[:, index].dropna().astype(str))):
            frame[f"weather_{prefix}_{token}"] = frame.iloc[:, index].astype(str).str.contains(token, regex=False).astype(float)
    columns = [column for column in frame.columns if column.startswith("temp_") or column.startswith("weather_")]
    rows = []
    for experiment, date_text in EXPERIMENT_TO_DATE.items():
        end = pd.to_datetime(date_text)
        window = frame[(frame["date"] >= end - pd.Timedelta(days=6)) & (frame["date"] <= end)]
        row = {"experiment": experiment}
        row.update({f"{column}_mean": float(window[column].mean()) if len(window) else 0.0 for column in columns})
        rows.append(row)
    return pd.DataFrame(rows).fillna(0.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = base.load_targets()
    image = base.load_image_features(table)
    spectra = base.load_spectral_features(table)
    weather = load_weather()
    weather_columns = [column for column in weather.columns if column != "experiment"]
    weather_lookup = table[["experiment"]].merge(weather, on="experiment", how="left")[weather_columns].to_numpy(np.float32)
    features = np.concatenate([image, spectra, weather_lookup], axis=1)
    train_mask = table["replicate"].isin([1, 2]).to_numpy()
    test_mask = table["replicate"].eq(3).to_numpy()
    train_indices = np.flatnonzero(train_mask)
    test_indices = np.flatnonzero(test_mask)
    experiments = table["experiment"].to_numpy(int)
    families = basic.candidates()
    result_rows, prediction_rows, oof_rows, search_rows = [], [], [], []

    for target in base.TARGETS:
        y = table[target].to_numpy(float)
        for algorithm in ALGORITHMS:
            best = None
            for configuration, template in families[algorithm].items():
                oof = np.full(len(train_indices), np.nan)
                for experiment in sorted(np.unique(experiments[train_indices])):
                    validation = experiments[train_indices] == experiment
                    model = clone(template).fit(features[train_indices[~validation]], y[train_indices[~validation]])
                    oof[validation] = np.asarray(model.predict(features[train_indices[validation]])).reshape(-1)
                cv_rp = corr(y[train_indices], oof)
                cv_rmse = float(np.sqrt(mean_squared_error(y[train_indices], oof)))
                score = cv_rmse / max(float(np.std(y[train_indices])), 1e-8) + 0.20 * (1.0 - cv_rp)
                search_rows.append({"target": target, "algorithm": algorithm, "configuration": configuration, "cv_score": score, "cv_Rp": cv_rp, "cv_RMSE": cv_rmse})
                if best is None or score < best[0]:
                    best = (score, configuration, template, oof, cv_rp, cv_rmse)
            score, configuration, template, oof, cv_rp, cv_rmse = best
            model = clone(template).fit(features[train_mask], y[train_mask])
            prediction = np.asarray(model.predict(features[test_mask])).reshape(-1)
            test_y = y[test_mask]
            result_rows.append({
                "target": target, "algorithm": algorithm, "configuration": configuration,
                "OOF_Rp": cv_rp, "OOF_RMSE": cv_rmse,
                "Rp": corr(test_y, prediction), "R2": float(r2_score(test_y, prediction)),
                "RMSEP": float(np.sqrt(mean_squared_error(test_y, prediction))),
            })
            for local_index, row_index in enumerate(train_indices):
                oof_rows.append({"sample_id": table.loc[row_index, "sample_id"], "experiment": experiments[row_index], "target": target, "algorithm": algorithm, "measured": y[row_index], "predicted": oof[local_index]})
            for local_index, row_index in enumerate(test_indices):
                prediction_rows.append({"sample_id": table.loc[row_index, "sample_id"], "experiment": experiments[row_index], "target": target, "algorithm": algorithm, "measured": test_y[local_index], "predicted": prediction[local_index]})
            print(target, algorithm, f"OOF={cv_rp:.3f}", f"Rp={result_rows[-1]['Rp']:.3f}", flush=True)

    pd.DataFrame(result_rows).to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(search_rows).to_csv(OUT / "cv_search.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oof_rows).to_csv(OUT / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    config = {
        "features": "image + spectrum + seven-day weather summary",
        "weather_columns": weather_columns, "drying_code_used": False,
        "cold_hot_handling": "independent rows; pooled Rp; no averaging",
        "split": "replicate 1-2 train; replicate 3 test",
        "hyperparameter_selection": "leave-one-complete-experiment-out on training rows",
        "test_label_selection": False,
        "warning": "weather is constant within experiment and can act as an experiment identifier",
    }
    (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
