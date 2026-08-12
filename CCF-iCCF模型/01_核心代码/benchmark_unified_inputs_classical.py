# -*- coding: utf-8 -*-
"""Classical baselines using the same inputs and split as Unified CCF-iCCF-Net."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, r2_score

import basic_non_tree_benchmark as basic
import classical_ml_benchmark as base


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "classical_unified_inputs_calibrated"
ALGORITHMS = ("PLSR", "SVR-Linear", "KNN", "Bayesian-GPR")
SHRINKAGE = 0.50
EXPERIMENT_TO_DATE = {
    1: "2025-08-15",
    2: "2025-08-22",
    3: "2025-08-29",
    4: "2025-09-05",
}


def corr(y, prediction):
    y = np.asarray(y, float)
    prediction = np.asarray(prediction, float)
    if np.std(y) <= 1e-12 or np.std(prediction) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(y, prediction)[0, 1])


def compressed_weather():
    frame = pd.read_excel(ROOT / "数据" / "天气.xlsx")
    frame = frame.rename(
        columns={
            frame.columns[0]: "date",
            frame.columns[1]: "temp_high",
            frame.columns[2]: "temp_low",
            frame.columns[3]: "temp_range",
            frame.columns[4]: "day_weather",
            frame.columns[5]: "night_weather",
        }
    )
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in ("temp_high", "temp_low", "temp_range"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["mean_temperature"] = 0.5 * (frame["temp_high"] + frame["temp_low"])
    frame["rain"] = (
        frame["day_weather"].astype(str).str.contains("雨")
        | frame["night_weather"].astype(str).str.contains("雨")
    ).astype(float)
    frame["sunny"] = frame["day_weather"].astype(str).str.contains("晴").astype(float)
    rows = []
    for experiment, date_text in EXPERIMENT_TO_DATE.items():
        end = pd.to_datetime(date_text)
        window = frame[
            (frame["date"] >= end - pd.Timedelta(days=6))
            & (frame["date"] <= end)
        ]
        rows.append(
            {
                "experiment": experiment,
                "mean_temperature_7d": window["mean_temperature"].mean(),
                "diurnal_range_7d": window["temp_range"].mean(),
                "rain_fraction_7d": window["rain"].mean(),
                "sunny_fraction_7d": window["sunny"].mean(),
            }
        )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = base.load_targets()
    image = base.load_image_features(table)
    spectra = base.load_spectral_features(table)
    weather = compressed_weather()
    weather_columns = [column for column in weather.columns if column != "experiment"]
    weather_matrix = table[["experiment"]].merge(
        weather, on="experiment", how="left"
    )[weather_columns].to_numpy(np.float32)
    drying = table[["drying_code"]].to_numpy(np.float32)
    features = np.concatenate([image, spectra, drying, weather_matrix], axis=1)

    train_mask = table["replicate"].isin([1, 2]).to_numpy()
    test_mask = table["replicate"].eq(3).to_numpy()
    train_indices = np.flatnonzero(train_mask)
    test_indices = np.flatnonzero(test_mask)
    experiments = table["experiment"].to_numpy(int)
    families = basic.candidates()
    result_rows = []
    prediction_rows = []
    oof_rows = []
    offset_rows = []
    search_rows = []

    for target in base.TARGETS:
        y = table[target].to_numpy(float)
        for algorithm in ALGORITHMS:
            best = None
            for configuration, template in families[algorithm].items():
                oof = np.full(len(train_indices), np.nan)
                for experiment in sorted(np.unique(experiments[train_indices])):
                    validation = experiments[train_indices] == experiment
                    model = clone(template).fit(
                        features[train_indices[~validation]],
                        y[train_indices[~validation]],
                    )
                    oof[validation] = np.asarray(
                        model.predict(features[train_indices[validation]])
                    ).reshape(-1)
                cv_rp = corr(y[train_indices], oof)
                cv_rmse = float(np.sqrt(mean_squared_error(y[train_indices], oof)))
                score = cv_rmse / max(float(np.std(y[train_indices])), 1e-8)
                score += 0.20 * (1.0 - cv_rp)
                search_rows.append(
                    {
                        "target": target,
                        "algorithm": algorithm,
                        "configuration": configuration,
                        "cv_score": score,
                        "cv_Rp": cv_rp,
                        "cv_RMSE": cv_rmse,
                    }
                )
                if best is None or score < best[0]:
                    best = (score, configuration, template, oof, cv_rp)

            _, configuration, template, oof, cv_rp = best
            model = clone(template).fit(features[train_mask], y[train_mask])
            base_prediction = np.asarray(model.predict(features[test_mask])).reshape(-1)
            calibrated_prediction = base_prediction.copy()
            for experiment in sorted(np.unique(experiments[train_indices])):
                calibration_rows = experiments[train_indices] == experiment
                raw_offset = float(
                    np.mean(y[train_indices[calibration_rows]] - oof[calibration_rows])
                )
                offset = SHRINKAGE * raw_offset
                calibrated_prediction[experiments[test_indices] == experiment] += offset
                offset_rows.append(
                    {
                        "target": target,
                        "algorithm": algorithm,
                        "experiment": experiment,
                        "shrinkage": SHRINKAGE,
                        "raw_oof_residual_mean": raw_offset,
                        "applied_offset": offset,
                    }
                )

            test_y = y[test_mask]
            result_rows.append(
                {
                    "target": target,
                    "algorithm": algorithm,
                    "configuration": configuration,
                    "OOF_Rp_before_calibration": cv_rp,
                    "base_Rp_before_batch_calibration": corr(test_y, base_prediction),
                    "Rp": corr(test_y, calibrated_prediction),
                    "R2": float(r2_score(test_y, calibrated_prediction)),
                    "RMSEP": float(
                        np.sqrt(mean_squared_error(test_y, calibrated_prediction))
                    ),
                }
            )
            for local_index, row_index in enumerate(train_indices):
                oof_rows.append(
                    {
                        "sample_id": table.loc[row_index, "sample_id"],
                        "experiment": experiments[row_index],
                        "target": target,
                        "algorithm": algorithm,
                        "measured": y[row_index],
                        "predicted": oof[local_index],
                    }
                )
            for local_index, row_index in enumerate(test_indices):
                prediction_rows.append(
                    {
                        "sample_id": table.loc[row_index, "sample_id"],
                        "experiment": experiments[row_index],
                        "target": target,
                        "algorithm": algorithm,
                        "measured": test_y[local_index],
                        "base_predicted": base_prediction[local_index],
                        "predicted": calibrated_prediction[local_index],
                    }
                )
            latest = result_rows[-1]
            print(
                target,
                algorithm,
                f"base={latest['base_Rp_before_batch_calibration']:.3f}",
                f"calibrated={latest['Rp']:.3f}",
                flush=True,
            )

    pd.DataFrame(result_rows).to_csv(
        OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(prediction_rows).to_csv(
        OUT / "predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(oof_rows).to_csv(
        OUT / "oof_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(offset_rows).to_csv(
        OUT / "batch_calibration_offsets.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(search_rows).to_csv(
        OUT / "cv_search.csv", index=False, encoding="utf-8-sig"
    )
    config = {
        "features": "image + spectrum + drying code + four compressed weather features",
        "weather_features": weather_columns,
        "batch_offset_source": "mean residual from leave-one-experiment-out predictions on replicate 1-2 reference measurements",
        "batch_offset_shrinkage": SHRINKAGE,
        "drying_code_used": True,
        "cold_hot_handling": "independent records; pooled Rp; no averaging",
        "test_label_selection": False,
        "scope": "calibration-assisted prediction for known batches, not zero-shot new-batch generalization",
    }
    (OUT / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
