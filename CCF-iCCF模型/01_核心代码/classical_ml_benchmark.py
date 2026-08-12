# -*- coding: utf-8 -*-
"""Leakage-controlled classical ML benchmark for the CCF-Net dataset."""
from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_DIR = ROOT / "数据"
OUT_DIR = HERE / "classical_benchmark"
OUT_DIR.mkdir(exist_ok=True)

DATE_TO_EXPERIMENT = {
    "2025.8.15": 1, "2025.08.15": 1,
    "2025.8.22": 2, "2025.08.22": 2,
    "2025.8.29": 3, "2025.08.29": 3,
    "2025.9.5": 4, "2025.09.05": 4,
}
TREATMENT_TO_CODE = {
    "空白": "CK", "空白对照": "CK", "黄腐酸钾": "KH", "虾青素": "AS",
    "虾红素": "CA", "安必神": "An", "黄腐酸钾+虾青素": "KH+AS",
    "黄腐酸钾+虾红素": "KH+CA", "黄腐酸钾+安必神": "KH+An",
}
CODE_TO_TREATMENT = {value: key for key, value in TREATMENT_TO_CODE.items()}
IMAGE_INDEX_TO_CODE = {1: "CK", 2: "An", 3: "CA", 4: "AS", 5: "KH", 6: "KH+An", 7: "KH+CA", 8: "KH+AS"}
TARGET_SPECS = [
    ("free_amino_acids", 0, 3),
    ("caffeine", 1, 4),
    ("water_extract", 2, 4),
    ("chlorophyll", 3, 6),
    ("tea_polyphenols", 4, 3),
]
DIRECT_TARGETS = [item[0] for item in TARGET_SPECS]
TARGETS = DIRECT_TARGETS + ["phenol_amino_ratio"]
MODALITIES = ("image_only", "spectra_only", "image_spectra_fusion")
SEED = 20260721


def parse_label(label: object) -> tuple[int, str, str]:
    parts = str(label).split("-")
    date = str(parts[0]).replace(".0", "")
    treatment = "-".join(parts[2:])
    return DATE_TO_EXPERIMENT[date], parts[1], TREATMENT_TO_CODE[treatment]


def load_targets() -> pd.DataFrame:
    keys = ["experiment", "treatment_code", "replicate"]
    table = pd.MultiIndex.from_product(
        [[1, 2, 3, 4], sorted(CODE_TO_TREATMENT), [1, 2, 3]], names=keys,
    ).to_frame(index=False)
    workbook = DATA_DIR / "数据.xlsx"
    for target, sheet_idx, value_col in TARGET_SPECS:
        frame = pd.read_excel(workbook, sheet_name=sheet_idx)
        parsed = frame.iloc[:, 1].ffill().map(parse_label)
        values = pd.DataFrame(parsed.tolist(), columns=["experiment", "drying_mode", "treatment_code"])
        values["replicate"] = values.groupby(["experiment", "drying_mode", "treatment_code"]).cumcount() + 1
        values[target] = pd.to_numeric(frame.iloc[:, value_col], errors="coerce")
        values = values.dropna(subset=[target])
        wide = values.pivot_table(index=keys, columns="drying_mode", values=target, aggfunc="first").reset_index()
        wide = wide.rename(columns={"冷干燥": f"{target}_cold", "热干燥": f"{target}_hot"})
        table = table.merge(wide[keys + [f"{target}_cold", f"{target}_hot"]], on=keys, how="left")
    table["source_sample_id"] = table["experiment"].astype(str) + "-" + table["treatment_code"] + "-" + table["replicate"].astype(str)
    rows = []
    for drying_code, drying_mode in enumerate(("cold", "hot")):
        frame = table.copy()
        frame["drying_mode"] = drying_mode
        frame["drying_code"] = float(drying_code)
        frame["sample_id"] = frame["source_sample_id"] + "-" + drying_mode
        for target in DIRECT_TARGETS:
            frame[target] = frame[f"{target}_{drying_mode}"]
        frame["phenol_amino_ratio"] = frame["tea_polyphenols"] / frame["free_amino_acids"]
        rows.append(frame)
    return pd.concat(rows, ignore_index=True).sort_values(["experiment", "treatment_code", "replicate", "drying_code"]).reset_index(drop=True)


def snv(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    std[std < 1e-12] = 1.0
    return (x - mean) / std


def load_spectral_features(table: pd.DataFrame, bins: int = 128) -> np.ndarray:
    rows, spectra = [], []
    for path in sorted((DATA_DIR / "光谱").glob("2025.*/*.xlsx")):
        match = re.match(r"(?P<exp>\d+)-(?P<treat>.+)-(?P<rep>\d+)\.xlsx$", path.name)
        if match is None:
            continue
        frame = pd.read_excel(path)
        refl_cols = [column for column in frame.columns if "反射率" in str(column)] or list(frame.columns[1::2])
        reflectance = frame[refl_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).to_numpy(float)
        rows.append((int(match.group("exp")), match.group("treat"), int(match.group("rep"))))
        spectra.append(reflectance)
    meta = pd.DataFrame(rows, columns=["experiment", "treatment_code", "replicate"])
    meta["spectra_row"] = np.arange(len(meta))
    indices = table.merge(meta, on=["experiment", "treatment_code", "replicate"], how="left", sort=False)["spectra_row"].to_numpy(int)
    raw = np.vstack(spectra)[indices]
    base = snv(raw)
    first = snv(np.gradient(base, axis=1))
    second = snv(np.gradient(first, axis=1))
    channels = np.stack([base, first, second], axis=1)
    edges = np.linspace(0, channels.shape[2], bins + 1, dtype=int)
    pooled = [channels[:, :, edges[i]:edges[i + 1]].mean(axis=2) for i in range(bins)]
    return np.concatenate(pooled, axis=1).astype(np.float32)


def crop_image(path: Path, size: int = 96) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image)
    foreground = np.any(pixels < 245, axis=2)
    if foreground.any():
        ys, xs = np.where(foreground)
        pad = max(8, int(0.04 * max(image.size)))
        image = image.crop((
            max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(image.width, int(xs.max()) + pad + 1), min(image.height, int(ys.max()) + pad + 1),
        ))
    return np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def load_image_features(table: pd.DataFrame) -> np.ndarray:
    image_map = {}
    for path in (DATA_DIR / "teaimage").glob("*/*.bmp"):
        match = re.match(r"(?P<exp>\d+)-(?P<treat>\d+)-(?P<rep>\d+)\.bmp$", path.name, re.I)
        if match:
            key = (int(match.group("exp")), IMAGE_INDEX_TO_CODE[int(match.group("treat"))], int(match.group("rep")))
            image_map[key] = path
    images = np.stack([crop_image(image_map[(int(row.experiment), row.treatment_code, int(row.replicate))]) for row in table.itertuples()])
    images = images.transpose(0, 3, 1, 2)
    features = [images.mean(axis=(2, 3)), images.std(axis=(2, 3))]
    for quantile in (0.10, 0.25, 0.50, 0.75, 0.90):
        features.append(np.quantile(images, quantile, axis=(2, 3)))
    for row_indices in np.array_split(np.arange(images.shape[2]), 4):
        for col_indices in np.array_split(np.arange(images.shape[3]), 4):
            features.append(images[:, :, row_indices][:, :, :, col_indices].mean(axis=(2, 3)))
    red, green, blue = images[:, 0], images[:, 1], images[:, 2]
    denominator = (red + green + blue).mean(axis=(1, 2)) + 1e-6
    features.append(((2 * green - red - blue).mean(axis=(1, 2)) / denominator)[:, None])
    return np.concatenate(features, axis=1).astype(np.float32)


def target_scaled(regressor):
    return TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())


def model_families(feature_count: int) -> dict[str, dict[str, object]]:
    max_pca = max(2, min(40, feature_count, 80))
    pca_values = sorted(set(min(value, max_pca) for value in (8, 16, 32, 40)))
    return {
        "PLSR": {
            f"components={components}": target_scaled(PLSRegression(n_components=components, scale=True, max_iter=1000))
            for components in (2, 3, 4, 6, 8)
        },
        "Ridge": {
            f"alpha={alpha:g}": target_scaled(Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=alpha))]))
            for alpha in (0.1, 1.0, 10.0, 100.0)
        },
        "PCR": {
            f"pc={components};alpha={alpha:g}": target_scaled(Pipeline([
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=components, random_state=SEED)),
                ("model", Ridge(alpha=alpha)),
            ]))
            for components in pca_values for alpha in (0.1, 1.0, 10.0)
        },
        "SVR-RBF": {
            f"pc={components};C={c:g}": target_scaled(Pipeline([
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=components, random_state=SEED)),
                ("model", SVR(kernel="rbf", C=c, epsilon=0.08, gamma="scale")),
            ]))
            for components in pca_values for c in (0.3, 1.0, 3.0)
        },
        "RandomForest": {
            f"depth={depth};leaf={leaf}": target_scaled(RandomForestRegressor(
                n_estimators=150, max_depth=depth, min_samples_leaf=leaf,
                max_features=0.7, random_state=SEED, n_jobs=1,
            ))
            for depth in (3, 6, None) for leaf in (2, 4)
        },
        "ExtraTrees": {
            f"depth={depth};leaf={leaf}": target_scaled(ExtraTreesRegressor(
                n_estimators=150, max_depth=depth, min_samples_leaf=leaf,
                max_features=0.7, random_state=SEED, n_jobs=1,
            ))
            for depth in (3, 6, None) for leaf in (2, 4)
        },
    }


def corr(y: np.ndarray, prediction: np.ndarray) -> float:
    y = np.asarray(y, float) - np.mean(y)
    prediction = np.asarray(prediction, float) - np.mean(prediction)
    denominator = math.sqrt(float(y @ y) * float(prediction @ prediction))
    return float(y @ prediction / denominator) if denominator > 1e-12 else float("nan")


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "Rp": corr(y, prediction),
        "R2": float(r2_score(y, prediction)),
        "RMSEP": float(np.sqrt(mean_squared_error(y, prediction))),
        "MAE": float(mean_absolute_error(y, prediction)),
    }


def main() -> None:
    warnings.filterwarnings("ignore")
    table = load_targets()
    image = load_image_features(table)
    spectra = load_spectral_features(table)
    drying = table[["drying_code"]].to_numpy(np.float32)
    feature_sets = {
        "image_only": np.concatenate([image, drying], axis=1),
        "spectra_only": np.concatenate([spectra, drying], axis=1),
        "image_spectra_fusion": np.concatenate([image, spectra, drying], axis=1),
    }
    train_mask = table["replicate"].isin([1, 2]).to_numpy()
    test_mask = table["replicate"].eq(3).to_numpy()
    train_indices = np.flatnonzero(train_mask)
    test_indices = np.flatnonzero(test_mask)
    experiments = table["experiment"].to_numpy()

    selected_rows, prediction_rows, search_rows = [], [], []
    for modality, features in feature_sets.items():
        families = model_families(features.shape[1])
        for target in TARGETS:
            y = table[target].to_numpy(float)
            for family, candidates in families.items():
                best = None
                for config, template in candidates.items():
                    oof = np.full(len(train_indices), np.nan)
                    for experiment in sorted(np.unique(experiments[train_indices])):
                        validation = experiments[train_indices] == experiment
                        fitting = ~validation
                        model = clone(template)
                        model.fit(features[train_indices[fitting]], y[train_indices[fitting]])
                        oof[validation] = np.asarray(model.predict(features[train_indices[validation]])).reshape(-1)
                    cv_rp = corr(y[train_indices], oof)
                    cv_rmse = float(np.sqrt(mean_squared_error(y[train_indices], oof)))
                    cv_score = cv_rmse / max(float(np.std(y[train_indices])), 1e-8) + 0.20 * (1.0 - cv_rp)
                    search_rows.append({
                        "modality": modality, "target": target, "algorithm": family,
                        "configuration": config, "cv_score": cv_score, "cv_Rp": cv_rp, "cv_RMSE": cv_rmse,
                    })
                    if best is None or cv_score < best[0]:
                        best = (cv_score, config, template, cv_rp, cv_rmse)
                assert best is not None
                cv_score, config, template, cv_rp, cv_rmse = best
                model = clone(template).fit(features[train_indices], y[train_indices])
                test_prediction = np.asarray(model.predict(features[test_indices])).reshape(-1)
                result = metrics(y[test_indices], test_prediction)
                selected_rows.append({
                    "modality": modality, "target": target, "algorithm": family,
                    "configuration": config, "n_train": len(train_indices), "n_test": len(test_indices),
                    "cv_score": cv_score, "cv_Rp": cv_rp, "cv_RMSE": cv_rmse, **result,
                })
                for local_idx, row_idx in enumerate(test_indices):
                    prediction_rows.append({
                        "sample_id": table.loc[row_idx, "sample_id"],
                        "source_sample_id": table.loc[row_idx, "source_sample_id"],
                        "experiment": int(table.loc[row_idx, "experiment"]),
                        "treatment_code": table.loc[row_idx, "treatment_code"],
                        "replicate": int(table.loc[row_idx, "replicate"]),
                        "drying_mode": table.loc[row_idx, "drying_mode"],
                        "modality": modality, "target": target, "algorithm": family,
                        "measured": y[row_idx], "predicted": test_prediction[local_idx],
                    })
                print(modality, target, family, f"CV Rp={cv_rp:.3f}", f"test Rp={result['Rp']:.3f}", flush=True)

    selected = pd.DataFrame(selected_rows)
    predictions = pd.DataFrame(prediction_rows)
    search = pd.DataFrame(search_rows)
    selected.to_csv(OUT_DIR / "classical_selected_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUT_DIR / "classical_test_predictions.csv", index=False, encoding="utf-8-sig")
    search.to_csv(OUT_DIR / "classical_cv_search.csv", index=False, encoding="utf-8-sig")

    best_classical = selected.loc[selected.groupby(["modality", "target"])["cv_score"].idxmin()].copy()
    ccf = pd.read_csv(HERE / "ccfnet_all_modalities_summary.csv")
    ccf = ccf[["modality", "target", "Rp", "R2", "RMSEP", "MAE"]].rename(columns={
        "Rp": "CCF_Rp", "R2": "CCF_R2", "RMSEP": "CCF_RMSEP", "MAE": "CCF_MAE",
    })
    comparison = best_classical.merge(ccf, on=["modality", "target"], how="left")
    comparison["CCF_Rp_advantage"] = comparison["CCF_Rp"] - comparison["Rp"]
    comparison["CCF_R2_advantage"] = comparison["CCF_R2"] - comparison["R2"]
    comparison.to_csv(OUT_DIR / "ccf_vs_best_classical.csv", index=False, encoding="utf-8-sig")

    pivot = selected.pivot_table(index=["modality", "target"], columns="algorithm", values="Rp").reset_index()
    pivot = pivot.merge(ccf[["modality", "target", "CCF_Rp"]], on=["modality", "target"], how="left")
    pivot.to_csv(OUT_DIR / "rp_by_algorithm.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "algorithms": list(model_families(100)),
        "split": "replicates 1-2 train; replicate 3 test",
        "selection": "complete-experiment OOF within training rows",
        "paired_rows_same_fold": True,
        "metadata_inputs": ["drying_code"],
        "excluded_inputs": ["weather", "treatment_code", "experiment"],
        "test_labels_used_for_selection": False,
        "image_features": int(image.shape[1]),
        "spectral_features": int(spectra.shape[1]),
    }
    (OUT_DIR / "benchmark_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT_DIR / "ccf_vs_best_classical.csv", flush=True)


if __name__ == "__main__":
    main()
