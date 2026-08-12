# -*- coding: utf-8 -*-
"""Basic non-tree regression benchmark using the current CCF-Net split."""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import DotProduct
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import classical_ml_benchmark as base


HERE = Path(__file__).resolve().parent
OUT = HERE / "classical_benchmark"
TARGET_LABELS = {
    "free_amino_acids": "游离氨基酸",
    "caffeine": "咖啡因",
    "water_extract": "水浸出物",
    "chlorophyll": "叶绿素",
    "tea_polyphenols": "茶多酚",
    "phenol_amino_ratio": "酚氨比",
}
ALGORITHM_ORDER = ["MLR", "PLSR", "Bayesian-GPR", "SVR-Linear", "SVR-RBF", "KNN"]


def corr(y: np.ndarray, prediction: np.ndarray) -> float:
    y0 = np.asarray(y, float) - float(np.mean(y))
    p0 = np.asarray(prediction, float) - float(np.mean(prediction))
    denominator = math.sqrt(float(y0 @ y0) * float(p0 @ p0))
    return float(y0 @ p0 / denominator) if denominator > 1e-12 else float("nan")


def target_scaled(regressor: object):
    return base.target_scaled(regressor)


def candidates() -> dict[str, dict[str, object]]:
    scaled = lambda model: Pipeline([("scale", StandardScaler()), ("model", model)])
    return {
        "MLR": {
            "ordinary_least_squares": target_scaled(scaled(LinearRegression())),
        },
        "PLSR": {
            f"components={components}": target_scaled(
                PLSRegression(n_components=components, scale=True, max_iter=1000)
            )
            for components in (2, 3, 4, 6, 8)
        },
        "Bayesian-GPR": {
            "linear_kernel_gaussian_process": target_scaled(scaled(
                GaussianProcessRegressor(
                    kernel=DotProduct(sigma_0=1.0), alpha=1e-2,
                    normalize_y=False, random_state=base.SEED,
                )
            )),
        },
        "SVR-Linear": {
            f"C={c:g};epsilon={epsilon:g}": target_scaled(
                scaled(SVR(kernel="linear", C=c, epsilon=epsilon))
            )
            for c in (0.1, 1.0, 10.0)
            for epsilon in (0.05, 0.10)
        },
        "SVR-RBF": {
            f"C={c:g};epsilon={epsilon:g}": target_scaled(
                scaled(SVR(kernel="rbf", C=c, epsilon=epsilon, gamma="scale"))
            )
            for c in (0.3, 1.0, 3.0)
            for epsilon in (0.05, 0.10)
        },
        "KNN": {
            f"neighbors={neighbors}": target_scaled(
                scaled(KNeighborsRegressor(n_neighbors=neighbors, weights="uniform"))
            )
            for neighbors in (3, 5, 7, 11)
        },
    }


def main() -> None:
    warnings.filterwarnings("ignore")
    table = base.load_targets()
    image = base.load_image_features(table)
    spectra = base.load_spectral_features(table)
    drying = table[["drying_code"]].to_numpy(np.float32)
    features = np.concatenate([image, spectra, drying], axis=1)
    train_mask = table["replicate"].isin([1, 2]).to_numpy()
    test_mask = table["replicate"].eq(3).to_numpy()
    train_indices = np.flatnonzero(train_mask)
    test_indices = np.flatnonzero(test_mask)
    experiments = table["experiment"].to_numpy(int)

    result_rows = []
    search_rows = []
    prediction_rows = []
    families = candidates()
    for target in base.TARGETS:
        y = table[target].to_numpy(float)
        for algorithm, configurations in families.items():
            best = None
            for configuration, template in configurations.items():
                oof = np.full(len(train_indices), np.nan)
                for experiment in sorted(np.unique(experiments[train_indices])):
                    validation = experiments[train_indices] == experiment
                    fitting = ~validation
                    model = clone(template)
                    model.fit(features[train_indices[fitting]], y[train_indices[fitting]])
                    oof[validation] = np.asarray(model.predict(features[train_indices[validation]])).reshape(-1)
                cv_rp = corr(y[train_indices], oof)
                cv_rmse = float(np.sqrt(mean_squared_error(y[train_indices], oof)))
                score = cv_rmse / max(float(np.std(y[train_indices])), 1e-8) + 0.20 * (1.0 - cv_rp)
                search_rows.append({
                    "target": target,
                    "algorithm": algorithm,
                    "configuration": configuration,
                    "cv_score": score,
                    "cv_Rp": cv_rp,
                    "cv_RMSE": cv_rmse,
                })
                if best is None or score < best[0]:
                    best = (score, configuration, template, cv_rp, cv_rmse)

            assert best is not None
            score, configuration, template, cv_rp, cv_rmse = best
            model = clone(template).fit(features[train_mask], y[train_mask])
            prediction = np.asarray(model.predict(features[test_mask])).reshape(-1)
            test_y = y[test_mask]
            rp = corr(test_y, prediction)
            result_rows.append({
                "target": target,
                "algorithm": algorithm,
                "configuration": configuration,
                "n_train": int(train_mask.sum()),
                "n_test": int(test_mask.sum()),
                "cv_score": score,
                "cv_Rp": cv_rp,
                "Rp": rp,
                "R2": float(r2_score(test_y, prediction)),
                "RMSEP": float(np.sqrt(mean_squared_error(test_y, prediction))),
                "MAE": float(mean_absolute_error(test_y, prediction)),
            })
            for local_index, row_index in enumerate(test_indices):
                prediction_rows.append({
                    "sample_id": table.loc[row_index, "sample_id"],
                    "drying_mode": table.loc[row_index, "drying_mode"],
                    "target": target,
                    "algorithm": algorithm,
                    "measured": test_y[local_index],
                    "predicted": prediction[local_index],
                })
            print(target, algorithm, f"Rp={rp:.3f}", flush=True)

    results = pd.DataFrame(result_rows)
    search = pd.DataFrame(search_rows)
    predictions = pd.DataFrame(prediction_rows)
    results.to_csv(OUT / "basic_non_tree_metrics.csv", index=False, encoding="utf-8-sig")
    search.to_csv(OUT / "basic_non_tree_cv_search.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUT / "basic_non_tree_predictions.csv", index=False, encoding="utf-8-sig")

    ccf = pd.read_csv(HERE / "ccfnet_all_modalities_summary.csv")
    ccf = ccf[(ccf["modality"].eq("image_spectra_fusion")) & (ccf["condition"].eq("all_samples"))]
    ccf_rp = ccf.set_index("target")["Rp"]
    best_indices = results.groupby("target")["cv_score"].idxmin()
    best = results.loc[best_indices].set_index("target")
    pivot = results.pivot(index="target", columns="algorithm", values="Rp").reindex(index=base.TARGETS, columns=ALGORITHM_ORDER)

    comparison_rows = []
    for target in base.TARGETS:
        comparison_rows.append({
            "target": target,
            "CCF-Net": float(ccf_rp.loc[target]),
            **{algorithm: float(pivot.loc[target, algorithm]) for algorithm in ALGORITHM_ORDER},
            "CV_selected_algorithm": best.loc[target, "algorithm"],
            "CV_selected_classical_Rp": float(best.loc[target, "Rp"]),
            "CCF_minus_selected": float(ccf_rp.loc[target] - best.loc[target, "Rp"]),
        })
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(OUT / "ccf_vs_basic_non_tree.csv", index=False, encoding="utf-8-sig")
    write_report(comparison)


def write_report(comparison: pd.DataFrame) -> None:
    columns = ["CCF-Net", *ALGORITHM_ORDER]
    lines = [
        "# CCF-Net与基础非树模型Rp对比",
        "",
        "冷、热测定值保留为独立样本行，在同一64条测试记录中合并计算一个Pearson Rp；不分别计算，也不取平均。重复1、2用于训练，重复3用于测试。所有基础模型使用图像+光谱+已知干燥属性，不使用树模型、Ridge或PCA组合。",
        "",
        "| 指标 | " + " | ".join(columns) + " | CV选出模型 / Rp | CCF差值 |",
        "|---|" + "---:|" * len(columns) + "---|---:|",
    ]
    for _, row in comparison.iterrows():
        values = [f"{row[column]:.3f}" for column in columns]
        lines.append(
            f"| {TARGET_LABELS[row['target']]} | " + " | ".join(values)
            + f" | {row['CV_selected_algorithm']} / {row['CV_selected_classical_Rp']:.3f}"
            + f" | {row['CCF_minus_selected']:+.3f} |"
        )
    means = comparison[columns].mean()
    lines.append("| **六指标平均** | " + " | ".join(f"**{means[column]:.3f}**" for column in columns) + " | - | - |")
    lines.extend([
        "",
        "说明：分类SVM不能用于连续理化指标，表中的线性核和RBF核均为标准SVR。贝叶斯回归采用基础线性核高斯过程回归（GPR），不包含树模型、确定性Ridge或PCA组合。CV选出模型只依据训练区跨实验预测，不使用测试标签。",
    ])
    (OUT / "ccf_vs_basic_non_tree.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
