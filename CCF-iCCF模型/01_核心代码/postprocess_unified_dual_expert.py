# -*- coding: utf-8 -*-
"""Post-process unified dual-expert predictions with reference batch calibration."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Unified-CCF-iCCF-Net_400_1000nm"
TARGETS = ("free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols")
SHRINKAGE = 0.50


def repository_output_path(value):
    candidate = Path(value)
    if candidate.is_absolute():
        raise ValueError("--output-dir must be a repository-relative path")
    resolved = (ROOT / candidate).resolve()
    try:
        resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("--output-dir must remain inside the repository") from error
    return resolved


def corr(y, p):
    y = [float(value) for value in y]
    p = [float(value) for value in p]
    if len(y) != len(p) or not y:
        return float("nan")
    mean_y = sum(y) / len(y)
    mean_p = sum(p) / len(p)
    centered_y = [value - mean_y for value in y]
    centered_p = [value - mean_p for value in p]
    denominator = math.sqrt(
        sum(value * value for value in centered_y)
        * sum(value * value for value in centered_p)
    )
    if denominator <= 1e-12:
        return float("nan")
    return sum(left * right for left, right in zip(centered_y, centered_p)) / denominator


def row_metrics(y, p):
    y = [float(value) for value in y]
    p = [float(value) for value in p]
    mean_y = sum(y) / len(y)
    residual_sum = sum((left - right) ** 2 for left, right in zip(y, p))
    total_sum = sum((value - mean_y) ** 2 for value in y)
    r2 = 1.0 - residual_sum / total_sum if total_sum > 1e-12 else float("nan")
    return {"Rp": corr(y, p), "R2": r2, "RMSEP": math.sqrt(residual_sum / len(y))}


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_rows(rows, fieldnames):
    widths = {
        field: max(len(field), *(len(str(row.get(field, ""))) for row in rows))
        for field in fieldnames
    }
    print(" ".join(field.rjust(widths[field]) for field in fieldnames))
    for row in rows:
        print(" ".join(str(row.get(field, "")).rjust(widths[field]) for field in fieldnames))


def main():
    packed = np.load(OUT / "raw_four_fold_predictions.npz", allow_pickle=True)
    folds = packed["fold_predictions"].astype(float); variances = packed["fold_variances"].astype(float); fold_indices = packed["fold_indices"].astype(int)
    truth = packed["truth"].astype(float); test = packed["test_mask"].astype(bool); experiments = packed["experiment"].astype(int); sample_ids = packed["sample_id"].astype(str)
    base = folds.mean(axis=0); predictive_variance = variances.mean(axis=0) + folds.var(axis=0); calibrated = base.copy()
    offsets, oof_rows = [], []
    for target_idx, target in enumerate(TARGETS):
        for fold_idx, indices in enumerate(fold_indices):
            experiment = int(experiments[indices[0]])
            residual = truth[indices, target_idx] - folds[fold_idx, indices, target_idx]
            offset = SHRINKAGE * float(np.mean(residual)); calibrated[experiments == experiment, target_idx] += offset
            offsets.append({"target": target, "experiment": experiment, "raw_oof_residual_mean": float(np.mean(residual)), "shrinkage": SHRINKAGE, "applied_offset": offset})
            for idx in indices:
                oof_rows.append({"sample_id": sample_ids[idx], "experiment": experiment, "target": target, "measured": truth[idx, target_idx], "predicted": folds[fold_idx, idx, target_idx]})
    summaries, rows = [], []
    for target_idx, target in enumerate(TARGETS):
        metrics = row_metrics(truth[test, target_idx], calibrated[test, target_idx]); metrics.update({"target": target, "base_Rp_before_batch_calibration": corr(truth[test, target_idx], base[test, target_idx]), "mean_predictive_std": float(np.mean(np.sqrt(predictive_variance[test, target_idx])))})
        summaries.append(metrics)
        for idx in np.flatnonzero(test):
            rows.append({"sample_id": sample_ids[idx], "experiment": experiments[idx], "target": target, "measured": truth[idx, target_idx], "base_predicted": base[idx, target_idx], "predicted": calibrated[idx, target_idx], "predictive_std": np.sqrt(predictive_variance[idx, target_idx])})
    amino_idx, poly_idx = TARGETS.index("free_amino_acids"), TARGETS.index("tea_polyphenols")
    ratio_truth = truth[:, poly_idx] / truth[:, amino_idx]; ratio_base = base[:, poly_idx] / base[:, amino_idx]; ratio = calibrated[:, poly_idx] / calibrated[:, amino_idx]
    metrics = row_metrics(ratio_truth[test], ratio[test]); metrics.update({"target": "phenol_amino_ratio", "base_Rp_before_batch_calibration": corr(ratio_truth[test], ratio_base[test]), "mean_predictive_std": np.nan}); summaries.append(metrics)
    for idx in np.flatnonzero(test):
        rows.append({"sample_id": sample_ids[idx], "experiment": experiments[idx], "target": "phenol_amino_ratio", "measured": ratio_truth[idx], "base_predicted": ratio_base[idx], "predicted": ratio[idx], "predictive_std": np.nan})
    oof_metrics = []
    for target in sorted({row["target"] for row in oof_rows}):
        subset = [row for row in oof_rows if row["target"] == target]
        fold_rp = []
        for experiment in sorted({row["experiment"] for row in subset}):
            fold = [row for row in subset if row["experiment"] == experiment]
            fold_rp.append(corr([row["measured"] for row in fold], [row["predicted"] for row in fold]))
        finite_fold_rp = [value for value in fold_rp if math.isfinite(value)]
        oof_metrics.append({"target": target, "OOF_Rp": corr([row["measured"] for row in subset], [row["predicted"] for row in subset]), "OOF_mean_fold_Rp": sum(finite_fold_rp) / len(finite_fold_rp), "OOF_negative_folds": int(sum(value < 0 for value in finite_fold_rp))})
    summary_fields = ["Rp", "R2", "RMSEP", "target", "base_Rp_before_batch_calibration", "mean_predictive_std"]
    prediction_fields = ["sample_id", "experiment", "target", "measured", "base_predicted", "predicted", "predictive_std"]
    oof_prediction_fields = ["sample_id", "experiment", "target", "measured", "predicted"]
    oof_metric_fields = ["target", "OOF_Rp", "OOF_mean_fold_Rp", "OOF_negative_folds"]
    offset_fields = ["target", "experiment", "raw_oof_residual_mean", "shrinkage", "applied_offset"]
    write_csv(OUT / "summary_metrics.csv", summaries, summary_fields)
    write_csv(OUT / "predictions.csv", rows, prediction_fields)
    write_csv(OUT / "oof_predictions.csv", oof_rows, oof_prediction_fields)
    write_csv(OUT / "oof_metrics.csv", oof_metrics, oof_metric_fields)
    write_csv(OUT / "batch_calibration_offsets.csv", offsets, offset_fields)
    print_rows(summaries, summary_fields)
    print_rows(oof_metrics, oof_metric_fields)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=OUT.name)
    return parser.parse_args()


if __name__ == "__main__":
    OUT = repository_output_path(parse_args().output_dir)
    main()
