# -*- coding: utf-8 -*-
"""Export Figure 3-5 data from the spectral-reliability CCF-iCCF model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
MODEL_ROOT = PACKAGE_ROOT
NEW_MODEL = MODEL_ROOT / "Unified-CCF-iCCF-Net_spectral_reliability"
OLD_RESULT = MODEL_ROOT / "CCF-iCCF模型" / "02_统一模型结果"
RETRAIN_CODE = PACKAGE_ROOT / "光谱可靠性重训"
DATA_DIR = HERE / "source_data"
sys.path.insert(0, str(RETRAIN_CODE))

import train_noise_aware_unified as training  # noqa: E402


DIRECT_TARGETS = list(training.ccf.TARGET_IDS)
CCF_ROUTED_TARGETS = {"free_amino_acids", "caffeine", "tea_polyphenols"}


def update_comparison_tables() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(NEW_MODEL / "predictions.csv")
    predictions.to_csv(DATA_DIR / "predictions.csv", index=False, encoding="utf-8-sig")
    summary = pd.read_csv(NEW_MODEL / "summary_metrics.csv").set_index("target")

    modality = pd.read_csv(OLD_RESULT / "modality_ablation_comparison_rp.csv")
    direct_mask = modality["target"] != "mean"
    for row_index in modality.index[direct_mask]:
        target = modality.loc[row_index, "target"]
        modality.loc[row_index, "unified_before_batch_calibration"] = summary.loc[
            target, "base_Rp_before_batch_calibration"
        ]
        modality.loc[row_index, "current_unified_CCF_iCCF_Net"] = summary.loc[target, "Rp"]
        modality.loc[row_index, "delta_current_vs_best_single"] = (
            summary.loc[target, "Rp"] - modality.loc[row_index, "best_single_modality"]
        )
    numeric = modality.loc[direct_mask].select_dtypes(include=[np.number]).columns
    modality.loc[~direct_mask, numeric] = modality.loc[direct_mask, numeric].mean().to_numpy()
    modality.to_csv(DATA_DIR / "modality_ablation_comparison_rp.csv", index=False, encoding="utf-8-sig")

    comparison = pd.read_csv(OLD_RESULT / "model_comparison_rp.csv")
    direct_mask = comparison["target"] != "mean"
    for row_index in comparison.index[direct_mask]:
        target = comparison.loc[row_index, "target"]
        comparison.loc[row_index, "unified_before_calibration"] = summary.loc[
            target, "base_Rp_before_batch_calibration"
        ]
        comparison.loc[row_index, "unified_CCF_iCCF_Net"] = summary.loc[target, "Rp"]
        comparison.loc[row_index, "delta_unified_vs_best_classical"] = (
            summary.loc[target, "Rp"] - comparison.loc[row_index, "best_classical"]
        )
    numeric = comparison.loc[direct_mask].select_dtypes(include=[np.number]).columns
    comparison.loc[~direct_mask, numeric] = comparison.loc[direct_mask, numeric].mean().to_numpy()
    comparison.to_csv(DATA_DIR / "model_comparison_rp.csv", index=False, encoding="utf-8-sig")


def export_effective_gates() -> None:
    data, _, _ = training.prepare_data()
    test_indices = np.flatnonzero(data.test_mask)
    loader = DataLoader(
        training.NoiseAwareTeaDataset(data, test_indices, augment=False),
        batch_size=training.ccf.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for _, experiment in training.FOLDS:
        checkpoint = torch.load(
            NEW_MODEL / f"unified_exp{experiment}.pt",
            map_location="cpu",
            weights_only=False,
        )
        model = training.UnifiedDualExpert()
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        with torch.no_grad():
            for image, spectrum, context, _, _, indices in loader:
                _, _, routing = model(
                    image.to(device), spectrum.to(device), context.to(device)
                )
                ccf_gates = routing["ccf_gates"].cpu().numpy()
                iccf_gates = routing["iccf_gates"].cpu().numpy()
                for batch_position, table_index in enumerate(indices.numpy()):
                    sample_id = str(data.table.iloc[int(table_index)]["sample_id"])
                    for target_index, target in enumerate(DIRECT_TARGETS):
                        if target in CCF_ROUTED_TARGETS:
                            raw = ccf_gates[batch_position, target_index]
                            weights = (raw[1], raw[2], raw[0])
                            source = "CCF: image, spectra, context"
                        else:
                            raw = iccf_gates[batch_position, target_index]
                            weights = (raw[0], raw[1], raw[2])
                            source = "iCCF: image, spectra, fusion"
                        rows.append(
                            {
                                "fold": experiment,
                                "sample_id": sample_id,
                                "target": target,
                                "image_bypass": float(weights[0]),
                                "spectral_bypass": float(weights[1]),
                                "cross_attention_fusion": float(weights[2]),
                                "effective_route": source,
                            }
                        )
        print(f"exported effective gates for fold {experiment}", flush=True)

    records = pd.DataFrame(rows)
    records.to_csv(DATA_DIR / "effective_gate_weights_by_record.csv", index=False, encoding="utf-8-sig")
    means = (
        records.groupby("target", as_index=False)[
            ["image_bypass", "spectral_bypass", "cross_attention_fusion"]
        ]
        .mean()
    )
    means.to_csv(DATA_DIR / "mean_effective_gates.csv", index=False, encoding="utf-8-sig")


def write_contract() -> None:
    contract = {
        "model": "spectral-reliability retrained CCF-iCCF",
        "checkpoints": [f"unified_exp{fold}.pt" for fold in (1, 2, 3, 4)],
        "prediction_records_per_target": 64,
        "gate_summary": "mean over four checkpoints and 64 held-out records",
        "gate_mapping": {
            "CCF-routed targets": "image, spectra, context mapped to image, spectra, fusion/context",
            "iCCF-routed targets": "image, spectra, fusion experts",
        },
        "unchanged_comparators": (
            "Previously trained image-only, spectra-only and classical comparator predictions "
            "are retained; only the unified CCF-iCCF predictions and derived comparisons are updated."
        ),
        "cold_hot_handling": "independent records; pooled without averaging",
    }
    (DATA_DIR / "figure_data_contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    update_comparison_tables()
    export_effective_gates()
    write_contract()
    print(f"updated figure source data: {DATA_DIR}", flush=True)


if __name__ == "__main__":
    main()
