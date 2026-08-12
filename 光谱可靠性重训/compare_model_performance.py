# -*- coding: utf-8 -*-
"""Export held-out metric changes for the spectral-reliability retraining."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
MODEL_ROOT = PACKAGE_ROOT
BASELINE = MODEL_ROOT / "Unified-CCF-iCCF-Net_400_1000nm" / "summary_metrics.csv"
RETRAINED = MODEL_ROOT / "Unified-CCF-iCCF-Net_spectral_reliability" / "summary_metrics.csv"
OUTPUT = HERE / "Figure6_重训结果" / "model_performance_comparison.csv"


def main() -> None:
    columns = ["target", "Rp", "R2", "RMSEP"]
    baseline = pd.read_csv(BASELINE)[columns]
    retrained = pd.read_csv(RETRAINED)[columns]
    comparison = baseline.merge(retrained, on="target", suffixes=("_baseline", "_retrained"))
    for metric in ("Rp", "R2", "RMSEP"):
        comparison[f"change_{metric}"] = (
            comparison[f"{metric}_retrained"] - comparison[f"{metric}_baseline"]
        )
    comparison.to_csv(OUTPUT, index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
