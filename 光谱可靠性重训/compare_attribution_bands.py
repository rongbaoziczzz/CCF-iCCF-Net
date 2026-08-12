# -*- coding: utf-8 -*-
"""Compare spectral Integrated Gradients shares before and after retraining."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
OLD_ARRAYS = (
    PACKAGE_ROOT
    / "绘图"
    / "Figure6_真实模型归因优化版"
    / "Figure6_400_1000nm新权重"
    / "checkpoint_attribution_arrays.npz"
)
NEW_DIR = HERE / "Figure6_重训结果"
NEW_ARRAYS = NEW_DIR / "checkpoint_attribution_arrays.npz"
BANDS = (
    ("400-500", 400.0, 500.0),
    ("500-600", 500.0, 600.0),
    ("600-670", 600.0, 670.0),
    ("670-730", 670.0, 730.0),
    ("730-900", 730.0, 900.0),
    ("900-1000", 900.0, 1000.0 + 1e-6),
)


def summarize(path: Path, model: str) -> pd.DataFrame:
    packed = np.load(path, allow_pickle=True)
    wavelength = packed["wavelength"].astype(float)
    attribution = packed["fold_spectral_absolute_ig"].astype(float)
    targets = packed["target_names"].astype(str)
    rows = []
    for target_index, target in enumerate(targets):
        profile = attribution[:, target_index].sum(axis=(0, 1))
        total = profile.sum()
        for band, lower, upper in BANDS:
            mask = (wavelength >= lower) & (wavelength < upper)
            rows.append(
                {
                    "model": model,
                    "target": target,
                    "band_nm": band,
                    "absolute_IG": profile[mask].sum(),
                    "IG_share_percent": 100.0 * profile[mask].sum() / total,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    detail = pd.concat(
        [summarize(OLD_ARRAYS, "baseline"), summarize(NEW_ARRAYS, "retrained")],
        ignore_index=True,
    )
    detail.to_csv(NEW_DIR / "attribution_band_share_by_target.csv", index=False)

    totals = detail.groupby(["model", "band_nm"], as_index=False)["absolute_IG"].sum()
    totals["IG_share_percent"] = totals.groupby("model")["absolute_IG"].transform(
        lambda values: 100.0 * values / values.sum()
    )
    comparison = totals.pivot(index="band_nm", columns="model", values="IG_share_percent")
    comparison = comparison.rename(
        columns={"baseline": "baseline_share_percent", "retrained": "retrained_share_percent"}
    ).reset_index()
    comparison["change_percentage_points"] = (
        comparison["retrained_share_percent"] - comparison["baseline_share_percent"]
    )
    order = [band for band, _, _ in BANDS]
    comparison["band_nm"] = pd.Categorical(comparison["band_nm"], order, ordered=True)
    comparison = comparison.sort_values("band_nm")
    comparison.to_csv(NEW_DIR / "attribution_band_share_comparison.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
