# -*- coding: utf-8 -*-
"""Quantify spectral roughness, current attribution, and proposed weights."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectral_reliability import spectral_reliability_weights, triangular_smooth


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
MODEL_ROOT = PACKAGE_ROOT
CURRENT_FIGURE6 = (
    PACKAGE_ROOT
    / "绘图"
    / "Figure6_真实模型归因优化版"
    / "Figure6_400_1000nm新权重"
)


BANDS = (
    (400.0, 500.0, "low-edge noise"),
    (500.0, 600.0, "local feature peak"),
    (600.0, 670.0, "intermediate"),
    (670.0, 730.0, "red-edge transition"),
    (730.0, 900.0, "near-infrared plateau"),
    (900.0, 1000.0, "high-edge noise"),
)


def load_spectra() -> tuple[np.ndarray, np.ndarray]:
    spectra = []
    wavelength_reference = None
    for path in sorted((MODEL_ROOT / "数据" / "光谱").glob("2025.*/*.xlsx")):
        if not re.match(r"\d+-.+-\d+\.xlsx$", path.name):
            continue
        frame = pd.read_excel(path)
        wavelength_columns = [column for column in frame.columns if "波长" in str(column)]
        reflectance_columns = [column for column in frame.columns if "反射率" in str(column)]
        if not wavelength_columns:
            wavelength_columns = list(frame.columns[0::2])
        if not reflectance_columns:
            reflectance_columns = list(frame.columns[1::2])
        wavelength = pd.to_numeric(
            frame[wavelength_columns[0]], errors="coerce"
        ).to_numpy(float)
        reflectance = frame[reflectance_columns].apply(
            pd.to_numeric, errors="coerce"
        ).mean(axis=1).to_numpy(float)
        keep = (
            np.isfinite(wavelength)
            & np.isfinite(reflectance)
            & (wavelength >= 400.0)
            & (wavelength <= 1000.0)
        )
        wavelength = wavelength[keep]
        reflectance = reflectance[keep]
        if wavelength_reference is None:
            wavelength_reference = wavelength
        elif not np.allclose(wavelength_reference, wavelength):
            raise ValueError(f"Wavelength axis mismatch: {path}")
        spectra.append(reflectance)
    return np.vstack(spectra), np.asarray(wavelength_reference)


def main() -> None:
    raw, wavelength = load_spectra()
    smoothed = triangular_smooth(raw)
    residual = raw - smoothed
    roughness = np.median(np.abs(residual), axis=0)
    slope = np.median(np.abs(np.gradient(smoothed, wavelength, axis=1)), axis=0)
    weights = spectral_reliability_weights(wavelength)

    current_ig = pd.read_csv(CURRENT_FIGURE6 / "population_spectral_attribution.csv")
    rows = []
    for low, high, role in BANDS:
        inclusive_high = high >= 1000.0
        wave_mask = (wavelength >= low) & (
            wavelength <= high if inclusive_high else wavelength < high
        )
        shares = []
        for _, group in current_ig.groupby("target"):
            ig_mask = (group["wavelength_nm"] >= low) & (
                group["wavelength_nm"] <= high
                if inclusive_high
                else group["wavelength_nm"] < high
            )
            shares.append(
                float(group.loc[ig_mask, "median_absolute_IG"].sum())
                / float(group["median_absolute_IG"].sum())
            )
        rows.append(
            {
                "band_nm": f"{int(low)}-{int(high)}",
                "role": role,
                "median_high_frequency_residual": float(roughness[wave_mask].mean()),
                "median_smoothed_absolute_slope": float(slope[wave_mask].mean()),
                "current_mean_IG_share": float(np.mean(shares)),
                "proposed_mean_weight": float(weights[wave_mask].mean()),
            }
        )
    pd.DataFrame(rows).to_csv(HERE / "baseline_band_diagnostics.csv", index=False)
    pd.DataFrame(
        {
            "wavelength_nm": wavelength,
            "reliability_weight": weights,
            "median_high_frequency_residual": roughness,
            "median_smoothed_absolute_slope": slope,
        }
    ).to_csv(HERE / "spectral_reliability_profile.csv", index=False)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    mean_spectrum = smoothed.mean(axis=0)
    axes[0].plot(wavelength, mean_spectrum, color="#273746", lw=1.5)
    axes[0].set_ylabel("Mean reflectance")
    axes[0].grid(axis="y", color="#E1E7E9", lw=0.6)
    axes[1].plot(wavelength, weights, color="#236782", lw=2.0)
    axes[1].fill_between(wavelength, 0, weights, color="#B8D6DF", alpha=0.55)
    axes[1].set_ylabel("Reliability weight")
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylim(0, 1.08)
    for axis in axes:
        axis.axvspan(400, 500, color="#D95F5F", alpha=0.08)
        axis.axvspan(500, 600, color="#3A9D74", alpha=0.08)
        axis.axvspan(670, 730, color="#3A9D74", alpha=0.08)
        axis.axvspan(900, 1000, color="#D95F5F", alpha=0.08)
        axis.set_xlim(400, 1000)
    fig.tight_layout()
    for extension, kwargs in {
        "svg": {},
        "pdf": {},
        "png": {"dpi": 300},
    }.items():
        fig.savefig(
            HERE / f"spectral_reliability_diagnostic.{extension}",
            bbox_inches="tight",
            facecolor="white",
            **kwargs,
        )
    plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
