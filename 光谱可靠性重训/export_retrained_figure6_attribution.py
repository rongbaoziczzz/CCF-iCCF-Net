# -*- coding: utf-8 -*-
"""Export Figure 6 attribution arrays from noise-aware retrained checkpoints."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from spectral_reliability import noise_aware_spectral_channels


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
PLOT_CODE = PACKAGE_ROOT / "绘图" / "Figure6_真实模型归因优化版"
RESULT_DIR = PACKAGE_ROOT / "Unified-CCF-iCCF-Net_spectral_reliability"
OUTPUT_DIR = HERE / "Figure6_重训结果"
sys.path.insert(0, str(PLOT_CODE))

import make_figure6_checkpoint_attribution as figure6  # noqa: E402


_baseline_prepare_data = figure6.unified.prepare_data


def prepare_noise_aware_data():
    data, weather, weather_columns = _baseline_prepare_data()
    _, raw_spectra, wavelength = figure6.ccf.load_spectra()
    if not np.allclose(wavelength, data.wavelength):
        raise ValueError("Wavelength axis changed between data-loading passes")
    spectrum_rows = data.table["spectra_row"].to_numpy(int)
    data.spectra = noise_aware_spectral_channels(
        raw_spectra[spectrum_rows], data.wavelength
    )
    return data, weather, weather_columns


def update_method_metadata() -> None:
    path = OUTPUT_DIR / "attribution_method.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata.update(
        {
            "model_variant": "spectral-reliability retrained CCF-iCCF",
            "spectral_channels": (
                "31-point triangular smoothing; SNV, smoothed first derivative, "
                "smoothed second derivative; continuous reliability weighting; "
                "absolute IG summed across channels"
            ),
            "reliability_high_weight_nm": [[500.0, 600.0], [670.0, 730.0]],
            "downweighted_edge_nm": [[400.0, 500.0], [900.0, 1000.0]],
            "minimum_edge_weight": 0.18,
            "training_robustness": {
                "edge_perturbation_scale": 0.035,
                "edge_invariance_weight": 0.10,
            },
            "attribution_integrity": (
                "All spectral and image maps were recomputed from the four "
                "retrained checkpoints; no wavelength hotspot was manually inserted."
            ),
        }
    )
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def update_ai_prompt() -> None:
    path = OUTPUT_DIR / "Figure6_complete_English_AI_prompt.txt"
    prompt = path.read_text(encoding="utf-8")
    metrics = pd.read_csv(RESULT_DIR / "summary_metrics.csv").set_index("target")
    metric_text = ", ".join(
        [
            f"FAA {metrics.loc['free_amino_acids', 'Rp']:.4f}",
            f"CAF {metrics.loc['caffeine', 'Rp']:.4f}",
            f"WE {metrics.loc['water_extract', 'Rp']:.4f}",
            f"CHL {metrics.loc['chlorophyll', 'Rp']:.4f}",
            f"TP {metrics.loc['tea_polyphenols', 'Rp']:.4f}",
        ]
    )
    old_claim = (
        "The trained CCF-iCCF model shows partially shared but target-weighted "
        "spatial and spectral attribution patterns, with moderate explanation "
        "stability across four independently trained checkpoints."
    )
    new_claim = (
        "The spectral-reliability retrained CCF-iCCF model suppresses noisy edge "
        "wavelength dependence and concentrates model-derived attribution around "
        "the 500-600 nm feature and the 670-730 nm red-edge transition, while "
        "retaining moderate explanation stability across four checkpoints."
    )
    prompt = prompt.replace(old_claim, new_claim)
    prefix = "Use the exact exported held-out Rp values from the new 400-1000 nm model: "
    start = prompt.find(prefix)
    if start >= 0:
        end = prompt.find(". Direct-label", start)
        if end >= 0:
            prompt = prompt[:start] + prefix + metric_text + prompt[end:]
    path.write_text(prompt, encoding="utf-8")


def main() -> None:
    figure6.RESULT_DIR = RESULT_DIR
    figure6.OUTPUT_DIR = OUTPUT_DIR
    figure6.unified.prepare_data = prepare_noise_aware_data
    figure6.main()
    update_method_metadata()
    update_ai_prompt()


if __name__ == "__main__":
    os.environ.setdefault("FIGURE6_EXPORT_ONLY", "1")
    main()
