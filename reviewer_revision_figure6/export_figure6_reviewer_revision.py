# -*- coding: utf-8 -*-
"""Recompute Figure 6 attributions for the reviewer-revision checkpoints."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_literature_band_shadow_robust as revision


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(revision.BAND_PROFILES), default="broad")
    return parser.parse_args()


def main():
    args = parse_args()
    package_root = args.package_root.resolve()
    result_dir = args.result_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ccf, baseline, _, noise_aware_spectral_channels = revision.configure_imports(package_root)
    plot_code = package_root / "绘图" / "Figure6_真实模型归因优化版"
    sys.path.insert(0, str(plot_code))
    import make_figure6_checkpoint_attribution as figure6

    prepared = {}
    original_prepare_data = baseline.prepare_data

    def prepare_reviewer_data():
        data, weather, weather_columns = original_prepare_data()
        _, raw_spectra, wavelength = ccf.load_spectra()
        if not np.allclose(wavelength, data.wavelength):
            raise ValueError("Wavelength axis mismatch")
        spectrum_rows = data.table["spectra_row"].to_numpy(int)
        data.spectra = noise_aware_spectral_channels(raw_spectra[spectrum_rows], data.wavelength)
        tissue_masks, mask_summary = revision.build_tissue_masks(data)
        data.images = (data.images * tissue_masks).astype(np.float32)
        data.tissue_masks = tissue_masks
        prepared["data"] = data
        prepared["mask_summary"] = mask_summary
        return data, weather, weather_columns

    def load_models(device):
        data = prepared.get("data")
        if data is None:
            data, _, _ = prepare_reviewer_data()
        band_masks = revision.build_band_masks(data.wavelength, args.profile)
        models = []
        for experiment in (1, 2, 3, 4):
            checkpoint = torch.load(result_dir / f"unified_exp{experiment}.pt", map_location="cpu", weights_only=False)
            model = revision.LiteratureBandDualExpert(ccf, baseline, band_masks)
            model.load_state_dict(checkpoint["state_dict"])
            model.to(device).eval()
            models.append(model)
        return models

    def integrated_gradients(model, image, spectrum, context, target_idx, target_scale, wrt, steps):
        variable = image if wrt == "image" else spectrum
        baseline_input = torch.zeros_like(variable)
        alphas = torch.linspace(0.0, 1.0, steps + 1, device=variable.device)
        shape = (steps + 1,) + (1,) * variable.ndim
        path = baseline_input.unsqueeze(0) + alphas.view(shape) * (variable - baseline_input).unsqueeze(0)
        path = path.flatten(0, 1).requires_grad_(True)
        repeats = steps + 1
        if wrt == "image":
            image_path = path
            spectrum_path = spectrum.repeat(repeats, 1, 1)
        else:
            image_path = image.repeat(repeats, 1, 1, 1)
            spectrum_path = path
        context_path = context.repeat(repeats, 1)
        output = model.forward_target(image_path, spectrum_path, context_path, target_idx)
        score = (output * target_scale).sum()
        gradients = torch.autograd.grad(score, path, retain_graph=False, create_graph=False)[0]
        gradients = gradients.reshape(steps + 1, variable.shape[0], *variable.shape[1:])
        weights = torch.ones(steps + 1, device=variable.device)
        weights[[0, -1]] = 0.5
        average_gradient = (
            gradients * weights.view(-1, 1, *([1] * (variable.ndim - 1)))
        ).sum(0) / steps
        return (variable - baseline_input) * average_gradient

    figure6.RESULT_DIR = result_dir
    figure6.OUTPUT_DIR = output_dir
    figure6.unified.prepare_data = prepare_reviewer_data
    figure6.load_models = load_models
    figure6.integrated_gradients = integrated_gradients
    os.environ["FIGURE6_EXPORT_ONLY"] = "1"
    figure6.main()

    data = prepared["data"]
    metadata = pd.read_csv(output_dir / "representative_sample_metadata.csv")
    sample_id = str(metadata.iloc[0]["sample_id"])
    sample_index = int(data.table.index[data.table["sample_id"].astype(str) == sample_id][0])
    tissue = data.tissue_masks[sample_index, 0]
    Image.fromarray(np.clip(tissue * 255, 0, 255).astype(np.uint8)).save(output_dir / "representative_tissue_mask.png")

    packed = np.load(output_dir / "checkpoint_attribution_arrays.npz", allow_pickle=True)
    rows = []
    for target in figure6.HERO_TARGETS:
        heat = packed[f"image_ig_{target}"].astype(float)
        total = float(np.sum(np.abs(heat)))
        inside = float(np.sum(np.abs(heat) * tissue))
        rows.append({
            "target": target,
            "attribution_inside_tissue_fraction": inside / total if total > 0 else np.nan,
            "attribution_outside_tissue_fraction": 1.0 - inside / total if total > 0 else np.nan,
        })
    pd.DataFrame(rows).to_csv(output_dir / "image_attribution_tissue_audit.csv", index=False)

    method = json.loads((output_dir / "attribution_method.json").read_text(encoding="utf-8"))
    method.update({
        "model_variant": "literature-guided target-band and shadow-robust CCF-iCCF-Net",
        "band_profile": args.profile,
        "target_band_intervals_nm": revision.BAND_PROFILES[args.profile],
        "image_input_constraint": "soft tissue-valid mask; white background and darkest shadow candidates suppressed before model input",
        "feature_bar": "all image overlays share a within-target normalized absolute integrated-gradient scale from 0 to 1",
        "integrity_note": "Attributions were recomputed from four retrained checkpoints; no hotspot was moved, inserted, or manually selected.",
    })
    (output_dir / "attribution_method.json").write_text(json.dumps(method, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exported reviewer-revision attributions to {output_dir}", flush=True)


if __name__ == "__main__":
    main()


