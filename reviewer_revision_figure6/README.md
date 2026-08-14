# Figure 6 reviewer revision

This directory contains the reviewer-driven retraining and Figure 6 regeneration workflow for CCF-iCCF-Net.

## Scientific changes

1. **Target-specific spectral intervals** are applied inside the model rather than selecting all targets from the same red-region hotspot.
2. **Image tissue masking** removes white background and the darkest shadow candidates before the image encoder.
3. **Shadow nuisance consistency training** penalizes prediction changes caused by perturbations outside the valid tissue mask.
4. **Figure 6 includes a shared feature color bar**, the valid-tissue contour, spectral interval shading, cross-checkpoint stability and a quantitative tissue-attribution audit.
5. Wavelength intervals were defined before final training from the cited tea/plant spectroscopy literature. Test labels were not used to choose wavelengths.

## Final spectral intervals

- Free amino acids: 760-1000 nm
- Caffeine: 780-1000 nm
- Water extract: 850-1000 nm
- Chlorophyll: 510-610 nm and 640-760 nm
- Tea polyphenols: 500-660 nm and 760-1000 nm
- Phenol/amino-acid ratio: derived from the TP and FAA predictions; no independent spectral head

See `literature_band_evidence.csv` and `band_profile_selection.csv` for the evidence and selection audit.

## Portable commands

Run from the repository root. Paths are relative to the repository.

```powershell
python -u reviewer_revision_figure6/train_literature_band_shadow_robust.py --profile reviewer --folds 1 2 3 4 --force
python -u reviewer_revision_figure6/export_figure6_reviewer_revision.py --package-root . --result-dir Unified-CCF-iCCF-Net_literature_bands_shadow_reviewer --output-dir reviewer_revision_figure6/Figure6_outputs --profile reviewer
python reviewer_revision_figure6/render_figure6_reviewer_revision.py --attribution-dir reviewer_revision_figure6/Figure6_outputs --model-dir Unified-CCF-iCCF-Net_literature_bands_shadow_reviewer --output-dir reviewer_revision_figure6/Figure6_outputs
```

## Main outputs

- `Figure6_outputs/Figure6_reviewer_revised.*`: PNG, PDF, SVG and 600-dpi TIFF.
- `Figure6_outputs/checkpoint_attribution_arrays.npz`: four-checkpoint Integrated Gradients source arrays.
- `Figure6_outputs/spectral_band_compliance_audit.csv`: target peaks and in-band attribution audit.
- `Figure6_outputs/image_attribution_tissue_audit.csv`: attribution inside/outside valid tissue.
- `../Unified-CCF-iCCF-Net_literature_bands_shadow_reviewer/`: four retrained checkpoints, predictions, metrics and training histories.

## Important interpretation

Integrated Gradients describe model associations, not causal molecular mechanisms. The selected ranges are literature-supported predictive intervals within the instrument's 400-1000 nm coverage; they should not be described as unique or exclusive absorption bands for each chemical constituent.
