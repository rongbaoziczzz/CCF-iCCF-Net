# Figure 6 QA notes

- Figure role: model interpretation and explanation-stability analysis.
- Archetype: asymmetric mixed-modality figure with one hero panel.
- Source records: 64 held-out replicate-3 records. Cold- and hot-dried measurements remain independent rows, are pooled for summaries, and are never averaged.
- Model source: four trained unified CCF-iCCF checkpoints (`unified_exp1.pt` to `unified_exp4.pt`).
- Attribution method: Integrated Gradients from a zero standardized-input baseline. Absolute RGB-channel contributions are summed for image maps; absolute SNV/first-derivative/second-derivative contributions are summed for spectral maps.
- Representative sample: `2-AS-3-hot`, selected because its sample-level mean IQR-normalized absolute error is closest to the test-cohort median. It was not selected for being the most accurate sample.
- Display crop: the representative RGB image and its attribution map use the same foreground-centered display crop. Attribution was computed on the full 96 x 96 model input before this display crop.
- Population atlas: median absolute spectral IG across 64 test records and four checkpoints, smoothed only for display and normalized independently within each target row.
- Stability: mean of six pairwise cosine similarities among four checkpoint-specific absolute spectral IG vectors for each target and test record.
- Stability medians: FAA 0.7285; CAF 0.7038; WE 0.7122; CHL 0.7167; TP 0.7197.
- Derived target: phenol/amino ratio is TP/FAA and has no independent attribution row.
- Interpretation limit: the strong attribution near the high-wavelength boundary may reflect model sensitivity to an instrumental edge/noise region. It is associative, not evidence of a causal chemical band, and should be validated with wavelength-ablation or edge-trimming experiments before mechanistic interpretation.
- Exports: editable SVG/PDF and 600 dpi PNG/TIFF. PNG/TIFF dimensions are 4259 x 3354 pixels; SVG contains editable text nodes.
