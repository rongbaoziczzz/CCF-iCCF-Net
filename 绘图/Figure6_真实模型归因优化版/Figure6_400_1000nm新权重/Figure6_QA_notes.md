# Figure 6 QA notes

## Figure contract

- Core conclusion: the 400-1000 nm CCF-iCCF model shows target-weighted spatial and spectral sensitivity with reproducible cross-checkpoint attribution patterns.
- Archetype: asymmetric mixed-modality figure.
- Backend: Python with Matplotlib only.
- Exports: editable SVG and PDF, 600 dpi TIFF and PNG.

## Source integrity

- All four unified checkpoints were retrained from 400-1000 nm CCF and iCCF checkpoints.
- Configured wavelength range: 400-1000 nm inclusive.
- Measured wavelength range: 400.032-999.729 nm.
- Wavelength points: 1,669; points outside the configured range: 0.
- Attribution tensor: 4 checkpoints x 5 targets x 64 test records x 1,669 wavelengths.
- Integrated Gradients values are finite, non-negative absolute attributions derived from the saved checkpoints.
- Cold- and hot-dried records remain independent; no averaging was used.

## Performance strip

- FAA Rp: 0.8707
- CAF Rp: 0.4614
- WE Rp: 0.8465
- CHL Rp: 0.7984
- TP Rp: 0.7317

## Export QA

- PNG: 4,256 x 3,354 pixels, 600 dpi.
- TIFF: 4,256 x 3,354 pixels, 600 dpi.
- SVG: 68 editable text elements; fonts were not converted to glyph paths.
- The 400 and 1,000 nm endpoint ticks are explicitly displayed.
- Visual review found no panel-label, title, axis-label or annotation overlap.

## Interpretation boundary

Attribution near the upper end of the retained interval should be described as model sensitivity within the measured boundary. It should not be presented as evidence for a specific biochemical absorption band without independent spectroscopic validation.
