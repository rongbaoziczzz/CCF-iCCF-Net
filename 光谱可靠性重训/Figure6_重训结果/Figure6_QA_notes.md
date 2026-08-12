# Figure 6 retraining and export QA

## Scientific conclusion

The spectral-reliability retraining reduced attribution at the noisy sensor
edges and shifted checkpoint-derived Integrated Gradients toward the local
500-600 nm feature and the 670-730 nm red-edge transition. No attribution
hotspot was manually inserted into the exported arrays or figure.

## Attribution audit

| Wavelength band (nm) | Baseline IG share | Retrained IG share | Change (percentage points) |
|---|---:|---:|---:|
| 400-500 | 17.94% | 7.19% | -10.75 |
| 500-600 | 8.93% | 17.22% | +8.29 |
| 600-670 | 6.23% | 9.46% | +3.23 |
| 670-730 | 6.84% | 33.54% | +26.70 |
| 730-900 | 20.45% | 25.36% | +4.91 |
| 900-1000 | 39.62% | 7.23% | -32.39 |

Shares aggregate absolute IG over four checkpoints, five direct targets and
64 held-out records. Band intervals are non-overlapping.

## Predictive-performance audit

- Held-out Rp changed by +0.025 for free amino acids, +0.019 for caffeine,
  -0.035 for water extract, -0.017 for chlorophyll and -0.036 for tea
  polyphenols.
- R2 and RMSEP show modest degradation for most targets. The new model should
  therefore be described as a reliability-constrained alternative, not as an
  unqualified accuracy improvement.
- Attribution is associative and partly reflects the explicit spectral
  reliability prior. It is not evidence that these bands causally determine
  the chemical targets.

## Export QA

- Composite and panels a-c were visually inspected: no text overlap, clipping,
  blank panel or wavelength-axis misalignment was found.
- Composite TIFF: 4263 x 3354 px at 600 dpi.
- Panel a TIFF: 4440 x 3720 px at 600 dpi.
- Panel b TIFF: 4320 x 2790 px at 600 dpi.
- Panel c TIFF: 4200 x 2880 px at 600 dpi.
- SVG exports retain editable text elements.
- Cold- and hot-dried records remain independent observations; population
  summaries pool them without averaging.
