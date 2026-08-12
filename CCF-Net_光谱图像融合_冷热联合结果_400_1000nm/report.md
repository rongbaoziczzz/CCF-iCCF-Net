# PyTorch CCF-Net | Image + spectra

- Device: cuda
- Parameters: 98,566
- Seeds: [42, 77, 123]
- Spectral input: 400-1000 nm inclusive (1669 measured points).
- Split: replicate 1-2 training; replicate 3 held-out prediction.
- Early stopping validation: one complete experiment held out from fitting rows; paired cold/hot rows remain in the same fold.
- Weather, treatment identity, experiment identity and target-derived group priors are excluded.
- Cold/hot laboratory values are separate sample rows and are never averaged; a binary known drying attribute distinguishes rows sharing one sensor acquisition.
- Spectra use SNV plus first/second derivatives; images are foreground-cropped before resizing.
- No calibration-selected continuous late fusion is applied.
- Tasks: 6 pooled-sample tasks (five direct targets and one derived phenol/amino ratio).
- Mean held-out Rp: 0.6962
- Mean held-out R2: 0.3195
- No test-label calibration or target-correlation control was used.