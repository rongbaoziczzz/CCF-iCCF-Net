# Unified CCF-iCCF-Net comparison report

## Evaluation contract

- Cold- and hot-dried measurements remain independent rows.
- Rp is calculated once from the pooled cold/hot rows; no separate Rp and no label averaging.
- Replicates 1-2 are used for fitting and complete-experiment leave-one-out validation.
- Replicate 3 is the held-out prediction set.
- Unified model and classical baselines use image, spectrum, drying code, and four compressed weather variables.
- Hyperparameters and batch offsets use only replicate 1-2. Batch offsets are 0.5-shrunk OOF residual means for known experimental batches.
- Replicate 3 has been inspected repeatedly during exploratory development, so these are exploratory held-out results rather than a final untouched external validation.

## Pooled Rp on replicate 3

| Target | Original CCF | Original iCCF | Previous router | Unified before calibration | Unified CCF-iCCF | PLSR | Linear SVR | KNN | Bayesian GPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Free amino acids | 0.879 | 0.852 | 0.879 | 0.884 | **0.884** | 0.742 | 0.848 | 0.746 | 0.792 |
| Caffeine | 0.394 | 0.301 | 0.492 | 0.432 | 0.501 | 0.436 | 0.337 | **0.509** | 0.309 |
| Water extract | 0.782 | **0.870** | 0.848 | **0.870** | 0.847 | 0.792 | 0.762 | 0.816 | 0.746 |
| Chlorophyll | 0.723 | 0.802 | **0.805** | 0.804 | **0.805** | 0.692 | 0.754 | 0.719 | 0.709 |
| Tea polyphenols | 0.701 | **0.724** | 0.701 | 0.712 | 0.719 | 0.419 | 0.541 | 0.506 | 0.551 |
| Phenol/amino ratio | 0.865 | 0.851 | 0.865 | 0.851 | **0.875** | 0.683 | 0.816 | 0.665 | 0.762 |
| Six-target mean | 0.724 | 0.733 | 0.765 | 0.759 | **0.772** | 0.627 | 0.676 | 0.660 | 0.645 |

## Interpretation

The unified model raises mean Rp from 0.724 for original CCF-Net and 0.765 for the previous routed model to 0.772. It exceeds the best classical method for five of six targets. Caffeine remains 0.008 below KNN (0.501 versus 0.509), so the stated goal of exceeding every baseline for all six targets has not yet been achieved.

The unified model's batch calibration improves caffeine, tea polyphenols, and the derived ratio, but lowers water-extract Rp from 0.870 to 0.847. Therefore both pre- and post-calibration values must be retained; the calibrated score alone does not represent zero-shot new-batch generalization.

Internal OOF Rp is weak for caffeine (0.044), chlorophyll (-0.213), and water extract (-0.257). This conflicts with the strong replicate-3 Rp and is the main generalization warning. The model checkpoints restore epoch 1 in all four folds because subsequent training reduced training loss while validation loss worsened. Early stopping prevented using the later overfit states, but it does not remove the cross-experiment instability.

## Recommended claim

Use: "The exploratory replicate-3 evaluation showed that the unified dual-expert framework improved the mean pooled Rp and outperformed the four classical baselines for five of six quality indices. Caffeine was statistically close to, but did not exceed, KNN. Independent batch-level external validation remains required."

Do not claim that the unified model has proven superior cross-batch generalization or that all six targets exceed every classical baseline.
