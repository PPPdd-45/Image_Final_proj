# FER2025 step 1: interpolation used to enlarge the 75x75 face to 224x224

2,100 images (n300). Every image is resized, so Affected = all. `*` compares with the current resize (INTER_AREA). Bold = best mean of the two accuracy columns.

## Result

| resize 75 → 224 | pre-blur σ | Affected | Accuracy (clean) | Accuracy (low_res 12 px) |
|---|---|---|---|---|
| nearest | – | all | **50.8%** | **17.5%** |
| linear | – | all | 49.5% * | 16.7% |
| cubic | – | all | 49.0% * | 17.0% |
| area (current) | – | all | 51.2% | 17.0% |
| lanczos4 | – | all | 49.4% * | 16.9% |
| linear | 0.5 | all | 49.4% * | 16.4% |
| linear | 1 | all | 48.2% * | 15.4% * |
| linear | 1.5 | all | 41.9% * | 14.6% * |

`*` = significantly different from the reference (no processing) on the same images: 95% CI of a paired bootstrap over images (1000 rounds) excludes 0. **Bold** = best row of the table.
