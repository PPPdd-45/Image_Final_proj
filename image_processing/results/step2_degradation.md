# Step 2: degraded RAVDESS

3862 frames (every3). Example crops: step2_degradation_examples.png

## Result

| condition | clip F1 | frame F1 | vs | Δ clip F1 (pp) [95% CI] | Δ frame F1 (pp) | note |
|---|---|---|---|---|---|---|
| baseline | 71.4% | 58.5% | – | – | – | clean RAVDESS |
| degraded_dark | 70.5% | 58.9% | baseline | -0.9 [-3.0, +2.6] | +0.4 | loss caused by dark |
| degraded_color_cast | 72.1% | 58.8% | baseline | +0.7 [-2.0, +3.9] | +0.3 | loss caused by color_cast |
| degraded_noise | 68.0% | 56.9% | baseline | -3.4 [-7.2, -0.9] * | -1.6 | loss caused by noise |
| degraded_low_res | 59.6% | 49.7% | baseline | -11.9 [-17.4, -9.0] * | -8.8 | loss caused by low_res |
| degraded_jpeg | 66.2% | 55.8% | baseline | -5.2 [-11.1, -0.4] * | -2.7 | loss caused by jpeg |

## Clip recall per class

| condition | anger | disgust | fear | happiness | neutral | sadness | surprise |
|---|---|---|---|---|---|---|---|
| baseline | 62% | 97% | 44% | 100% | 88% | 72% | 53% |
| degraded_dark | 53% | 97% | 50% | 88% | 88% | 84% | 50% |
| degraded_color_cast | 53% | 97% | 47% | 97% | 94% | 75% | 59% |
| degraded_noise | 56% | 97% | 44% | 100% | 94% | 53% | 50% |
| degraded_low_res | 50% | 97% | 44% | 81% | 100% | 41% | 31% |
| degraded_jpeg | 66% | 97% | 31% | 100% | 88% | 53% | 50% |

pp = percentage points. Δ CI = paired bootstrap over actors (1000 rounds); * = the CI excludes 0 (significant difference).
