# Step 0: baseline (no image processing)

208 clips, 11586 frames (every1).
Subset of RAVDESS (208 of 1248 clips): not comparable with the 61.4% in results/ravdess/report.md, which uses all 24 actors.

## Result

| condition | clip F1 | frame F1 | vs | Δ clip F1 (pp) [95% CI] | Δ frame F1 (pp) | note |
|---|---|---|---|---|---|---|
| baseline | 71.4% | 58.5% | – | – | – | no image processing |
| baseline | 71.4% | 58.5% | baseline | +0.0 [+0.0, +0.0] | +0.0 | sanity check: must be +0.0 [+0.0, +0.0] |

## Clip recall per class

| condition | anger | disgust | fear | happiness | neutral | sadness | surprise |
|---|---|---|---|---|---|---|---|
| baseline | 62% | 97% | 44% | 100% | 88% | 72% | 53% |

pp = percentage points. Δ CI = paired bootstrap over actors (1000 rounds); * = the CI excludes 0 (significant difference).
