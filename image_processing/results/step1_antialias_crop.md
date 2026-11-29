# Step 1: anti-aliased face crop

208 clips, 11586 frames (stride2). Downscale ratio (crop side / 224): median 2.21, 90th percentile 2.31, max 2.60.
Example crops of the most shrunk face: step1_antialias_crop_examples.png

## Result

| condition | clip F1 | frame F1 | vs | Δ clip F1 (pp) [95% CI] | Δ frame F1 (pp) | note |
|---|---|---|---|---|---|---|
| eval_reference | 71.4% | 58.5% | – | – | – | what results/ravdess/ measured |
| live_bilinear | 72.8% | 58.9% | eval_reference | +1.4 [+0.0, +3.1] | +0.4 | how far the webcam app is from the reported number |
| antialiased | 72.4% | 59.0% | live_bilinear | -0.5 [-1.7, +1.3] | +0.1 | main result: does anti-aliasing help the app? |
| antialiased | 72.4% | 59.0% | eval_reference | +1.0 [+0.1, +2.4] * | +0.5 | does the new crop match the reported number? |

## Frame F1 by downscale ratio

| downscale ratio | frames | live_bilinear | antialiased | eval_reference |
|---|---|---|---|---|
| 1.5 - 2.0 | 47 | 28.1% | 28.1% | 28.1% |
| 2.0 - 3.0 | 11539 | 58.8% | 58.9% | 58.4% |

## Clip recall per class

| condition | anger | disgust | fear | happiness | neutral | sadness | surprise |
|---|---|---|---|---|---|---|---|
| live_bilinear | 62% | 97% | 44% | 100% | 88% | 78% | 56% |
| antialiased | 62% | 97% | 44% | 100% | 88% | 78% | 53% |
| eval_reference | 62% | 97% | 44% | 100% | 88% | 72% | 53% |

pp = percentage points. Δ CI = paired bootstrap over actors (1000 rounds); * = the CI excludes 0 (significant difference).
