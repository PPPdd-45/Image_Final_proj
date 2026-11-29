# Step 4: quality filter (restore only bad crops)

3862 frames (every3). Mixed set: 50% of clips clean, the rest split over dark, color_cast, noise, jpeg, low_res. Thresholds = 99 th percentile of clean crops. Crops processed by the filter: 58% of the mixed set, 4% of clean crops.
Examples (degraded crop / after the filter): step4_quality_filter_examples.png

## Mixed set

| condition | clip F1 | frame F1 | vs | Δ clip F1 (pp) [95% CI] | Δ frame F1 (pp) | note |
|---|---|---|---|---|---|---|
| mixed | 68.8% | 57.8% | – | – | – | no processing |
| mixed+fix_all | 68.5% | 57.7% | mixed | -0.2 [-8.2, +5.2] | -0.2 | every filter on every crop |
| mixed+filter | 69.5% | 57.7% | mixed | +0.8 [-2.0, +2.9] | -0.1 | main result: quality filter |
| mixed+filter | 69.5% | 57.7% | mixed+fix_all | +1.0 [-4.4, +7.2] | +0.1 | filter vs processing everything |
| mixed+filter_helpful | 70.3% | 57.8% | mixed | +1.5 [-0.1, +3.1] | -0.0 | filter, only fixes that helped in step 3 |
| mixed+oracle | 69.5% | 57.7% | mixed | +0.8 [-2.0, +2.9] | -0.2 | upper bound: true problem known |

## Clean crops (harm check)

| condition | clip F1 | frame F1 | vs | Δ clip F1 (pp) [95% CI] | Δ frame F1 (pp) | note |
|---|---|---|---|---|---|---|
| baseline | 71.4% | 58.5% | – | – | – | clean crops |
| clean+fix_all | 70.4% | 58.4% | baseline | -1.0 [-9.4, +5.4] | -0.1 | harm of processing every clean crop |
| clean+filter | 71.4% | 58.7% | baseline | +0.0 [+0.0, +0.0] | +0.2 | harm of the quality filter |

## Detection

| true condition | crops | flagged dark | flagged color_cast | flagged noise | flagged jpeg | flagged low_res | left untouched |
|---|---|---|---|---|---|---|---|
| clean | 1709 | 2% | 2% | 1% | 1% | 1% | 95% |
| dark | 346 | 100% | 0% | 0% | 2% | 1% | 0% |
| color_cast | 426 | 0% | 100% | 0% | 1% | 0% | 0% |
| noise | 335 | 0% | 1% | 100% | 0% | 0% | 0% |
| jpeg | 499 | 0% | 0% | 0% | 100% | 1% | 0% |
| low_res | 547 | 0% | 0% | 0% | 0% | 100% | 0% |

## Thresholds

| problem | fix | threshold (badness) |
|---|---|---|
| dark | clahe | -158 |
| color_cast | gray_world | 0.0111 |
| noise | denoise | 1.43 |
| jpeg | deblock | 1.14 |
| low_res | unsharp | 3.99 |

## Clip recall per class

| condition | anger | disgust | fear | happiness | neutral | sadness | surprise |
|---|---|---|---|---|---|---|---|
| baseline | 62% | 97% | 44% | 100% | 88% | 72% | 53% |
| clean+fix_all | 62% | 97% | 50% | 94% | 62% | 84% | 50% |
| clean+filter | 62% | 97% | 44% | 100% | 88% | 72% | 53% |
| mixed | 59% | 97% | 41% | 94% | 94% | 62% | 53% |
| mixed+fix_all | 59% | 97% | 50% | 94% | 62% | 78% | 47% |
| mixed+filter | 59% | 97% | 47% | 94% | 94% | 62% | 50% |
| mixed+filter_helpful | 59% | 97% | 47% | 94% | 94% | 66% | 53% |
| mixed+oracle | 59% | 97% | 47% | 94% | 94% | 62% | 50% |

pp = percentage points. Δ CI = paired bootstrap over actors (1000 rounds); * = the CI excludes 0 (significant difference).
