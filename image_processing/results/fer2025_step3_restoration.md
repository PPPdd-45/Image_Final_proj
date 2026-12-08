# FER2025 step 3: restoration filters on every image, parameter sweep

2,100 images (n300). Each filter is applied to every image (Affected = all) of the clean sample and of the degraded set it targets. `*` compares with the same images without the filter. Bold = best mean of the two accuracy columns. Examples: fer2025_step3_restoration_examples.png

## clahe (for dark)

| clip limit, tiles | Affected | Accuracy (clean) | Accuracy (degraded: dark 0.1) | recovered |
|---|---|---|---|---|
| none | 0 (0%) | 51.2% | 47.4% | – |
| 2, 8x8 | all | 48.5% * | 48.1% | 17% |
| 8, 8x8 | all | 46.2% * | 47.5% | 2% |
| 2, 2x2 | all | 49.9% * | 49.3% * | 50% |
| 2, 4x4 | all | **50.0% *** | **49.3% *** | 50% |
| 4, 4x4 | all | 48.4% * | 49.2% * | 47% |
| 8, 4x4 | all | 47.2% * | 48.4% | 25% |
| 16, 4x4 | all | 45.4% * | 47.4% | 0% |

Best on the degraded set (used by step 4): **2, 4x4**

## auto_gamma (for dark)

| target lightness | Affected | Accuracy (clean) | Accuracy (degraded: dark 0.1) | recovered |
|---|---|---|---|---|
| none | 0 (0%) | 51.2% | 47.4% | – |
| 0.3 | all | 50.0% * | 49.2% * | 46% |
| 0.4 | all | 50.3% * | 48.7% * | 34% |
| 0.5 | all | 50.4% * | 48.9% * | 37% |
| 0.6 | all | **50.8%** | **49.1% *** | 44% |

Best on the degraded set (used by step 4): **0.3**

## gray_world (for color_cast)

| strength alpha | Affected | Accuracy (clean) | Accuracy (degraded: color_cast 1) | recovered |
|---|---|---|---|---|
| none | 0 (0%) | 51.2% | 50.5% | – |
| 0.25 | all | **51.2%** | **50.6%** | 13% |
| 0.5 | all | 51.2% | 50.6% | 7% |
| 0.75 | all | 51.1% | 50.6% | 13% |
| 1 | all | 51.2% | 50.5% | 0% |

Best on the degraded set (used by step 4): **0.25**

## denoise (for noise)

| h | Affected | Accuracy (clean) | Accuracy (degraded: noise 15) | recovered |
|---|---|---|---|---|
| none | 0 (0%) | 51.2% | 48.7% | – |
| 3 | all | **51.0%** | **48.6%** | -4% |
| 5 | all | 49.8% * | 48.5% | -7% |
| 7 | all | 48.4% * | 48.0% | -28% |
| 10 | all | 45.8% * | 45.0% * | -144% |
| 15 | all | 40.3% * | 39.9% * | -341% |

Best on the degraded set (used by step 4): **3**

## deblock (for jpeg)

| h | Affected | Accuracy (clean) | Accuracy (degraded: jpeg 15) | recovered |
|---|---|---|---|---|
| none | 0 (0%) | 51.2% | 47.4% | – |
| 3 | all | **51.0%** | **47.3%** | -1% |
| 5 | all | 49.8% * | 47.1% | -7% |
| 7 | all | 48.4% * | 46.6% | -20% |
| 10 | all | 45.8% * | 44.0% * | -88% |

Best on the degraded set (used by step 4): **3**

## unsharp (for low_res)

| sigma, amount | Affected | Accuracy (clean) | Accuracy (degraded: low_res 12) | recovered |
|---|---|---|---|---|
| none | 0 (0%) | 51.2% | 17.0% | – |
| 1, 0.5 | all | 50.4% * | 17.7% * | 2% |
| 1, 1 | all | 50.2% * | 18.5% * | 5% |
| 1, 2 | all | 48.8% * | 20.1% * | 9% |
| 2, 0.5 | all | 49.9% * | 18.7% * | 5% |
| 2, 1 | all | **49.4% *** | **19.5% *** | 8% |
| 2, 2 | all | 48.1% * | 20.2% * | 9% |

Best on the degraded set (used by step 4): **2, 2**

`*` = significantly different from the reference (no processing) on the same images: 95% CI of a paired bootstrap over images (1000 rounds) excludes 0. **Bold** = best row of the table.
