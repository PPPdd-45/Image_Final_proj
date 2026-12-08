# FER2025 step 2: accuracy vs. strength of each degradation

2,100 images (n300), every image degraded (Affected = 100%). Bold = the strength used as the degraded set in steps 1, 3 and 4. Examples: fer2025_step2_degradation_examples.png

## dark

| exposure | Accuracy (degraded) | Δ vs clean (pp) |
|---|---|---|
| none (clean) | 51.2% | – |
| 0.5 | 50.2% * | -1.0 |
| 0.3 | 50.0% * | -1.2 |
| 0.2 | 49.1% * | -2.1 |
| **0.1** (default) | 47.4% * | -3.8 |
| 0.05 | 46.1% * | -5.1 |
| 0.02 | 41.9% * | -9.4 |

## color_cast

| strength | Accuracy (degraded) | Δ vs clean (pp) |
|---|---|---|
| none (clean) | 51.2% | – |
| 0.25 | 51.0% | -0.2 |
| 0.5 | 50.8% | -0.4 |
| 0.75 | 51.0% | -0.3 |
| **1** (default) | 50.5% | -0.7 |
| 1.5 | 50.2% | -1.0 |

## noise

| sigma | Accuracy (degraded) | Δ vs clean (pp) |
|---|---|---|
| none (clean) | 51.2% | – |
| 5 | 50.2% | -1.0 |
| 10 | 49.7% * | -1.5 |
| **15** (default) | 48.7% * | -2.6 |
| 20 | 45.9% * | -5.3 |
| 30 | 39.9% * | -11.4 |
| 40 | 30.8% * | -20.4 |

## low_res

| size (px) | Accuracy (degraded) | Δ vs clean (pp) |
|---|---|---|
| none (clean) | 51.2% | – |
| 48 | 50.0% * | -1.2 |
| 32 | 47.2% * | -4.0 |
| 24 | 41.3% * | -10.0 |
| 16 | 27.1% * | -24.1 |
| **12** (default) | 17.0% * | -34.3 |
| 8 | 14.1% * | -37.1 |

## jpeg

| quality | Accuracy (degraded) | Δ vs clean (pp) |
|---|---|---|
| none (clean) | 51.2% | – |
| 50 | 49.9% * | -1.4 |
| 30 | 48.4% * | -2.8 |
| 20 | 47.5% * | -3.7 |
| **15** (default) | 47.4% * | -3.9 |
| 10 | 44.2% * | -7.0 |
| 5 | 36.9% * | -14.3 |

`*` = significantly different from the reference (no processing) on the same images: 95% CI of a paired bootstrap over images (1000 rounds) excludes 0. **Bold** = best row of the table.
