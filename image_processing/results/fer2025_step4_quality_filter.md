# FER2025 step 4: quality filter, threshold sweep

2,100 images (n300). Fix of each problem = best setting on its degraded set in fer2025_step3: dark → clahe (2, 4x4), color_cast → gray_world (0.25), noise → denoise (3), jpeg → deblock (3), low_res → unsharp (2, 2). Affected = images flagged and restored; the others are left untouched. `*` compares with the same images without any processing. Bold = best mean of the two accuracy columns.
Examples: fer2025_step4_quality_filter_examples.png

## dark → clahe (2, 4x4)

| clahe threshold (brightness < t) | Affected (clean) | Accuracy (clean) | Affected (dark 0.1) | Accuracy (dark 0.1) |
|---|---|---|---|---|
| None | 0 (0%) | 51.2% | 0 (0%) | 47.4% |
| 0.1 | 6 (0.3%) | 51.2% | 202 (9.6%) | 47.7% |
| 0.2 | 78 (3.7%) | 51.3% | 1,481 (71%) | 49.0% * |
| **0.3** | 235 (11%) | 51.0% | 2,095 (100%) | 49.4% * |
| 0.4 | 582 (28%) | 50.9% | 2,100 (100%) | 49.3% * |
| 0.45 | 843 (40%) | 50.5% * | 2,100 (100%) | 49.3% * |
| 0.5 | 1,109 (53%) | 50.4% * | 2,100 (100%) | 49.3% * |
| 0.6 | 1,627 (77%) | 50.3% * | 2,100 (100%) | 49.3% * |
| 0.7 | 1,966 (94%) | 50.0% * | 2,100 (100%) | 49.3% * |
| 0.8 | 2,078 (99%) | 50.0% * | 2,100 (100%) | 49.3% * |

## color_cast → gray_world (0.25)

| gray_world threshold (colour distance > t) | Affected (clean) | Accuracy (clean) | Affected (color_cast 1) | Accuracy (color_cast 1) |
|---|---|---|---|---|
| None | 0 (0%) | 51.2% | 0 (0%) | 50.5% |
| 0.01 | 144 (6.9%) | 51.2% | 2,100 (100%) | 50.6% |
| 0.02 | 140 (6.7%) | 51.2% | 2,100 (100%) | 50.6% |
| **0.04** | 117 (5.6%) | 51.3% | 2,100 (100%) | 50.6% |
| 0.06 | 94 (4.5%) | 51.3% | 2,100 (100%) | 50.6% |
| 0.08 | 67 (3.2%) | 51.3% | 2,097 (100%) | 50.6% |
| 0.09 | 53 (2.5%) | 51.3% | 2,094 (100%) | 50.6% |
| 0.093 | 47 (2.2%) | 51.2% | 140 (6.7%) | 50.6% |
| 0.1 | 39 (1.9%) | 51.2% | 140 (6.7%) | 50.6% |

## noise → denoise (3)

| denoise threshold (noise σ > t) | Affected (clean) | Accuracy (clean) | Affected (noise 15) | Accuracy (noise 15) |
|---|---|---|---|---|
| None | 0 (0%) | 51.2% | 0 (0%) | 48.7% |
| 0.89 | 1,686 (80%) | 51.2% | 2,100 (100%) | 48.6% |
| 1.2 | 1,193 (57%) | 51.0% | 2,100 (100%) | 48.6% |
| 1.5 | 810 (39%) | 51.1% | 2,100 (100%) | 48.6% |
| 2.2 | 442 (21%) | 51.1% | 2,100 (100%) | 48.6% |
| 7.7 | 3 (0.1%) | 51.2% | 2,096 (100%) | 48.6% |
| **9.8** | 1 (0.0%) | 51.2% | 1,606 (76%) | 48.8% |
| 10 | 1 (0.0%) | 51.2% | 1,181 (56%) | 48.8% |

## jpeg → deblock (3)

| deblock threshold (blockiness > t) | Affected (clean) | Accuracy (clean) | Affected (jpeg 15) | Accuracy (jpeg 15) |
|---|---|---|---|---|
| None | 0 (0%) | 51.2% | 0 (0%) | 47.4% |
| 1.1 | 1,803 (86%) | 50.9% | 2,100 (100%) | 47.3% |
| 1.2 | 562 (27%) | 51.1% | 2,100 (100%) | 47.3% |
| 1.4 | 37 (1.8%) | 51.2% | 2,036 (97%) | 47.2% |
| 1.5 | 14 (0.7%) | 51.2% | 1,791 (85%) | 47.0% |
| 1.6 | 5 (0.2%) | 51.2% | 1,361 (65%) | 47.3% |
| **1.7** | 1 (0.0%) | 51.2% | 897 (43%) | 47.5% |
| 1.8 | 0 (0%) | 51.2% | 502 (24%) | 47.3% |

## low_res → unsharp (2, 2)

| unsharp threshold (sharpness < t) | Affected (clean) | Accuracy (clean) | Affected (low_res 12) | Accuracy (low_res 12) |
|---|---|---|---|---|
| None | 0 (0%) | 51.2% | 0 (0%) | 17.0% |
| 0.49 | 1,681 (80%) | 48.8% * | 2,100 (100%) | 20.2% * |
| 0.26 | 1,271 (61%) | 49.6% * | 2,100 (100%) | 20.2% * |
| 0.17 | 868 (41%) | 50.1% * | 2,099 (100%) | 20.2% * |
| 0.12 | 472 (22%) | 50.3% * | 2,099 (100%) | 20.2% * |
| **0.022** | 7 (0.3%) | 51.2% | 2,093 (100%) | 20.1% * |
| 0.0099 | 0 (0%) | 51.2% | 1,685 (80%) | 19.6% * |
| 0.0074 | 0 (0%) | 51.2% | 1,256 (60%) | 18.9% * |
| 0.0059 | 0 (0%) | 51.2% | 855 (41%) | 18.0% * |
| 0.0046 | 0 (0%) | 51.2% | 434 (21%) | 17.1% |

## All detectors on a mixed set (50% clean, 10% per problem)

| percentile | Affected (clean) | Accuracy (clean) | Affected (mixed) | Accuracy (mixed) |
|---|---|---|---|---|
| None | 0 (0%) | 51.2% | 0 (0%) | 47.4% |
| **99.9** | 15 (0.7%) | 51.2% | 529 (25%) | 47.7% |
| 99 | 101 (4.8%) | 51.2% | 698 (33%) | 47.7% |
| 97.5 | 248 (12%) | 51.1% | 1,070 (51%) | 47.6% |
| 95 | 467 (22%) | 51.0% | 1,247 (59%) | 47.5% |
| 90 | 806 (38%) | 50.8% | 1,449 (69%) | 47.2% |
| 80 | 1,333 (63%) | 50.3% * | 1,719 (82%) | 46.8% |
| 70 | 1,714 (82%) | 49.6% * | 1,911 (91%) | 46.1% * |
| oracle (true problem known) | 0 (0%) | 51.2% | 1,033 (49%) | 47.6% |

## Mixed set: share of images flagged, by true condition

| percentile | flagged (clean) | flagged (dark) | flagged (color_cast) | flagged (noise) | flagged (jpeg) | flagged (low_res) |
|---|---|---|---|---|---|---|
| 99.9 | 1% | 4% | 3% | 100% | 60% | 98% |
| 99 | 5% | 25% | 9% | 100% | 92% | 100% |
| 97.5 | 12% | 62% | 99% | 100% | 98% | 100% |
| 95 | 23% | 85% | 100% | 100% | 100% | 100% |
| 90 | 39% | 100% | 100% | 100% | 100% | 100% |
| 80 | 64% | 100% | 100% | 100% | 100% | 100% |
| 70 | 82% | 100% | 100% | 100% | 100% | 100% |

`*` = significantly different from the reference (no processing) on the same images: 95% CI of a paired bootstrap over images (1000 rounds) excludes 0. **Bold** = best row of the table.
