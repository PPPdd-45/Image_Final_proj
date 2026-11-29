# Step 3: restoration of degraded crops (every crop processed)

3862 frames (every3). Example crops: step3_restoration_examples.png

## Recovery

| degradation | restoration | clean | degraded | restored | recovered |
|---|---|---|---|---|---|
| dark | auto_gamma | 71.4% | 70.5% | 70.3% | -21% |
| dark | clahe | 71.4% | 70.5% | 72.5% | 213% |
| color_cast | gray_world | 71.4% | 72.1% | 70.4% | – (no loss to recover) |
| noise | denoise | 71.4% | 68.0% | 65.8% | -63% |
| jpeg | deblock | 71.4% | 66.2% | 69.8% | 68% |
| low_res | unsharp | 71.4% | 59.6% | 62.3% | 23% |

## Restored vs degraded

| condition | clip F1 | frame F1 | vs | Δ clip F1 (pp) [95% CI] | Δ frame F1 (pp) | note |
|---|---|---|---|---|---|---|
| dark+auto_gamma | 70.3% | 57.7% | degraded_dark | -0.2 [-4.3, +2.0] | -1.2 | does it win back accuracy? |
| dark+clahe | 72.5% | 58.9% | degraded_dark | +2.0 [-0.8, +3.6] | +0.0 | does it win back accuracy? |
| color_cast+gray_world | 70.4% | 58.6% | degraded_color_cast | -1.7 [-4.6, +2.7] | -0.2 | does it win back accuracy? |
| noise+denoise | 65.8% | 55.6% | degraded_noise | -2.2 [-4.1, -1.1] * | -1.4 | does it win back accuracy? |
| jpeg+deblock | 69.8% | 56.6% | degraded_jpeg | +3.6 [-1.0, +8.7] | +0.8 | does it win back accuracy? |
| low_res+unsharp | 62.3% | 49.5% | degraded_low_res | +2.8 [-0.3, +8.2] | -0.2 | does it win back accuracy? |

## Harm check on clean images

| condition | clip F1 | frame F1 | vs | Δ clip F1 (pp) [95% CI] | Δ frame F1 (pp) | note |
|---|---|---|---|---|---|---|
| clean+auto_gamma | 68.9% | 57.1% | baseline | -2.5 [-7.4, +3.5] | -1.4 | does it hurt clean images? |
| clean+clahe | 71.0% | 58.2% | baseline | -0.4 [-5.4, +5.1] | -0.3 | does it hurt clean images? |
| clean+gray_world | 72.3% | 58.8% | baseline | +0.8 [-1.2, +4.1] | +0.3 | does it hurt clean images? |
| clean+denoise | 64.6% | 55.0% | baseline | -6.8 [-8.8, -5.4] * | -3.5 | does it hurt clean images? |
| clean+deblock | 71.3% | 58.6% | baseline | -0.2 [-3.0, +3.0] | +0.1 | does it hurt clean images? |
| clean+unsharp | 74.4% | 60.7% | baseline | +3.0 [+1.2, +5.9] * | +2.2 | does it hurt clean images? |

## Clip recall per class

| condition | anger | disgust | fear | happiness | neutral | sadness | surprise |
|---|---|---|---|---|---|---|---|
| baseline | 62% | 97% | 44% | 100% | 88% | 72% | 53% |
| degraded_dark | 53% | 97% | 50% | 88% | 88% | 84% | 50% |
| degraded_color_cast | 53% | 97% | 47% | 97% | 94% | 75% | 59% |
| degraded_noise | 56% | 97% | 44% | 100% | 94% | 53% | 50% |
| degraded_low_res | 50% | 97% | 44% | 81% | 100% | 41% | 31% |
| degraded_jpeg | 66% | 97% | 31% | 100% | 88% | 53% | 50% |
| dark+auto_gamma | 41% | 97% | 50% | 97% | 94% | 81% | 50% |
| dark+clahe | 56% | 100% | 47% | 100% | 88% | 84% | 50% |
| color_cast+gray_world | 56% | 97% | 41% | 94% | 81% | 84% | 53% |
| noise+denoise | 38% | 97% | 44% | 94% | 100% | 56% | 50% |
| jpeg+deblock | 56% | 97% | 34% | 97% | 94% | 78% | 53% |
| low_res+unsharp | 53% | 97% | 56% | 78% | 100% | 47% | 31% |
| clean+auto_gamma | 69% | 97% | 31% | 97% | 81% | 75% | 50% |
| clean+clahe | 69% | 100% | 44% | 97% | 69% | 72% | 56% |
| clean+gray_world | 59% | 97% | 44% | 100% | 81% | 81% | 56% |
| clean+denoise | 31% | 94% | 47% | 91% | 100% | 56% | 53% |
| clean+deblock | 50% | 97% | 47% | 97% | 94% | 75% | 56% |
| clean+unsharp | 69% | 97% | 47% | 97% | 88% | 75% | 62% |

pp = percentage points. Δ CI = paired bootstrap over actors (1000 rounds); * = the CI excludes 0 (significant difference).
