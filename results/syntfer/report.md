# Emotion extraction results

Features: `emotion_results\syntfer_features.npz`

Detection rate (MediaPipe found a face): **98.6%** (251980 / 255657 images)

| subset | detected | images |
|---|---|---|
| GANmut-F | 99.2% | 69666 |
| GANmut-V | 99.1% | 69675 |
| Stable Diffusion | 99.9% | 45488 |
| fineface | 95.7% | 32547 |
| finefaceV2 | 97.3% | 38281 |

| emotion | detected | images |
|---|---|---|
| anger | 97.9% | 36287 |
| disgust | 98.4% | 34552 |
| fear | 98.8% | 36686 |
| happiness | 98.8% | 36464 |
| neutral | 99.0% | 36430 |
| sadness | 98.3% | 36927 |
| surprise | 98.7% | 38311 |

## Random split (train 201584 / test 50396, stratified by subset x emotion)

| method | features | accuracy | macro-F1 | ms/sample | recall anger | recall disgust | recall fear | recall happiness | recall neutral | recall sadness | recall surprise |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tha_rules | tha_pose | 31.6% | 24.4% | 0.037 | 57% | 0% | 0% | 85% | 8% | 31% | 39% |
| logreg_tha | tha_pose | 43.6% | 41.4% | 0.130 | 37% | 11% | 51% | 75% | 45% | 25% | 58% |
| logreg_blend | blendshapes | 52.9% | 52.4% | 0.141 | 44% | 41% | 56% | 76% | 52% | 36% | 64% |
| mlp_blend | blendshapes | 62.0% | 61.8% | 0.717 | 57% | 49% | 64% | 78% | 56% | 56% | 73% |

tha_rules threshold (tuned on train): 0.05. It cannot output fear or disgust by design.

![confusion](confusion_random_split.png)

## Cross-subset (train on the other subsets, test on the held-out one), macro-F1

| held-out subset | tha_rules | logreg_tha | logreg_blend | mlp_blend |
|---|---|---|---|---|
| GANmut-F | 25.4% | 49.1% | 58.3% | 64.1% |
| GANmut-V | 19.0% | 36.2% | 44.1% | 50.8% |
| Stable Diffusion | 22.5% | 27.3% | 29.3% | 31.3% |
| fineface | 28.3% | 37.8% | 40.4% | 42.8% |
| finefaceV2 | 27.6% | 37.1% | 39.0% | 40.9% |
