# FACS prototype + cosine similarity (Aldenhoven et al., Sensors 2026) on SyntFER

Blendshapes from MediaPipe FaceLandmarker (THA4 front end). 251980 images with a detected face.
Paper Table 1 subset: 23 blendshapes: browDownLeft, browDownRight, browInnerUp, browOuterUpLeft, browOuterUpRight, cheekSquintLeft, cheekSquintRight, eyeSquintLeft, eyeSquintRight, eyeWideLeft, eyeWideRight, jawOpen, mouthFrownLeft, mouthFrownRight, mouthLowerDownLeft, mouthLowerDownRight, mouthPucker, mouthSmileLeft, mouthSmileRight, mouthStretchLeft, mouthStretchRight, noseSneerLeft, noseSneerRight.

Reference: the paper reports 68.3%% accuracy (7 posed emotions incl. contempt, 31 subjects, ARKit, per-subject z-scoring); mean baseline 40.2%%.

## 6 emotions (neutral excluded, as in the paper; contempt not in SyntFER)

Random split: train 172732 / test 43183 (stratified by subset x emotion).

| method | accuracy | macro-F1 | ms/sample | recall anger | recall disgust | recall fear | recall happiness | recall sadness | recall surprise |
|---|---|---|---|---|---|---|---|---|---|
| mean_baseline (paper 2.7.1) | 36.9% | 29.3% | 0.044 | 68% | 1% | 5% | 87% | 13% | 46% |
| cosine_prototype (paper 2.7.2) | 43.8% | 41.1% | 0.012 | 34% | 23% | 29% | 79% | 25% | 70% |
| cosine_prototype, all 52 blendshapes | 46.0% | 44.1% | 0.012 | 44% | 21% | 32% | 70% | 36% | 69% |
| mlp_blend (52 blendshapes) | 66.5% | 66.1% | 0.134 | 60% | 51% | 70% | 79% | 63% | 75% |

Cosine prototype one-vs-rest AUC: anger 0.76, disgust 0.70, fear 0.79, happiness 0.88, sadness 0.70, surprise 0.86

![6class](confusion_6class.png)

Cross-generator (train on the other generator families, test on the held-out one), macro-F1:

| held-out | mean_baseline (paper 2.7.1) | cosine_prototype (paper 2.7.2) | cosine_prototype, all 52 blendshapes | mlp_blend (52 blendshapes) |
|---|---|---|---|---|
| FineFace (v1+v2) | 35.3% | 35.9% | 35.2% | 40.5% |
| GANmut (F+V) | 28.5% | 31.7% | 32.9% | 39.1% |
| Stable Diffusion | 24.9% | 27.8% | 28.3% | 33.8% |

## 7 classes (neutral added as an extra prototype)

Random split: train 201584 / test 50396 (stratified by subset x emotion).

| method | accuracy | macro-F1 | ms/sample | recall anger | recall disgust | recall fear | recall happiness | recall neutral | recall sadness | recall surprise |
|---|---|---|---|---|---|---|---|---|---|---|
| mean_baseline (paper 2.7.1) | 31.6% | 23.5% | 0.069 | 68% | 1% | 5% | 85% | 0% | 13% | 47% |
| cosine_prototype (paper 2.7.2) | 39.8% | 37.1% | 0.012 | 27% | 14% | 29% | 78% | 47% | 19% | 62% |
| cosine_prototype, all 52 blendshapes | 42.0% | 40.1% | 0.012 | 32% | 15% | 31% | 70% | 46% | 32% | 65% |
| mlp_blend (52 blendshapes) | 62.0% | 61.8% | 0.150 | 57% | 49% | 64% | 78% | 56% | 56% | 73% |

Cosine prototype one-vs-rest AUC: anger 0.74, disgust 0.66, fear 0.80, happiness 0.89, neutral 0.77, sadness 0.68, surprise 0.85

![7class](confusion_7class.png)

Cross-generator (train on the other generator families, test on the held-out one), macro-F1:

| held-out | mean_baseline (paper 2.7.1) | cosine_prototype (paper 2.7.2) | cosine_prototype, all 52 blendshapes | mlp_blend (52 blendshapes) |
|---|---|---|---|---|
| FineFace (v1+v2) | 28.3% | 31.4% | 31.3% | 36.1% |
| GANmut (F+V) | 22.4% | 29.9% | 29.2% | 33.3% |
| Stable Diffusion | 20.5% | 23.3% | 23.9% | 31.3% |

