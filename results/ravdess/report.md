# Emotion extraction on RAVDESS video (webcam-like evaluation)

RAVDESS speech videos (Livingstone & Russo 2018), 24 actors, 7 classes (calm left out), 1248 clips, 69029 frames at 15 fps with a detected face. Front end = the webcam app's: MediaPipe FaceLandmarker in VIDEO mode, face crop = 1.25 x landmark box. No method was trained on RAVDESS except the last row (actor-independent CV).

| method | clip acc | clip macro-F1 [95% CI over actors] | normal / strong acc | frame F1 | frame F1 after 1 s | frame F1 with EMA | label switches/s raw -> EMA |
|---|---|---|---|---|---|---|---|
| HSEmotion enet_b2_7 (zero-shot) | 62.4% | 61.6% [56.9, 66.1] | 58% / 67% | 51.4% | 53.2% | 52.9% | 2.02 -> 0.97 |
| HSEmotion enet_b0_8_best_vgaf (zero-shot) | 60.6% | 59.3% [53.9, 64.4] | 57% / 64% | 49.7% | 51.5% | 51.3% | 2.00 -> 0.97 |
| HSEmotion enet_b2_8 (zero-shot) | 57.4% | 55.7% [49.0, 62.1] | 53% / 62% | 48.8% | 50.3% | 49.6% | 2.05 -> 1.01 |
| HSEmotion enet_b0_8_va_mtl (zero-shot) | 62.7% | 61.4% [54.8, 68.0] | 58% / 69% | 52.1% | 54.0% | 53.7% | 2.00 -> 0.99 |
| HSEmotion mbf_va_mtl (zero-shot) | 59.8% | 58.1% [52.6, 63.8] | 56% / 64% | 50.3% | 52.3% | 51.5% | 1.87 -> 0.90 |
| HSEmotion mobilevit_va_mtl (zero-shot) | 61.6% | 60.2% [53.8, 66.1] | 56% / 69% | 51.0% | 52.8% | 52.1% | 1.99 -> 0.96 |
| POSTER V2 (Mao et al. 2023) (zero-shot) | 61.6% | 60.4% [54.1, 66.5] | 57% / 68% | 51.5% | 53.4% | 52.8% | 1.91 -> 0.95 |
| DDAMFN++ (Zhang et al. 2023) (zero-shot) | 58.5% | 56.7% [50.2, 63.0] | 53% / 65% | 48.0% | 49.9% | 49.0% | 1.86 -> 0.90 |
| THA4 rules (threshold tuned on SyntFER) | 33.3% | 25.9% [22.1, 29.8] | 33% / 34% | 22.1% | 22.8% | 22.2% | 0.98 -> 0.72 |
| FACS cosine prototype (Table-1 blendshapes, SyntFER prototypes) | 27.2% | 23.1% [20.3, 25.8] | 26% / 28% | 22.2% | 22.9% | 22.4% | 1.58 -> 0.78 |
| FACS cosine prototype (52 blendshapes, SyntFER prototypes) | 38.3% | 36.6% [32.5, 40.0] | 36% / 41% | 30.4% | 31.7% | 31.7% | 2.18 -> 1.19 |
| MLP on 52 blendshapes (trained on SyntFER) | 41.1% | 37.5% [33.4, 41.0] | 39% / 43% | 30.5% | 30.9% | 31.7% | 3.58 -> 1.73 |
| MLP on 52 blendshapes (RAVDESS, actor-independent 6-fold CV) | 51.5% | 48.2% [43.0, 53.4] | 46% / 59% | 39.2% | 40.7% | 41.0% | 3.54 -> 1.81 |

Clip-level recall per class:

| method | anger | disgust | fear | happiness | neutral | sadness | surprise |
|---|---|---|---|---|---|---|---|
| HSEmotion enet_b2_7 (zero-shot) | 42% | 92% | 46% | 80% | 71% | 56% | 55% |
| HSEmotion enet_b0_8_best_vgaf (zero-shot) | 43% | 81% | 33% | 86% | 72% | 62% | 52% |
| HSEmotion enet_b2_8 (zero-shot) | 24% | 88% | 33% | 78% | 65% | 60% | 57% |
| HSEmotion enet_b0_8_va_mtl (zero-shot) | 38% | 81% | 38% | 92% | 73% | 70% | 53% |
| HSEmotion mbf_va_mtl (zero-shot) | 36% | 80% | 28% | 91% | 82% | 61% | 52% |
| HSEmotion mobilevit_va_mtl (zero-shot) | 28% | 91% | 43% | 82% | 55% | 68% | 61% |
| POSTER V2 (Mao et al. 2023) (zero-shot) | 35% | 83% | 36% | 84% | 68% | 66% | 61% |
| DDAMFN++ (Zhang et al. 2023) (zero-shot) | 29% | 85% | 37% | 84% | 52% | 72% | 47% |
| THA4 rules (threshold tuned on SyntFER) | 89% | 0% | 0% | 87% | 31% | 3% | 22% |
| FACS cosine prototype (Table-1 blendshapes, SyntFER prototypes) | 55% | 5% | 1% | 53% | 48% | 1% | 40% |
| FACS cosine prototype (52 blendshapes, SyntFER prototypes) | 59% | 39% | 2% | 60% | 44% | 22% | 44% |
| MLP on 52 blendshapes (trained on SyntFER) | 45% | 35% | 10% | 86% | 10% | 35% | 49% |
| MLP on 52 blendshapes (RAVDESS, actor-independent 6-fold CV) | 61% | 80% | 36% | 82% | 17% | 32% | 35% |

Crop-scale ablation (HSEmotion enet_b0_8_best_vgaf):

| crop scale | clip F1 | frame F1 |
|---|---|---|
| 1.00 | 59.5% | 49.8% |
| 1.10 | 59.5% | 50.2% |
| 1.25 | 59.3% | 49.7% |
| 1.40 | 58.2% | 49.4% |
| 1.60 | 57.6% | 48.0% |
