# Emotion extraction on SyntFER: all methods

Same images (MediaPipe found a face) and same 80/20 test split for every method. Blendshape methods are trained on the 80%; the face-image models are used zero-shot (pretrained on AffectNet, never see SyntFER).

## 6 emotions (no neutral, as in Aldenhoven et al. 2026)

| method | input | accuracy | macro-F1 | ms/sample | recall anger | recall disgust | recall fear | recall happiness | recall sadness | recall surprise |
|---|---|---|---|---|---|---|---|---|---|---|
| mean_baseline (paper 2.7.1) | blendshapes | 36.9% | 29.3% | 0.044 | 68% | 1% | 5% | 87% | 13% | 46% |
| cosine_prototype (paper 2.7.2) | blendshapes | 43.8% | 41.1% | 0.012 | 34% | 23% | 29% | 79% | 25% | 70% |
| cosine_prototype, all 52 blendshapes | blendshapes | 46.0% | 44.1% | 0.012 | 44% | 21% | 32% | 70% | 36% | 69% |
| mlp_blend (52 blendshapes) | blendshapes | 66.5% | 66.1% | 0.134 | 60% | 51% | 70% | 79% | 63% | 75% |
| HSEmotion enet_b2_7 (zero-shot) | face image | 67.3% | 66.9% | 4.640 | 72% | 62% | 56% | 89% | 80% | 45% |
| HSEmotion enet_b0_8_best_vgaf (zero-shot) | face image | 69.7% | 69.5% | 2.856 | 79% | 56% | 56% | 90% | 82% | 55% |
| HSEmotion enet_b2_8 (zero-shot) | face image | 65.8% | 65.4% | 4.365 | 64% | 67% | 56% | 87% | 78% | 44% |
| HSEmotion enet_b0_8_va_mtl (zero-shot) | face image | 67.2% | 67.0% | 3.068 | 79% | 58% | 50% | 90% | 78% | 49% |
| HSEmotion mbf_va_mtl (zero-shot) | face image | 69.4% | 69.3% | 2.188 | 75% | 64% | 59% | 90% | 78% | 51% |
| HSEmotion mobilevit_va_mtl (zero-shot) | face image | 67.5% | 67.2% | 4.693 | 73% | 68% | 58% | 88% | 71% | 48% |
| POSTER V2 (Mao et al. 2023) (zero-shot) | face image | 68.5% | 68.3% | 8.768 | 78% | 53% | 56% | 91% | 81% | 53% |
| DDAMFN++ (Zhang et al. 2023) (zero-shot) | face image | 68.6% | 68.3% | 11.344 | 70% | 62% | 58% | 90% | 80% | 53% |

Unseen-generator macro-F1 (blendshape methods: trained on the other generator families; face-image models: zero-shot on that family):

| method | FineFace (v1+v2) | GANmut (F+V) | Stable Diffusion |
|---|---|---|---|
| mean_baseline (paper 2.7.1) | 35.3% | 28.5% | 24.9% |
| cosine_prototype (paper 2.7.2) | 35.9% | 31.7% | 27.8% |
| cosine_prototype, all 52 blendshapes | 35.2% | 32.9% | 28.3% |
| mlp_blend (52 blendshapes) | 40.5% | 39.1% | 33.8% |
| HSEmotion enet_b2_7 | 46.5% | 86.0% | 31.7% |
| HSEmotion enet_b0_8_best_vgaf | 44.3% | 90.2% | 29.9% |
| HSEmotion enet_b2_8 | 49.3% | 83.4% | 31.8% |
| HSEmotion enet_b0_8_va_mtl | 43.1% | 86.7% | 29.1% |
| HSEmotion mbf_va_mtl | 48.3% | 89.5% | 31.1% |
| HSEmotion mobilevit_va_mtl | 50.8% | 84.8% | 32.4% |
| POSTER V2 (Mao et al. 2023) | 43.9% | 88.3% | 30.9% |
| DDAMFN++ (Zhang et al. 2023) | 46.5% | 88.4% | 33.8% |

## 7 classes (with neutral)

| method | input | accuracy | macro-F1 | ms/sample | recall anger | recall disgust | recall fear | recall happiness | recall neutral | recall sadness | recall surprise |
|---|---|---|---|---|---|---|---|---|---|---|---|
| THA4 rules (original converter) | blendshapes | 31.6% | 24.4% | 0.037 | 57% | 0% | 0% | 85% | 8% | 31% | 39% |
| mean_baseline (paper 2.7.1) | blendshapes | 31.6% | 23.5% | 0.069 | 68% | 1% | 5% | 85% | 0% | 13% | 47% |
| cosine_prototype (paper 2.7.2) | blendshapes | 39.8% | 37.1% | 0.012 | 27% | 14% | 29% | 78% | 47% | 19% | 62% |
| cosine_prototype, all 52 blendshapes | blendshapes | 42.0% | 40.1% | 0.012 | 32% | 15% | 31% | 70% | 46% | 32% | 65% |
| mlp_blend (52 blendshapes) | blendshapes | 62.0% | 61.8% | 0.150 | 57% | 49% | 64% | 78% | 56% | 56% | 73% |
| HSEmotion enet_b2_7 (zero-shot) | face image | 63.7% | 63.2% | 4.640 | 73% | 62% | 54% | 87% | 52% | 79% | 41% |
| HSEmotion enet_b0_8_best_vgaf (zero-shot) | face image | 66.2% | 66.1% | 2.856 | 79% | 56% | 56% | 88% | 52% | 82% | 51% |
| HSEmotion enet_b2_8 (zero-shot) | face image | 61.8% | 61.3% | 4.365 | 65% | 64% | 54% | 86% | 45% | 78% | 42% |
| HSEmotion enet_b0_8_va_mtl (zero-shot) | face image | 63.4% | 63.2% | 3.068 | 78% | 58% | 50% | 89% | 48% | 77% | 44% |
| HSEmotion mbf_va_mtl (zero-shot) | face image | 65.3% | 65.0% | 2.188 | 74% | 64% | 58% | 88% | 50% | 77% | 46% |
| HSEmotion mobilevit_va_mtl (zero-shot) | face image | 63.5% | 63.2% | 4.693 | 73% | 65% | 56% | 87% | 49% | 70% | 45% |
| POSTER V2 (Mao et al. 2023) (zero-shot) | face image | 65.1% | 64.9% | 8.768 | 77% | 53% | 55% | 88% | 56% | 80% | 48% |
| DDAMFN++ (Zhang et al. 2023) (zero-shot) | face image | 65.8% | 65.6% | 11.344 | 69% | 61% | 57% | 88% | 59% | 78% | 49% |

Unseen-generator macro-F1 (blendshape methods: trained on the other generator families; face-image models: zero-shot on that family):

| method | FineFace (v1+v2) | GANmut (F+V) | Stable Diffusion |
|---|---|---|---|
| mean_baseline (paper 2.7.1) | 28.3% | 22.4% | 20.5% |
| cosine_prototype (paper 2.7.2) | 31.4% | 29.9% | 23.3% |
| cosine_prototype, all 52 blendshapes | 31.3% | 29.2% | 23.9% |
| mlp_blend (52 blendshapes) | 36.1% | 33.3% | 31.3% |
| HSEmotion enet_b2_7 | 42.9% | 83.4% | 26.8% |
| HSEmotion enet_b0_8_best_vgaf | 41.8% | 87.4% | 25.7% |
| HSEmotion enet_b2_8 | 43.8% | 80.5% | 26.6% |
| HSEmotion enet_b0_8_va_mtl | 39.6% | 84.1% | 24.2% |
| HSEmotion mbf_va_mtl | 44.4% | 86.0% | 26.6% |
| HSEmotion mobilevit_va_mtl | 45.4% | 82.0% | 28.0% |
| POSTER V2 (Mao et al. 2023) | 41.5% | 86.3% | 27.3% |
| DDAMFN++ (Zhang et al. 2023) | 43.8% | 87.0% | 29.8% |

