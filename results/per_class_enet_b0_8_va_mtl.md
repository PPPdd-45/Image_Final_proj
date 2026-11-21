# Per-class results: enet_b0_8_va_mtl

Precision: of the frames/clips/images the model labelled X, the share that really are X. Recall: of the real X, the share the model found.

### RAVDESS, frame level (69029 frames at 15 fps; what the avatar would show, no smoothing)

accuracy 53.4%, macro-F1 52.1%

| class | precision | recall | F1 | n | most often mistaken for |
|---|---|---|---|---|---|
| anger | 65% | 32% | 43% | 11151 | neutral (25%) |
| disgust | 72% | 69% | 71% | 11352 | sadness (23%) |
| fear | 65% | 35% | 45% | 10296 | surprise (23%) |
| happiness | 77% | 79% | 78% | 10490 | surprise (14%) |
| neutral | 26% | 56% | 36% | 5046 | surprise (27%) |
| sadness | 48% | 60% | 53% | 10645 | neutral (17%) |
| surprise | 36% | 43% | 39% | 10049 | neutral (19%) |

### RAVDESS, clip level (1248 clips, mean probability over the clip)

accuracy 62.7%, macro-F1 61.4%

| class | precision | recall | F1 | n | most often mistaken for | recall normal intensity | recall strong intensity |
|---|---|---|---|---|---|---|---|
| anger | 73% | 38% | 49% | 192 | neutral (30%) | 27% | 48% |
| disgust | 83% | 81% | 82% | 192 | sadness (19%) | 82% | 79% |
| fear | 78% | 38% | 51% | 192 | sadness (24%) | 23% | 53% |
| happiness | 85% | 92% | 88% | 192 | surprise (8%) | 94% | 91% |
| neutral | 35% | 73% | 47% | 96 | surprise (20%) | 73% | - |
| sadness | 54% | 70% | 61% | 192 | neutral (17%) | 60% | 80% |
| surprise | 48% | 53% | 50% | 192 | neutral (12%) | 44% | 61% |

### SyntFER, 7-class test split (50396 images)

accuracy 63.4%, macro-F1 63.2%

| class | precision | recall | F1 | n | most often mistaken for |
|---|---|---|---|---|---|
| anger | 48% | 78% | 60% | 7105 | sadness (13%) |
| disgust | 79% | 58% | 67% | 6799 | anger (18%) |
| fear | 91% | 50% | 64% | 7248 | sadness (15%) |
| happiness | 68% | 89% | 77% | 7209 | sadness (5%) |
| neutral | 63% | 48% | 55% | 7213 | anger (21%) |
| sadness | 51% | 77% | 61% | 7261 | anger (13%) |
| surprise | 86% | 44% | 59% | 7561 | happiness (16%) |

