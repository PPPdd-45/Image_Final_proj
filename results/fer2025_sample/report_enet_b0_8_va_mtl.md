# enet_b0_8_va_mtl on a FER2025 sample (zero-shot)

53865 images: 5 byte ranges of 8 MB spread over each class tar. 98% grayscale. See the script docstring for why this is not a clean benchmark (AffectNet leakage, augmented duplicates).

### all sampled images

accuracy 40.2%, macro-F1 42.1%, n = 53865

| class | precision | recall | F1 | n |
|---|---|---|---|---|
| anger | 33% | 31% | 32% | 8565 |
| disgust | 72% | 37% | 49% | 7188 |
| fear | 27% | 40% | 32% | 8591 |
| happiness | 69% | 66% | 68% | 5957 |
| neutral | 24% | 46% | 32% | 5714 |
| sadness | 59% | 33% | 42% | 9085 |
| surprise | 42% | 38% | 40% | 8765 |

### grayscale images (FER2013 / CK+-like)

accuracy 39.7%, macro-F1 41.7%, n = 52756

| class | precision | recall | F1 | n |
|---|---|---|---|---|
| anger | 33% | 31% | 32% | 8514 |
| disgust | 72% | 37% | 49% | 7001 |
| fear | 27% | 40% | 32% | 8556 |
| happiness | 69% | 66% | 67% | 5732 |
| neutral | 22% | 45% | 30% | 5203 |
| sadness | 59% | 33% | 43% | 9060 |
| surprise | 42% | 38% | 40% | 8690 |

### colour images (AffectNet / RAF-DB-like; possible training-data leakage)

accuracy 60.4%, macro-F1 50.5%, n = 1109

| class | precision | recall | F1 | n |
|---|---|---|---|---|
| anger | 16% | 57% | 25% | 51 |
| disgust | 87% | 50% | 64% | 187 |
| fear | 31% | 46% | 37% | 35 |
| happiness | 68% | 86% | 76% | 225 |
| neutral | 88% | 53% | 66% | 511 |
| sadness | 11% | 36% | 17% | 25 |
| surprise | 61% | 77% | 68% | 75 |

### confusion (all, rows true, %)

| true \ pred | ange | disg | fear | happ | neut | sadn | surp |
|---|---|---|---|---|---|---|---|
| anger | 31 | 5 | 25 | 3 | 19 | 2 | 16 |
| disgust | 24 | 37 | 12 | 3 | 12 | 7 | 5 |
| fear | 8 | 1 | 40 | 4 | 22 | 8 | 17 |
| happiness | 3 | 2 | 9 | 66 | 11 | 1 | 8 |
| neutral | 19 | 1 | 9 | 8 | 46 | 9 | 7 |
| sadness | 14 | 3 | 18 | 4 | 21 | 33 | 6 |
| surprise | 6 | 1 | 39 | 2 | 13 | 1 | 38 |
