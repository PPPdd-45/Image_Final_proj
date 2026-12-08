# FER2025 step 0: baseline (no image processing)

Fixed random sample of FER2025: 300 images per class, 2,100 images (seed 0). 93% grayscale. Original image sizes: {'75x75': 2025, '350x350': 33, 'other sizes': 42} (all resized to 75x75 for the experiments).

## Result

| images | n | Accuracy |
|---|---|---|
| all | 2,100 | 51.2% |
| grayscale (FER2013 / CK+-like) | 1,955 | 50.3% |
| colour (AffectNet / RAF-DB-like) | 145 | 63.4% |

## Recall per class

| anger | disgust | fear | happiness | neutral | sadness | surprise |
|---|---|---|---|---|---|---|
| 52% | 39% | 44% | 76% | 54% | 48% | 45% |

`*` = significantly different from the reference (no processing) on the same images: 95% CI of a paired bootstrap over images (1000 rounds) excludes 0. **Bold** = best row of the table.
