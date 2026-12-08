## RAVDESS only (pretrained HSEmotion -> fine-tune on RAVDESS; no FER2025)
Test actors 21-24; per frame except clip rows; points [95%% CI, bootstrap over clips]

| step   | technique                                       |   accuracy |   precision |   recall |   f1 | accuracy gain             |
|:-------|:------------------------------------------------|-----------:|------------:|---------:|-----:|:--------------------------|
| 0      | Pretrained, no fine-tuning (zero-shot)          |       43.7 |        49.5 |     44.6 | 43.4 |                           |
| 1      | Fine-tune on RAVDESS, no augmentation           |       43.7 |        46.1 |     43.5 | 40.2 | vs 0: -0.0 [-6.0, +5.9]   |
| 2      | + augmentation                                  |       46.9 |        49.6 |     47.2 | 44.5 | vs 1: +3.3 [+0.4, +6.2]   |
| 3      | + mirrored-photo averaging                      |       46.6 |        48.5 |     46.8 | 44.2 | vs 2: -0.3 [-1.2, +0.6]   |
| 4      | + 2-model averaging                             |       47.1 |        48.3 |     47.2 | 44.7 | vs 3: +0.4 [-0.1, +0.9]   |
| 5      | + clip averaging (one answer per video)         |       52.4 |        47.1 |     52.2 | 48.2 | vs 4: +5.7 [+2.4, +9.0]   |
| alt    | Step 5 trained on all frames (not filtered)     |       56.2 |        58.6 |     54.5 | 52.6 | vs 5: +4.0 [-0.8, +8.7]   |
| 0c     | Zero-shot + clip averaging (no training at all) |       55.8 |        62.8 |     57.1 | 54.5 | vs 0: +12.3 [+8.3, +16.6] |