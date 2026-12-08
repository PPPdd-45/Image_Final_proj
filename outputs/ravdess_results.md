## RAVDESS test: actors 21-24 (4021 frames, 208 clips), macro precision / recall / F1 (%)

Per-frame scores; step 7 is per clip. acc_clip / f1_clip: same model, one answer per clip.
Gains: points [95% CI, bootstrap over clips].

| step   | technique                                           |   accuracy |   precision |   recall |   f1 |   acc_clip |   f1_clip | accuracy gain vs       |
|:-------|:----------------------------------------------------|-----------:|------------:|---------:|-----:|-----------:|----------:|:-----------------------|
| 0      | Pretrained, no fine-tuning (zero-shot)              |       43.7 |        49.5 |     44.6 | 43.4 |       55.8 |      54.5 |                        |
| 0b     | Our FER2025 final model as-is (no RAVDESS training) |       36.7 |        42.9 |     34   | 31.3 |       34.1 |      23.6 | 0: -7.0 [-11.1, -2.6]  |
| 1      | Fine-tune on RAVDESS, no augmentation               |       43.7 |        46.1 |     43.5 | 40.2 |       51.7 |      46.4 | 0: -0.0 [-6.0, +5.9]   |
| 2      | + augmentation                                      |       46.9 |        49.6 |     47.2 | 44.5 |       52.9 |      48.5 | 1: +3.3 [+0.4, +6.2]   |
| 3      | + mirrored-photo averaging                          |       46.6 |        48.5 |     46.8 | 44.2 |       52.6 |      48.8 | 2: -0.3 [-1.2, +0.6]   |
| 4      | + more data: start from FER2025 195k model          |       52.9 |        54.6 |     54.8 | 51.4 |       63.5 |      60.7 | 3: +6.2 [+2.8, +9.6]   |
| 5      | Step 3 trained on all frames (not filtered)         |       48.4 |        49.6 |     47.1 | 45.5 |       57   |      52.9 | 3: +1.8 [-0.2, +3.8]   |
| 6      | Step 4 + 2-model averaging                          |       53.1 |        54.2 |     55.2 | 51.5 |       63.9 |      61.5 | 4: +0.3 [-0.4, +0.9]   |
| 7      | Step 6 + clip averaging (one answer per video)      |       63.9 |        63.8 |     66.5 | 61.5 |       63.9 |      61.5 | 6: +11.8 [+8.1, +15.2] |

## Start model x augmentation (single models, per frame accuracy and F1)

| start from   |   no augmentation |   no augmentation (F1) |   augmentation |   augmentation (F1) |
|:-------------|------------------:|-----------------------:|---------------:|--------------------:|
| HSEmotion    |              43.7 |                   40.2 |           46.9 |                44.5 |
| FER2025 195k |              50.7 |                   49.7 |           52.1 |                50.8 |