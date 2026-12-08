## Improvement ladder: macro-averaged precision / recall / F1 (%)
Full test 17,500 images; *_strict: 14621 images with no copy in any training set.

|   step | technique                              |   accuracy |   precision |   recall |   f1 |   accuracy_strict |   precision_strict |   recall_strict |   f1_strict |
|-------:|:---------------------------------------|-----------:|------------:|---------:|-----:|------------------:|-------------------:|----------------:|------------:|
|      0 | Pretrained, no fine-tuning (zero-shot) |       45.5 |        48.9 |     45.5 | 45.4 |              45.3 |               47.8 |            44.3 |        44.2 |
|      1 | Fine-tune, no augmentation             |       54.8 |        55   |     54.8 | 54.8 |              52.8 |               52.4 |            52.1 |        52.2 |
|      2 | + augmentation                         |       57.5 |        58   |     57.5 | 57.6 |              56   |               55.7 |            55.2 |        55.3 |
|      3 | + mirrored-photo averaging             |       58.2 |        58.7 |     58.2 | 58.3 |              56.7 |               56.4 |            55.9 |        56   |
|      4 | + more data, copies removed (195k)     |       70.1 |        70.3 |     70.1 | 70.1 |              69.5 |               69.3 |            69.1 |        69.2 |
|      5 | + label cleaning (dropped)             |       68.1 |        68.5 |     68.1 | 68.1 |              67.7 |               67.6 |            67.1 |        67.2 |
|      6 | Step 4 + 2-model averaging             |       71.3 |        71.5 |     71.3 | 71.3 |              70.8 |               70.6 |            70.3 |        70.4 |