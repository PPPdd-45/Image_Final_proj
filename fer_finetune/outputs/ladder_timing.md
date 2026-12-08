## Inference time per photo (Apple M4, MPS; cached 112 px inputs)

|   step | technique                              |   passes |   res |   ms_per_photo_batch1 |   ms_per_photo_batch256 |   photos_per_s_batch256 |
|-------:|:---------------------------------------|---------:|------:|----------------------:|------------------------:|------------------------:|
|      0 | Pretrained, no fine-tuning (zero-shot) |        1 |   224 |                  9.94 |                    2.85 |                  350.32 |
|      1 | Fine-tune, no augmentation             |        1 |   112 |                  9.32 |                    0.77 |                 1300.71 |
|      2 | + augmentation                         |        1 |   112 |                  9.3  |                    0.76 |                 1307.98 |
|      3 | + mirrored-photo averaging             |        2 |   112 |                 17.37 |                    1.48 |                  676.36 |
|      4 | + more data, copies removed (195k)     |        2 |   112 |                 17.36 |                    1.48 |                  676.24 |
|      5 | + label cleaning (dropped)             |        2 |   112 |                 17.35 |                    1.48 |                  676.31 |
|      6 | Step 4 + 2-model averaging             |        4 |   112 |                 33.34 |                    2.93 |                  341.02 |