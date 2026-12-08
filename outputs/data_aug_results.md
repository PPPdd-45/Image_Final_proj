## Accuracy, seed 0 single models (full test 17,500 / strict 14621)

| data   | augmentation   | variant   |   acc |   acc_strict |
|:-------|:---------------|:----------|------:|-------------:|
| 35k    | no aug         | single    | 54.53 |        52.44 |
| 35k    | no aug         | + mirror  | 55.59 |        53.51 |
| 35k    | aug            | single    | 57.59 |        56.1  |
| 35k    | aug            | + mirror  | 58.23 |        56.69 |
| 195k   | no aug         | single    | 66.59 |        66.31 |
| 195k   | no aug         | + mirror  | 67.13 |        66.72 |
| 195k   | aug            | single    | 69.21 |        68.7  |
| 195k   | aug            | + mirror  | 69.91 |        69.32 |

## Effects, points [95% paired bootstrap CI]

| variant   | effect             | gain                 | gain_strict          |
|:----------|:-------------------|:---------------------|:---------------------|
| single    | augmentation, 35k  | +3.1 [+2.4, +3.7]    | +3.7 [+3.0, +4.3]    |
| single    | augmentation, 195k | +2.6 [+2.0, +3.2]    | +2.4 [+1.7, +3.1]    |
| single    | more data, no aug  | +12.1 [+11.3, +12.8] | +13.9 [+13.1, +14.7] |
| single    | more data, aug     | +11.6 [+10.9, +12.4] | +12.6 [+11.8, +13.4] |
| + mirror  | augmentation, 35k  | +2.6 [+2.0, +3.3]    | +3.2 [+2.5, +3.8]    |
| + mirror  | augmentation, 195k | +2.8 [+2.1, +3.4]    | +2.6 [+1.9, +3.3]    |
| + mirror  | more data, no aug  | +11.5 [+10.8, +12.3] | +13.2 [+12.3, +14.1] |
| + mirror  | more data, aug     | +11.7 [+11.0, +12.4] | +12.6 [+11.9, +13.4] |