# Number check

Manuscript `submission/manuscript_export.md`; 568 numbers checked, 12 untraced.

Level A: checked against the section's own result files. Level B: checked against the numbers written in the Results, Methods, tables and supplement. *Chance* = share of random 'xx.x%' accuracies that would pass against the same values (lower is a stronger check).

| Section | Level | Numbers | Untraced | Chance |
|---|---|---|---|---|
| Abstract | B | 22 | 1 | 54% |
| 1 Introduction | B | 6 | 0 | 50% |
| 2.1 Published results on MOD | A | 32 | 3 | 7% |
| 2.2 Data leakage in medical imaging | A | 2 | 1 | 9% |
| 2.3 Leakage in oral imaging | A | 3 | 0 | 7% |
| 3.1 Datasets | A | 17 | 0 | 99% |
| 3.2 Tracing copies to photographs | A | 6 | 0 | 98% |
| 3.3 Splits | A | 30 | 0 | 98% |
| 3.4 Model and training | A | 28 | 0 | 99% |
| 3.6 Patient leakage on a second dataset | A | 8 | 1 | 99% |
| 3.7 Statistics | A | 11 | 0 | 99% |
| 4.1 Every released test image has a sibling in training | A | 12 | 0 | 95% |
| 4.2 Same model, same files: the split decides the score | A | 29 | 0 | 97% |
| 4.3 The gap holds across networks and seeds | A | 69 | 0 | 37% |
| 4.4 Honest benchmark | A | 141 | 0 | 88% |
| 4.5 What 74 test photographs can show | A | 19 | 4 | 73% |
| 4.6 Selective prediction | A | 28 | 0 | 73% |
| 4.7 External test on Sri Lankan photographs | A | 47 | 1 | 43% |
| 4.8 Patient leakage on the Sri Lankan photographs | A | 30 | 1 | 12% |
| 5.2 What an honest MOD number is | B | 3 | 0 | 53% |
| 5.4 Limitations | B | 8 | 0 | 53% |
| 6 Conclusion | B | 7 | 0 | 51% |
| Highlights | B | 10 | 0 | 52% |

## Untraced numbers

| Section | Line | Number | Context |
|---|---|---|---|
| Abstract | 15 | 5,000 | (MOD) dataset, about 500 clinical photographs distributed as roughly 5,000 augmented images, has reported accuracies of |
| 2.1 Published results on MOD | 49 | 84.00 | te on augmented copies ( ). One study in this journal reports a lower 84.00% on MOD with a fuzzy-rank CNN ensemble  ; it |
| 2.1 Published results on MOD | 49 | 83.3 | is not stated in the abstract, and our result on the Kaggle folders (83.3–85.2%) is close to it **\[confirm the split |
| 2.1 Published results on MOD | 49 | 85.2 | ot stated in the abstract, and our result on the Kaggle folders (83.3–85.2%) is close to it **\[confirm the split from |
| 2.2 Data leakage in medical imaging | 67 | 72.6 | blic tabular dataset found that published accuracies near 98% fell to 72.6% under duplicate-aware cross-validation  , a |
| 3.6 Patient leakage on a second dataset | 133 | 651 | near-identical photograph (dHash distance ≤ 6) were joined (63 joins, 651 groups), so that one person cannot appear on |
| 4.5 What 74 test photographs can show | 212 | 501 | Repeated cross-validation over all 501 photographs gives the same picture with more |
| 4.5 What 74 test photographs can show | 212 | 74.4 | v2-base had the highest mean fold macro F1 (0.742, SD 0.049; accuracy 74.4%), followed by DINOv2-small (0.715) and ViT- |
| 4.5 What 74 test photographs can show | 212 | 0.616 | by DINOv2-small (0.715) and ViT-B/16 (0.707), then MobileNetV3-Large (0.616), ResNet-50 (0.566) and EfficientNet-B0 (0.5 |
| 4.5 What 74 test photographs can show | 212 | 0.566 | 715) and ViT-B/16 (0.707), then MobileNetV3-Large (0.616), ResNet-50 (0.566) and EfficientNet-B0 (0.562). Each of the th |
| 4.7 External test on Sri Lankan photographs | 222 | 3,000 | Of 3,000 photographs, 14 lay within the hash threshol |
| 4.8 Patient leakage on the Sri Lankan photographs | 232 | 32 | of the effect varies strongly between seeds (Supplementary Table  ).&#32; |
