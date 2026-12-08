# Leak experiment: same model, four ways of splitting MOD

Model: dinov2_base, one network, same recipe for every row (30 epochs max, early stop on val macro F1).
Augmented MOD = every photo + 9 flipped / rotated / sheared / zoomed copies.
95% intervals: bootstrap over test PHOTOS (an original photo and its augmented / near-identical copies are drawn together), so the 740-752 augmented test images count as the ~74-501 photos they come from.
"Copy in training" = the test image, or a flipped/rotated/near-identical version of it, is in the training set.

## Audit of the shipped folders

14 of 54 shipped test images (26%) have a copy in Training/Validation (4 identical files, 10 flipped/rotated/near copies). Details: `audit.txt`.

Augmented MOD release (5143 images): 1028 of 1028 test images (100%) belong to an original photo that also has images in Training/Validation; the 1028 test images come from 452 photos. Grouping: 539 images matched to our originals by hash, 5 by image similarity, 4599 unmatched; file-name groups agree with the hash in 22 of 25 checks.

## Results

| Split | Classes | Train / val / test | Test photos | Test accuracy (95% CI) | Test macro F1 (95% CI) | Test images with a copy in training | Accuracy on those | Accuracy on the rest |
|---|---|---|---|---|---|---|---|---|
| Group split v1 (ours, leakage-free) | 7 | 351 / 76 / 74 | 74 | 74.3% (64-84) | 0.745 (0.63-0.83) | 0 of 74 | - | 74.3% |
| Kaggle folders as shipped | 7 | 407 / 55 / 54 | 54 | 83.3% (74-93) | 0.832 (0.71-0.92) | 14 of 54 | 100.0% | 77.5% |
| Augmented MOD, group split | 7 | 3510 / 760 / 740 | 74 | 69.6% (60-79) | 0.689 (0.58-0.77) | 0 of 740 | - | 69.6% |
| Augmented MOD, random split (as published) | 7 | 3507 / 751 / 752 | 393 | 99.9% (99.6-100.0) | 0.999 (0.99-1.00) | 752 of 752 | 99.9% | - |
| Released augmented MOD, its own folders (as published) | 7 | 3087 / 1028 / 1028 | 452 | 99.6% (98.9-100.0) | 0.996 (0.99-1.00) | 1028 of 1028 | 99.6% | - |
| Released augmented MOD, regrouped by our split v1 | 7 | 3629 / 773 / 741 | 72 | 70.6% (61-80) | 0.712 (0.60-0.79) | 0 of 741 | - | 70.6% |
| Group split v1 (ours, leakage-free) | 6 | 351 / 76 / 74 | 74 | 74.3% (64-84) | 0.732 (0.61-0.82) | 0 of 74 | - | 74.3% |
| Kaggle folders as shipped | 6 | 407 / 55 / 54 | 54 | 85.2% (76-94) | 0.856 (0.75-0.94) | 14 of 54 | 100.0% | 80.0% |
| Augmented MOD, group split | 6 | 3510 / 760 / 740 | 74 | 69.6% (60-79) | 0.695 (0.59-0.78) | 0 of 740 | - | 69.6% |
| Augmented MOD, random split (as published) | 6 | 3507 / 751 / 752 | 393 | 99.9% (99.6-100.0) | 0.999 (1.00-1.00) | 752 of 752 | 99.9% | - |
| Released augmented MOD, its own folders (as published) | 6 | 3087 / 1028 / 1028 | 452 | 99.6% (98.9-100.0) | 0.996 (0.99-1.00) | 1028 of 1028 | 99.6% | - |
| Released augmented MOD, regrouped by our split v1 | 6 | 3629 / 773 / 741 | 72 | 73.3% (64-82) | 0.728 (0.63-0.81) | 0 of 741 | - | 73.3% |

## Inflation caused by the split

- 7 classes, released augmented MOD, its folders vs regrouped by photo: accuracy 99.6% vs 70.6% (**+29.0 points**), macro F1 0.9958 vs 0.7117
- 7 classes, same augmented images, random vs group split: accuracy 99.9% vs 69.6% (**+30.3 points**), macro F1 0.9985 vs 0.6892
- 7 classes, shipped folders vs our group split: accuracy 83.3% vs 74.3% (**+9.0 points**), macro F1 0.8315 vs 0.7453
- 6 classes, released augmented MOD, its folders vs regrouped by photo: accuracy 99.6% vs 73.3% (**+26.3 points**), macro F1 0.9958 vs 0.7283
- 6 classes, same augmented images, random vs group split: accuracy 99.9% vs 69.6% (**+30.3 points**), macro F1 0.9987 vs 0.6951
- 6 classes, shipped folders vs our group split: accuracy 85.2% vs 74.3% (**+10.9 points**), macro F1 0.8558 vs 0.7324
