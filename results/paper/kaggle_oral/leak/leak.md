# Kaggle "Oral Diseases": random split against copy-group split

DINOv2-base, MOD sweep recipe, 6 classes, labels as released, 70/15/15 stratified by class. Cells: mean over seeds (min-max).

| Split | Test images | With a copy in training | Accuracy | Macro F1 | Accuracy, test images with a copy in training | Accuracy, without | Accuracy, images with a copy under another label | n |
|---|---|---|---|---|---|---|---|---|
| random | 1747 | 96.1% | 94.1% (93.8-94.7) | 0.934 | 94.1% (93.7-94.6) | 94.4% (91.1-96.4) | 66.0% (64.1-69.5) | 3 |
| group | 1680 | 0.0% | 87.4% (83.4-89.6) | 0.850 | - | 87.4% (83.4-89.6) | 65.1% (61.7-67.5) | 3 |

Gap (random minus group, same seed): +4.2, +10.4, +5.4 points (mean +6.6).
