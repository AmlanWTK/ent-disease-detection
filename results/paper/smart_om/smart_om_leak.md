# SMART-OM: split by photo vs split by patient (part B)

Normal vs abnormal, DINOv2-base, 5-fold cross-validation, repeats 42, 43, 44. Both splits score every photo. 95% intervals: 2000 paired bootstrap draws of patients.

| Measure | By photo | By patient | Gap |
|---|---|---|---|
| AUROC (primary) | 0.917 (0.901 to 0.932) | 0.913 (0.896 to 0.929) | 0.004 (-0.008 to 0.015) |
| Balanced accuracy | 0.820 (0.798 to 0.840) | 0.814 (0.790 to 0.839) | 0.006 (-0.010 to 0.022) |
| Macro F1 | 0.798 (0.776 to 0.818) | 0.790 (0.767 to 0.813) | 0.008 (-0.006 to 0.022) |
| Accuracy | 0.905 (0.894 to 0.916) | 0.899 (0.887 to 0.911) | 0.006 (-0.001 to 0.013) |
| Sensitivity, abnormal | 0.705 (0.664 to 0.746) | 0.700 (0.653 to 0.747) | 0.005 (-0.025 to 0.038) |

AUROC gap in each repeat: seed 42 -0.025, seed 43 -0.002, seed 44 +0.038

Exploratory: sensitivity on abnormal photos, by whether the same patient has another abnormal photo in training under the split by photo:

| Another abnormal photo in training | Photo scores (all repeats) | Models split by photo | Models split by patient |
|---|---|---|---|
| yes | 625 | 0.738 | 0.730 |
| no | 284 | 0.634 | 0.634 |
