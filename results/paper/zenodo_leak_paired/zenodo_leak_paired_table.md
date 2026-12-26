# Patient leakage on the Sri Lankan photos, paired on identical test photographs

Test patients fixed by a patient-level 70/15/15 split; each keeps about half of its photos as test photos. clean: those patients' other photos are not used. leaky: they are added to training, and the same number of training photos of the same category is removed, so training size and category mix are equal. Both arms share validation patients and test photos. DINOv2-base, one recipe, seed = split seed = training seed. 95% intervals: paired bootstrap over test patients.

| Seed | Test photos (patients) | Arm | Accuracy | Balanced accuracy | Macro F1 | Cancer AUROC |
|---|---|---|---|---|---|---|
| 42 | 220 (78) | clean | 67.3% | 64.1% | 0.626 | 0.932 |
| 42 | 220 (78) | leaky | 66.4% | 68.1% | 0.614 | 0.920 |
| 43 | 334 (67) | clean | 69.2% | 76.1% | 0.570 | 0.989 |
| 43 | 334 (67) | leaky | 65.9% | 64.0% | 0.528 | 0.958 |
| 44 | 214 (75) | clean | 74.3% | 69.3% | 0.672 | 0.980 |
| 44 | 214 (75) | leaky | 78.0% | 80.2% | 0.753 | 0.873 |

## Gain from leakage: leaky minus clean, same photos

- seed 42: accuracy **-0.9 (-7.5 to +5.4) points**, balanced accuracy +4.0 (-2.9 to +14.2) points, macro F1 -1.2 (-8.1 to +6.1) (x100), cancer AUROC -0.012 (-0.079 to +0.025); photos right only when leaky 19, only when clean 21
- seed 43: accuracy **-3.3 (-11.0 to +0.9) points**, balanced accuracy -12.1 (-14.3 to -0.1) points, macro F1 -4.2 (-10.8 to -0.8) (x100), cancer AUROC -0.032 (-0.044 to -0.020); photos right only when leaky 32, only when clean 43
- seed 44: accuracy **+3.7 (-1.5 to +9.7) points**, balanced accuracy +10.9 (+3.3 to +19.5) points, macro F1 +8.1 (+0.3 to +15.9) (x100), cancer AUROC -0.107 (-0.701 to +0.028); photos right only when leaky 21, only when clean 13
- mean over seeds: accuracy -0.2 points, balanced accuracy +0.9 points, macro f1 +0.9 points, cancer auroc -0.050
