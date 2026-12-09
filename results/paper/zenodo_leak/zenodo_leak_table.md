# Patient leakage on a second dataset: Sri Lankan oral photos (Zenodo 10664056)

3000 photos of 714 patients, 4 categories (Healthy / Benign / OPMD / OCA), 70/15/15 split stratified by category. Same recipe for every run: DINOv2-base, AdamW, lr 3e-4 / 3e-5, up to 30 epochs, early stop on val macro F1, 224 px, no TTA. Seed = split seed = training seed.
95% intervals: bootstrap over test PATIENTS (all photos of a patient drawn together) for both splits.
"Near copy" = a flip/rotation-invariant dHash within 6 bits of a training photo.

| Split | Seed | Train / val / test photos | Test patients | Accuracy (95% CI) | Balanced accuracy (95% CI) | Macro F1 (95% CI) | Test photos whose patient is in training | Accuracy on those | Accuracy on the rest | Near copies in training |
|---|---|---|---|---|---|---|---|---|---|---|
| Random split by photo (patients on both sides) | 42 | 2100 / 449 / 451 | 291 | 72.3% (66.7%-77.9%) | 75.0% (68.4%-80.7%) | 0.733 (0.669-0.790) | 408 of 451 | 73.3% | 62.8% | 10 |
| Random split by photo (patients on both sides) | 43 | 2100 / 449 / 451 | 287 | 76.0% (71.3%-80.3%) | 74.3% (66.8%-80.5%) | 0.716 (0.647-0.771) | 418 of 451 | 76.6% | 69.7% | 12 |
| Random split by photo (patients on both sides) | 44 | 2100 / 449 / 451 | 290 | 73.4% (68.5%-77.6%) | 73.0% (65.8%-78.7%) | 0.705 (0.634-0.757) | 418 of 451 | 75.1% | 51.5% | 11 |
| Split by patient (each patient on one side) | 42 | 2140 / 436 / 424 | 98 | 64.9% (58.8%-70.5%) | 58.1% (51.5%-63.8%) | 0.586 (0.505-0.644) | 0 of 424 | - | 64.9% | 1 |
| Split by patient (each patient on one side) | 43 | 1929 / 402 / 669 | 98 | 72.2% (65.2%-76.4%) | 72.9% (63.8%-79.1%) | 0.623 (0.546-0.677) | 0 of 669 | - | 72.2% | 4 |
| Split by patient (each patient on one side) | 44 | 2137 / 445 / 418 | 98 | 58.9% (51.1%-66.4%) | 60.3% (51.3%-70.4%) | 0.557 (0.458-0.640) | 0 of 418 | - | 58.9% | 1 |

## Gap: random split by photo minus split by patient (same seed)

- seed 42: accuracy 72.3% vs 64.9% (**+7.4 points**), balanced accuracy 75.0% vs 58.1% (+16.9 points), macro F1 0.733 vs 0.586
- seed 43: accuracy 76.0% vs 72.2% (**+3.8 points**), balanced accuracy 74.3% vs 72.9% (+1.4 points), macro F1 0.716 vs 0.623
- seed 44: accuracy 73.4% vs 58.9% (**+14.5 points**), balanced accuracy 73.0% vs 60.3% (+12.7 points), macro F1 0.705 vs 0.557
- mean over 3 seed(s): +8.6 points accuracy (range +3.8 to +14.5), +0.129 macro F1, +10.3 points balanced accuracy
- The two splits have different test sets (whole patients cannot meet the category quotas exactly), so accuracy and macro F1 also move with the class mix; balanced accuracy (mean recall per class) does not.

Mean accuracy: random by photo 73.9 ± 1.9%, by patient 65.3 ± 6.7%.
