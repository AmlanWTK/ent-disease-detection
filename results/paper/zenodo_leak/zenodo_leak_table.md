# Patient leakage on a second dataset: Sri Lankan oral photos (Zenodo 10664056)

3000 photos of 714 patients, 4 categories (Healthy / Benign / OPMD / OCA), 70/15/15 split stratified by category. Same recipe for every run: DINOv2-base, AdamW, lr 3e-4 / 3e-5, up to 30 epochs, early stop on val macro F1, 224 px, no TTA. Seed = split seed = training seed.
95% intervals: bootstrap over test PATIENTS (all photos of a patient drawn together) for both splits.
"Near copy" = a flip/rotation-invariant dHash within 6 bits of a training photo.

| Split | Seed | Train / val / test photos | Test patients | Accuracy (95% CI) | Macro F1 (95% CI) | Test photos whose patient is in training | Accuracy on those | Accuracy on the rest | Near copies in training |
|---|---|---|---|---|---|---|---|---|---|
| Random split by photo (patients on both sides) | 42 | 2100 / 449 / 451 | 291 | 72.3% (66.7%-77.9%) | 0.733 (0.669-0.790) | 408 of 451 | 73.3% | 62.8% | 10 |
| Random split by photo (patients on both sides) | 43 | 2100 / 449 / 451 | 287 | 76.0% (71.3%-80.3%) | 0.716 (0.647-0.771) | 418 of 451 | 76.6% | 69.7% | 12 |
| Random split by photo (patients on both sides) | 44 | 2100 / 449 / 451 | 290 | 73.4% (68.5%-77.6%) | 0.705 (0.634-0.757) | 418 of 451 | 75.1% | 51.5% | 11 |
| Split by patient (each patient on one side) | 42 | 2140 / 436 / 424 | 98 | 64.9% (58.8%-70.5%) | 0.586 (0.505-0.644) | 0 of 424 | - | 64.9% | 1 |
| Split by patient (each patient on one side) | 43 | 1929 / 402 / 669 | 98 | 72.2% (65.2%-76.4%) | 0.623 (0.546-0.677) | 0 of 669 | - | 72.2% | 4 |
| Split by patient (each patient on one side) | 44 | 2137 / 445 / 418 | 98 | 58.9% (51.1%-66.4%) | 0.557 (0.458-0.640) | 0 of 418 | - | 58.9% | 1 |

## Gap: random split by photo minus split by patient (same seed)

- seed 42: accuracy 72.3% vs 64.9% (**+7.4 points**), macro F1 0.733 vs 0.586
- seed 43: accuracy 76.0% vs 72.2% (**+3.8 points**), macro F1 0.716 vs 0.623
- seed 44: accuracy 73.4% vs 58.9% (**+14.5 points**), macro F1 0.705 vs 0.557
- mean over 3 seed(s): +8.6 points accuracy (range +3.8 to +14.5), +0.129 macro F1

Mean accuracy: random by photo 73.9 ± 1.9%, by patient 65.3 ± 6.7%.
