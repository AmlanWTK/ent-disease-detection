# External test: Sri Lankan oral cavity photos (Piyarathne et al. 2024, Zenodo 10664056)

2986 photos of 714 patients after dropping 14 copies of MOD photos (0 listed images not found on disk). Mobile-phone photos of the whole mouth; MOD photos are close-ups, so a crop around the annotated lesions (15% margin) is also tested. 95% intervals: bootstrap over patients (1,000 resamples). Images are not redistributed (CC BY-NC-ND 4.0).

Photos per group: Other lesion (no MOD class) 1510, Normal mucosa 721, Oral lichen planus 362, Oral cancer (OCA) 129, Lichen planus or lichenoid reaction 129, Candidiasis (oral thrush) 88, Aphthous ulcer (canker sore) 47.

## 1. Cancer vs everything else

| Model | View | AUROC, all photos | AUROC, lesions only | Sensitivity | Specificity | Sens. / spec. with cancer boost |
|---|---|---|---|---|---|---|
| v9 (our best, 10-model ensemble) | whole | 0.856 (0.82-0.90) | 0.832 (0.79-0.88) | 80.6% (74-89) | 72.8% (70-75) | 87.6% / 62.7% |
| v9 (our best, 10-model ensemble) | crop | 0.845 (0.81-0.89) | 0.822 (0.78-0.87) | 77.5% (70-87) | 74.6% (72-77) | 86.0% / 66.1% |
| v7 (DINOv2-base, 5-model ensemble) | whole | 0.861 (0.82-0.90) | 0.836 (0.79-0.88) | 80.6% (72-89) | 72.3% (70-75) | 86.8% / 60.2% |
| v7 (DINOv2-base, 5-model ensemble) | crop | 0.847 (0.81-0.89) | 0.825 (0.78-0.88) | 76.0% (68-85) | 75.1% (73-78) | 85.3% / 62.7% |
| Leak exp.: our group split | whole | 0.853 (0.82-0.89) | 0.830 (0.79-0.87) | 71.3% (63-79) | 80.5% (79-82) | - |
| Leak exp.: our group split | crop | 0.817 (0.77-0.86) | 0.796 (0.75-0.84) | 56.6% (46-67) | 83.1% (81-85) | - |
| Leak exp.: released MOD regrouped by photo | whole | 0.812 (0.78-0.85) | 0.785 (0.75-0.83) | 82.2% (76-89) | 64.9% (62-67) | - |
| Leak exp.: released MOD regrouped by photo | crop | 0.825 (0.78-0.88) | 0.806 (0.76-0.86) | 82.2% (76-90) | 68.6% (66-71) | - |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | 0.787 (0.74-0.84) | 0.764 (0.71-0.82) | 76.7% (67-86) | 67.8% (66-70) | - |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | 0.767 (0.72-0.82) | 0.752 (0.70-0.81) | 61.2% (49-73) | 73.4% (71-76) | - |
| Leak exp.: augmented MOD random split (99.9%) | whole | 0.804 (0.75-0.85) | 0.786 (0.73-0.84) | 62.8% (52-72) | 79.5% (78-81) | - |
| Leak exp.: augmented MOD random split (99.9%) | crop | 0.814 (0.76-0.87) | 0.797 (0.74-0.86) | 69.8% (59-80) | 80.3% (79-82) | - |

## 2. The four diseases MOD also has

| Model | View | Accuracy (4 diseases) | Cancer | Lichen planus | Thrush | Canker sore |
|---|---|---|---|---|---|---|
| v9 (our best, 10-model ensemble) | whole | 59.9% (54-65) | 80.6% (74-89) | 69.9% (64-75) | 13.6% (7-23) | 12.8% (3-25) |
| v9 (our best, 10-model ensemble) | crop | 64.4% (59-70) | 77.5% (70-87) | 75.1% (69-81) | 9.1% (4-16) | 48.9% (34-66) |
| v7 (DINOv2-base, 5-model ensemble) | whole | 57.2% (51-63) | 80.6% (72-89) | 65.2% (59-71) | 14.8% (8-24) | 10.6% (2-22) |
| v7 (DINOv2-base, 5-model ensemble) | crop | 62.5% (57-68) | 76.0% (68-85) | 72.4% (66-78) | 13.6% (8-21) | 40.4% (25-62) |
| Leak exp.: our group split | whole | 58.8% (53-65) | 71.3% (63-79) | 74.6% (69-80) | 3.4% (0-7) | 6.4% (0-14) |
| Leak exp.: our group split | crop | 62.1% (56-69) | 56.6% (46-67) | 80.9% (76-86) | 3.4% (0-8) | 42.6% (24-70) |
| Leak exp.: released MOD regrouped by photo | whole | 49.8% (44-55) | 82.2% (76-89) | 50.6% (44-57) | 20.5% (11-31) | 10.6% (3-20) |
| Leak exp.: released MOD regrouped by photo | crop | 57.7% (52-63) | 82.2% (76-90) | 59.1% (53-66) | 20.5% (11-32) | 48.9% (34-71) |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | 51.1% (45-57) | 76.7% (67-86) | 54.1% (48-61) | 20.5% (12-31) | 14.9% (6-27) |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | 56.5% (51-62) | 61.2% (49-73) | 66.0% (60-72) | 23.9% (14-35) | 31.9% (16-54) |
| Leak exp.: augmented MOD random split (99.9%) | whole | 58.8% (53-64) | 62.8% (52-72) | 74.6% (69-80) | 10.2% (3-19) | 17.0% (7-29) |
| Leak exp.: augmented MOD random split (99.9%) | crop | 64.4% (58-70) | 69.8% (59-80) | 77.3% (72-82) | 13.6% (4-27) | 44.7% (24-74) |

Recall = share of that disease's photos the model calls that disease (top class among its own 6 classes, MC/OC counted as cancer).

## 3. Photos outside MOD's classes

| Model | View | Group | Photos | Most common predictions | Answered at the OOF 90% threshold |
|---|---|---|---|---|---|
| v9 (our best, 10-model ensemble) | whole | Normal mucosa | 721 | OLP 60%, OT 20%, cancer 11% | 49.7% (tau 0.52; matched diseases: 58.3% answered, 75.1% correct) |
| v9 (our best, 10-model ensemble) | whole | Other lesion (no MOD class) | 1510 | OLP 42%, cancer 39%, OT 8% | 37.2% (tau 0.52; matched diseases: 58.3% answered, 75.1% correct) |
| v9 (our best, 10-model ensemble) | whole | Lichen planus or lichenoid reaction | 129 | OLP 67%, cancer 18%, OT 8% | 52.7% (tau 0.52; matched diseases: 58.3% answered, 75.1% correct) |
| v9 (our best, 10-model ensemble) | crop | Normal mucosa | 721 | OLP 60%, OT 20%, cancer 11% | 49.5% (tau 0.52; matched diseases: 62.3% answered, 80.3% correct) |
| v9 (our best, 10-model ensemble) | crop | Other lesion (no MOD class) | 1510 | OLP 41%, cancer 36%, CaS 8% | 38.3% (tau 0.52; matched diseases: 62.3% answered, 80.3% correct) |
| v9 (our best, 10-model ensemble) | crop | Lichen planus or lichenoid reaction | 129 | OLP 71%, cancer 17%, OT 4% | 55.0% (tau 0.52; matched diseases: 62.3% answered, 80.3% correct) |
| v7 (DINOv2-base, 5-model ensemble) | whole | Normal mucosa | 721 | OLP 55%, OT 25%, cancer 11% | 8.2% (tau 0.73; matched diseases: 9.9% answered, 72.6% correct) |
| v7 (DINOv2-base, 5-model ensemble) | whole | Other lesion (no MOD class) | 1510 | cancer 40%, OLP 36%, Gum 12% | 2.8% (tau 0.73; matched diseases: 9.9% answered, 72.6% correct) |
| v7 (DINOv2-base, 5-model ensemble) | whole | Lichen planus or lichenoid reaction | 129 | OLP 64%, cancer 18%, OT 12% | 9.3% (tau 0.73; matched diseases: 9.9% answered, 72.6% correct) |
| v7 (DINOv2-base, 5-model ensemble) | crop | Normal mucosa | 721 | OLP 55%, OT 25%, cancer 11% | 8.0% (tau 0.73; matched diseases: 18.8% answered, 86.4% correct) |
| v7 (DINOv2-base, 5-model ensemble) | crop | Other lesion (no MOD class) | 1510 | OLP 37%, cancer 35%, Gum 12% | 4.6% (tau 0.73; matched diseases: 18.8% answered, 86.4% correct) |
| v7 (DINOv2-base, 5-model ensemble) | crop | Lichen planus or lichenoid reaction | 129 | OLP 71%, cancer 15%, OT 7% | 17.8% (tau 0.73; matched diseases: 18.8% answered, 86.4% correct) |
| Leak exp.: our group split | whole | Normal mucosa | 721 | OLP 69%, OT 14%, cancer 8% | - |
| Leak exp.: our group split | whole | Other lesion (no MOD class) | 1510 | OLP 54%, cancer 28%, Gum 9% | - |
| Leak exp.: our group split | whole | Lichen planus or lichenoid reaction | 129 | OLP 78%, cancer 8%, OT 6% | - |
| Leak exp.: our group split | crop | Normal mucosa | 721 | OLP 69%, OT 14%, cancer 8% | - |
| Leak exp.: our group split | crop | Other lesion (no MOD class) | 1510 | OLP 57%, cancer 24%, Gum 8% | - |
| Leak exp.: our group split | crop | Lichen planus or lichenoid reaction | 129 | OLP 83%, cancer 9%, CaS 3% | - |
| Leak exp.: released MOD regrouped by photo | whole | Normal mucosa | 721 | OLP 32%, OT 31%, cancer 20% | - |
| Leak exp.: released MOD regrouped by photo | whole | Other lesion (no MOD class) | 1510 | cancer 47%, OLP 19%, OT 17% | - |
| Leak exp.: released MOD regrouped by photo | whole | Lichen planus or lichenoid reaction | 129 | OLP 46%, OT 19%, cancer 18% | - |
| Leak exp.: released MOD regrouped by photo | crop | Normal mucosa | 721 | OLP 32%, OT 31%, cancer 20% | - |
| Leak exp.: released MOD regrouped by photo | crop | Other lesion (no MOD class) | 1510 | cancer 41%, OLP 25%, OT 12% | - |
| Leak exp.: released MOD regrouped by photo | crop | Lichen planus or lichenoid reaction | 129 | OLP 56%, cancer 22%, OT 12% | - |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | Normal mucosa | 721 | OLP 29%, OT 26%, Gum 24% | - |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | Other lesion (no MOD class) | 1510 | cancer 42%, OLP 23%, Gum 18% | - |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | Lichen planus or lichenoid reaction | 129 | OLP 36%, Gum 22%, cancer 21% | - |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | Normal mucosa | 721 | OLP 29%, OT 26%, Gum 24% | - |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | Other lesion (no MOD class) | 1510 | cancer 35%, OLP 29%, Gum 19% | - |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | Lichen planus or lichenoid reaction | 129 | OLP 57%, OT 22%, cancer 11% | - |
| Leak exp.: augmented MOD random split (99.9%) | whole | Normal mucosa | 721 | OLP 63%, OT 13%, cancer 12% | - |
| Leak exp.: augmented MOD random split (99.9%) | whole | Other lesion (no MOD class) | 1510 | OLP 50%, cancer 28%, Gum 14% | - |
| Leak exp.: augmented MOD random split (99.9%) | whole | Lichen planus or lichenoid reaction | 129 | OLP 71%, cancer 12%, Gum 7% | - |
| Leak exp.: augmented MOD random split (99.9%) | crop | Normal mucosa | 721 | OLP 63%, OT 13%, cancer 12% | - |
| Leak exp.: augmented MOD random split (99.9%) | crop | Other lesion (no MOD class) | 1510 | OLP 49%, cancer 26%, Gum 13% | - |
| Leak exp.: augmented MOD random split (99.9%) | crop | Lichen planus or lichenoid reaction | 129 | OLP 71%, cancer 17%, OT 4% | - |

## 4. Do models trained on leaky splits transfer worse? (paired, same photos)

Difference in cancer-vs-rest AUROC (first model minus second), 95% interval and two-sided p from 2,000 bootstrap resamples of patients; p Holm-corrected over the comparisons below.

| View | Comparison | AUROC difference (95% CI) | p | p (Holm) |
|---|---|---|---|---|
| whole | same released files: its folders (leaky) vs regrouped by photo | -0.025 (-0.066 to +0.014) | 0.199 | 0.398 |
| whole | released folders (leaky) vs our group split | -0.066 (-0.106 to -0.027) | 0.002 | 0.008 |
| whole | augmented MOD random split (leaky) vs our group split | -0.049 (-0.097 to -0.007) | 0.021 | 0.063 |
| whole | v9 vs released folders (leaky) | +0.069 (+0.036 to +0.106) | 0.000 | 0.000 |
| crop | same released files: its folders (leaky) vs regrouped by photo | -0.058 (-0.092 to -0.028) | 0.000 | 0.000 |
| crop | released folders (leaky) vs our group split | -0.049 (-0.083 to -0.018) | 0.001 | 0.005 |
| crop | augmented MOD random split (leaky) vs our group split | -0.003 (-0.046 to +0.036) | 0.923 | 0.923 |
| crop | v9 vs released folders (leaky) | +0.077 (+0.046 to +0.112) | 0.000 | 0.000 |

## Confusion on the four matched diseases (rows = truth, counts of predictions)

- v9 (our best, 10-model ensemble) [whole]: cancer: cancer 104, OLP 21, OT 4; OLP: OLP 253, cancer 51, OT 37, Gum 18, CaS 2, CoS 1; OT: OLP 64, OT 12, cancer 12; CaS: cancer 18, OLP 14, CaS 6, OT 5, Gum 4
- v9 (our best, 10-model ensemble) [crop]: cancer: cancer 100, OLP 23, CaS 3, OT 1, Gum 1, CoS 1; OLP: OLP 272, cancer 48, OT 19, Gum 14, CaS 6, CoS 3; OT: OLP 62, cancer 16, OT 8, CoS 2; CaS: CaS 23, OLP 12, cancer 8, Gum 2, OT 1, CoS 1
- v7 (DINOv2-base, 5-model ensemble) [whole]: cancer: cancer 104, OLP 17, OT 6, Gum 2; OLP: OLP 236, OT 53, cancer 52, Gum 20, CoS 1; OT: OLP 58, cancer 16, OT 13, Gum 1; CaS: cancer 17, OLP 14, Gum 6, CaS 5, OT 5
- v7 (DINOv2-base, 5-model ensemble) [crop]: cancer: cancer 98, OLP 25, OT 3, CaS 2, Gum 1; OLP: OLP 262, cancer 49, OT 31, Gum 16, CoS 3, CaS 1; OT: OLP 57, cancer 16, OT 12, Gum 2, CoS 1; CaS: CaS 19, OLP 12, cancer 10, Gum 4, OT 1, CoS 1
- Leak exp.: our group split [whole]: cancer: cancer 92, OLP 31, OT 3, Gum 2, CaS 1; OLP: OLP 270, cancer 40, OT 29, Gum 20, CaS 2, CoS 1; OT: OLP 71, cancer 12, OT 3, Gum 2; CaS: OLP 23, cancer 12, Gum 5, OT 4, CaS 3
- Leak exp.: our group split [crop]: cancer: cancer 73, OLP 50, CaS 4, Gum 1, OT 1; OLP: OLP 293, cancer 35, OT 15, Gum 12, CaS 4, CoS 3; OT: OLP 73, cancer 8, OT 3, CoS 2, CaS 1, Gum 1; CaS: OLP 20, CaS 20, cancer 4, Gum 2, CoS 1
- Leak exp.: released MOD regrouped by photo [whole]: cancer: cancer 106, OT 10, Gum 6, OLP 5, CaS 2; OLP: OLP 183, cancer 75, OT 66, Gum 32, CaS 6; OT: OLP 35, cancer 28, OT 18, Gum 7; CaS: cancer 21, OLP 8, OT 7, Gum 6, CaS 5
- Leak exp.: released MOD regrouped by photo [crop]: cancer: cancer 106, OT 8, OLP 7, CaS 6, Gum 2; OLP: OLP 214, cancer 73, OT 48, Gum 14, CaS 10, CoS 3; OT: OLP 36, cancer 24, OT 18, Gum 5, CaS 3, CoS 2; CaS: CaS 23, OLP 11, Gum 5, OT 4, cancer 3, CoS 1
- Leak exp.: released MOD folders (as published, 99.6%) [whole]: cancer: cancer 99, OLP 11, OT 11, Gum 8; OLP: OLP 196, cancer 63, OT 54, Gum 49; OT: OLP 34, cancer 29, OT 18, Gum 7; CaS: cancer 17, Gum 9, OT 8, CaS 7, OLP 6
- Leak exp.: released MOD folders (as published, 99.6%) [crop]: cancer: cancer 79, OLP 25, OT 13, Gum 11, CaS 1; OLP: OLP 239, OT 47, cancer 44, Gum 29, CoS 3; OT: OLP 36, cancer 23, OT 21, Gum 8; CaS: CaS 15, Gum 12, cancer 7, OLP 6, OT 6, CoS 1
- Leak exp.: augmented MOD random split (99.9%) [whole]: cancer: cancer 81, OLP 36, Gum 7, OT 5; OLP: OLP 270, cancer 34, OT 34, Gum 22, CoS 2; OT: OLP 60, cancer 14, OT 9, Gum 4, CaS 1; CaS: OLP 18, cancer 13, CaS 8, Gum 5, OT 3
- Leak exp.: augmented MOD random split (99.9%) [crop]: cancer: cancer 90, OLP 20, Gum 10, OT 6, CaS 3; OLP: OLP 280, cancer 40, OT 19, Gum 16, CoS 4, CaS 3; OT: OLP 56, cancer 15, OT 12, Gum 3, CoS 1, CaS 1; CaS: CaS 21, OLP 9, Gum 6, cancer 6, OT 4, CoS 1
