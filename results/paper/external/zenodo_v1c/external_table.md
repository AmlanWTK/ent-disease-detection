# External test: Sri Lankan oral cavity photos (Piyarathne et al. 2024, Zenodo 10664056)

2986 photos of 714 patients after dropping 14 copies of MOD photos (0 listed images not found on disk). Mobile-phone photos of the whole mouth; MOD photos are close-ups, so a crop around the annotated lesions (15% margin) is also tested. 95% intervals: bootstrap over patients (1,000 resamples). Images are not redistributed (CC BY-NC-ND 4.0).

Photos per group: Other lesion (no MOD class) 1510, Normal mucosa 721, Oral lichen planus 362, Oral cancer (OCA) 129, Lichen planus or lichenoid reaction 129, Candidiasis (oral thrush) 88, Aphthous ulcer (canker sore) 47.

## 1. Cancer vs everything else

| Model | View | AUROC, all photos | AUROC, lesions only | Sensitivity | Specificity | Sens. / spec. with cancer boost |
|---|---|---|---|---|---|---|
| mouth_mod_v9c_dinov2_base_x10 | whole | 0.855 (0.82-0.90) | 0.830 (0.79-0.88) | 81.4% (74-89) | 69.7% (67-72) | - |
| mouth_mod_v9c_dinov2_base_x10 | crop | 0.857 (0.82-0.90) | 0.835 (0.79-0.88) | 81.4% (74-90) | 72.0% (70-74) | - |
| honest_v1c_6cls | whole | 0.832 (0.78-0.88) | 0.811 (0.75-0.87) | 91.5% (86-97) | 47.8% (45-50) | - |
| honest_v1c_6cls | crop | 0.831 (0.78-0.88) | 0.815 (0.77-0.87) | 89.9% (84-97) | 53.5% (51-56) | - |
| rel_v1c_6cls | whole | 0.830 (0.79-0.87) | 0.809 (0.76-0.85) | 89.1% (83-94) | 53.0% (50-55) | - |
| rel_v1c_6cls | crop | 0.836 (0.80-0.87) | 0.823 (0.79-0.86) | 90.7% (85-96) | 58.3% (56-61) | - |

## 2. The four diseases MOD also has

| Model | View | Accuracy (4 diseases) | Cancer | Lichen planus | Thrush | Canker sore |
|---|---|---|---|---|---|---|
| mouth_mod_v9c_dinov2_base_x10 | whole | 58.6% (53-64) | 81.4% (74-89) | 65.5% (59-71) | 22.7% (12-35) | 10.6% (0-23) |
| mouth_mod_v9c_dinov2_base_x10 | crop | 63.7% (58-69) | 81.4% (74-90) | 70.4% (64-77) | 20.5% (11-31) | 44.7% (30-63) |
| honest_v1c_6cls | whole | 41.2% (35-47) | 91.5% (86-97) | 34.0% (27-40) | 12.5% (6-21) | 12.8% (3-26) |
| honest_v1c_6cls | crop | 52.2% (46-58) | 89.9% (84-97) | 51.7% (43-59) | 9.1% (4-16) | 34.0% (18-57) |
| rel_v1c_6cls | whole | 43.6% (37-50) | 89.1% (83-94) | 40.3% (34-46) | 6.8% (2-12) | 12.8% (4-24) |
| rel_v1c_6cls | crop | 53.0% (47-59) | 90.7% (85-96) | 53.0% (47-59) | 1.1% (0-4) | 46.8% (29-72) |

Recall = share of that disease's photos the model calls that disease (top class among its own 6 classes, MC/OC counted as cancer).

## 3. Photos outside MOD's classes

| Model | View | Group | Photos | Most common predictions | Answered at the OOF 90% threshold |
|---|---|---|---|---|---|
| mouth_mod_v9c_dinov2_base_x10 | whole | Normal mucosa | 721 | OLP 50%, OT 26%, cancer 13% | 30.2% (tau 0.58; matched diseases: 39.8% answered, 75.5% correct) |
| mouth_mod_v9c_dinov2_base_x10 | whole | Other lesion (no MOD class) | 1510 | cancer 43%, OLP 34%, OT 12% | 20.9% (tau 0.58; matched diseases: 39.8% answered, 75.5% correct) |
| mouth_mod_v9c_dinov2_base_x10 | whole | Lichen planus or lichenoid reaction | 129 | OLP 63%, cancer 20%, OT 10% | 34.1% (tau 0.58; matched diseases: 39.8% answered, 75.5% correct) |
| mouth_mod_v9c_dinov2_base_x10 | crop | Normal mucosa | 721 | OLP 50%, OT 26%, cancer 13% | 30.1% (tau 0.58; matched diseases: 49.4% answered, 84.5% correct) |
| mouth_mod_v9c_dinov2_base_x10 | crop | Other lesion (no MOD class) | 1510 | cancer 40%, OLP 35%, OT 9% | 22.8% (tau 0.58; matched diseases: 49.4% answered, 84.5% correct) |
| mouth_mod_v9c_dinov2_base_x10 | crop | Lichen planus or lichenoid reaction | 129 | OLP 67%, cancer 19%, OT 6% | 40.3% (tau 0.58; matched diseases: 49.4% answered, 84.5% correct) |
| honest_v1c_6cls | whole | Normal mucosa | 721 | OLP 37%, cancer 37%, OT 19% | - |
| honest_v1c_6cls | whole | Other lesion (no MOD class) | 1510 | cancer 61%, OLP 19%, OT 9% | - |
| honest_v1c_6cls | whole | Lichen planus or lichenoid reaction | 129 | cancer 45%, OLP 43%, OT 9% | - |
| honest_v1c_6cls | crop | Normal mucosa | 721 | cancer 37%, OLP 37%, OT 19% | - |
| honest_v1c_6cls | crop | Other lesion (no MOD class) | 1510 | cancer 54%, OLP 25%, Gum 9% | - |
| honest_v1c_6cls | crop | Lichen planus or lichenoid reaction | 129 | OLP 50%, cancer 40%, OT 4% | - |
| rel_v1c_6cls | whole | Normal mucosa | 721 | cancer 36%, OLP 31%, Gum 17% | - |
| rel_v1c_6cls | whole | Other lesion (no MOD class) | 1510 | cancer 56%, Gum 17%, OLP 16% | - |
| rel_v1c_6cls | whole | Lichen planus or lichenoid reaction | 129 | OLP 44%, cancer 30%, Gum 13% | - |
| rel_v1c_6cls | crop | Normal mucosa | 721 | cancer 36%, OLP 31%, Gum 17% | - |
| rel_v1c_6cls | crop | Other lesion (no MOD class) | 1510 | cancer 48%, OLP 24%, Gum 14% | - |
| rel_v1c_6cls | crop | Lichen planus or lichenoid reaction | 129 | OLP 50%, cancer 36%, CaS 6% | - |

## Confusion on the four matched diseases (rows = truth, counts of predictions)

- mouth_mod_v9c_dinov2_base_x10 [whole]: cancer: cancer 105, OLP 16, OT 6, CaS 1, Gum 1; OLP: OLP 237, cancer 65, OT 45, Gum 13, CaS 1, CoS 1; OT: OLP 50, OT 20, cancer 18; CaS: cancer 17, OLP 14, Gum 6, CaS 5, OT 5
- mouth_mod_v9c_dinov2_base_x10 [crop]: cancer: cancer 105, OLP 16, CaS 5, OT 3; OLP: OLP 255, cancer 57, OT 31, Gum 12, CaS 4, CoS 3; OT: OLP 49, cancer 19, OT 18, CoS 2; CaS: CaS 21, OLP 12, cancer 9, Gum 2, OT 2, CoS 1
- honest_v1c_6cls [whole]: cancer: cancer 118, OLP 6, OT 4, CaS 1; OLP: cancer 175, OLP 123, OT 45, Gum 17, CaS 1, CoS 1; OT: cancer 50, OLP 27, OT 11; CaS: cancer 28, OLP 7, CaS 6, OT 4, Gum 2
- honest_v1c_6cls [crop]: cancer: cancer 116, OLP 8, CaS 3, OT 1, CoS 1; OLP: OLP 187, cancer 132, OT 26, Gum 14, CoS 3; OT: cancer 42, OLP 36, OT 8, CoS 2; CaS: CaS 16, cancer 15, OLP 11, Gum 3, CoS 2
- rel_v1c_6cls [whole]: cancer: cancer 115, OLP 6, Gum 4, OT 3, CaS 1; OLP: OLP 146, cancer 122, Gum 52, OT 38, CaS 4; OT: cancer 54, OLP 21, Gum 7, OT 6; CaS: cancer 28, Gum 7, CaS 6, OLP 4, OT 2
- rel_v1c_6cls [crop]: cancer: cancer 117, OLP 8, CaS 2, CoS 1, Gum 1; OLP: OLP 192, cancer 106, Gum 28, OT 24, CaS 7, CoS 5; OT: cancer 44, OLP 36, Gum 7, OT 1; CaS: CaS 22, cancer 10, OLP 8, Gum 4, OT 2, CoS 1
