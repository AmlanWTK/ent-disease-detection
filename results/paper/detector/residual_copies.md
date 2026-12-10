# Residual copies in group split v1

501 original photographs. Candidates: pairs in different groups with DINOv2-small cosine >= 0.85 (best of 8 orientations): 3020. Verification: SIFT + RANSAC affine inliers (photo and mirror); null = 500 random pairs of different classes: median 3, max 8. Copy if inliers >= 15.

Verified copies: 50 pairs; test photographs (of 74) with a verified copy in training or validation: 10.

## The 24 eye-checked pairs

| Row | Eye | Test photo | Train/val photo | Inliers | Verified copy |
|---|---|---|---|---|---|
| 1 | A | Testing/CaS/_400.jpg | Training/CaS/_420.jpg | 76 | yes |
| 2 | C | Testing/OT/_404.jpg | Training/OLP/_451.jpg | 3 | no |
| 3 | C | Training/CaS/_458.jpg | Training/OT/_415.jpg | 3 | no |
| 4 | C | Training/CaS/_458.jpg | Training/OT/_414.jpg | 3 | no |
| 5 | A | Validation/OT/_406.jpg | Training/OT/_428.jpg | 149 | yes |
| 6 | C | Training/CaS/_455.jpg | Training/MC/_424.jpg | 0 | no |
| 7 | C | Training/MC/_443.jpg | Training/CoS/_456.jpg | 3 | no |
| 8 | C | Training/Gum/_416.jpg | Training/OT/_415.jpg | 3 | no |
| 9 | C | Training/MC/_443.jpg | Training/CoS/_418.jpg | 3 | no |
| 10 | C | Training/OT/_406.jpg | Training/MC/_441.jpg | 4 | no |
| 11 | C | Training/OLP/_407.jpg | Training/MC/_445.jpg | 0 | no |
| 12 | ? | Training/Gum/_413.jpg | Training/OT/_415.jpg | 3 | no |
| 13 | A | Validation/CoS/_400.jpg | Training/CoS/_457.jpg | 124 | yes |
| 14 | A | Testing/CaS/_400.jpg | Training/CaS/_420.jpg | 76 | yes |
| 15 | A | Training/CaS/_421.jpg | Training/CaS/_460.jpg | 26 | yes |
| 16 | A | Training/CaS/_421.jpg | Training/CaS/_450.jpg | 31 | yes |
| 17 | A | Testing/CaS/_403.jpg | Training/CaS/_448.jpg | 47 | yes |
| 18 | A | Testing/OC/_403.jpg | Training/OC/_422.jpg | 128 | yes |
| 19 | A | Training/CoS/_400.jpg | Training/CoS/_421.jpg | 18 | yes |
| 20 | C | Training/OLP/_458.jpg | Training/OLP/_457.jpg | 3 | no |
| 21 | A | Training/CaS/_428.jpg | Training/CaS/_410.jpg | 31 | yes |
| 22 | A | Training/Gum/_426.jpg | Training/Gum/_424.jpg | 5 | no |
| 23 | A | Testing/OT/_401.jpg | Training/OT/_407.jpg | 196 | yes |
| 24 | A | Training/CaS/_409.jpg | Testing/CaS/_406.jpg | 4 | no |

Agreement with the eye check on rows marked A or C: 21 of 23.

## Test photographs with a verified copy in training or validation

- Testing/CaS/_400.jpg
- Testing/CaS/_403.jpg
- Testing/OC/_403.jpg
- Testing/OT/_401.jpg
- Testing/OT/_404.jpg
- Training/CaS/_421.jpg
- Training/CaS/_428.jpg
- Training/CoS/_400.jpg
- Validation/CoS/_400.jpg
- Validation/OT/_406.jpg

## Effect on test accuracy (74 test photographs)

| Predictions | All 74 | With a copy (10) | Without (64) | Change |
|---|---|---|---|---|
| mouth_mod_v1 | 62.2% | 90.0% | 57.8% | -4.3 |
| mouth_mod_v2_cancer_merged | 73.0% | 100.0% | 68.8% | -4.2 |
| mouth_mod_v3_ensemble | 68.9% | 100.0% | 64.1% | -4.9 |
| mouth_mod_v4_ensemble | 70.3% | 100.0% | 65.6% | -4.6 |
| mouth_mod_v5_dinov2 | 78.4% | 100.0% | 75.0% | -3.4 |
| mouth_mod_v6_external | 74.3% | 80.0% | 73.4% | -0.9 |
| mouth_mod_v7_dinov2_base | 81.1% | 100.0% | 78.1% | -3.0 |
| mouth_mod_v8_dinov2_base_336 | 78.4% | 100.0% | 75.0% | -3.4 |
| mouth_mod_v9_dinov2_base_x10 | 79.7% | 100.0% | 76.6% | -3.2 |
| paper_leak_honest_6cls | 74.3% | 90.0% | 71.9% | -2.4 |
| paper_leak_honest_7cls | 74.3% | 100.0% | 70.3% | -4.0 |
| sweep_honest_dinov2_base_s42 | 74.3% | 100.0% | 70.3% | -4.0 |
| sweep_honest_dinov2_base_s43 | 63.5% | 100.0% | 57.8% | -5.7 |
| sweep_honest_dinov2_base_s44 | 67.6% | 100.0% | 62.5% | -5.1 |
| sweep_honest_inception_resnet_v2_s42 | 55.4% | 70.0% | 53.1% | -2.3 |
| sweep_honest_inception_resnet_v2_s43 | 55.4% | 70.0% | 53.1% | -2.3 |
| sweep_honest_inception_resnet_v2_s44 | 59.5% | 70.0% | 57.8% | -1.6 |
| sweep_honest_resnet50_s42 | 52.7% | 80.0% | 48.4% | -4.3 |
| sweep_honest_resnet50_s43 | 55.4% | 80.0% | 51.6% | -3.8 |
| sweep_honest_resnet50_s44 | 51.4% | 80.0% | 46.9% | -4.5 |
| sweep_honest_vit_b_16_s42 | 64.9% | 90.0% | 60.9% | -3.9 |
| sweep_honest_vit_b_16_s43 | 66.2% | 100.0% | 60.9% | -5.3 |
| sweep_honest_vit_b_16_s44 | 63.5% | 90.0% | 59.4% | -4.1 |

## Verified copies, all

| A | B | Splits | Classes | Cosine | Inliers |
|---|---|---|---|---|---|
| Testing/OT/_404.jpg | Training/OT/_436.jpg | test/train | OT/OT | 0.8914 | 369 |
| Training/OC/_414.jpg | Training/OC/_430.jpg | train/train | OC/OC | 0.9643 | 260 |
| Testing/OT/_401.jpg | Training/OT/_407.jpg | test/train | OT/OT | 0.9265 | 196 |
| Training/CaS/_408.jpg | Training/CaS/_444.jpg | train/train | CaS/CaS | 0.9529 | 191 |
| Training/OT/_407.jpg | Training/OT/_440.jpg | train/train | OT/OT | 0.9436 | 181 |
| Testing/MC/_408.jpg | Training/MC/_450.jpg | train/train | MC/MC | 0.9116 | 169 |
| Validation/OT/_406.jpg | Training/OT/_428.jpg | test/train | OT/OT | 0.8593 | 149 |
| Testing/MC/_408.jpg | Training/MC/_422.jpg | train/train | MC/MC | 0.9342 | 143 |
| Testing/CoS/_404.jpg | Training/CoS/_406.jpg | val/val | CoS/CoS | 0.9339 | 135 |
| Training/OT/_448.jpg | Validation/OT/_404.jpg | train/train | OT/OT | 0.9649 | 133 |
| Testing/OC/_403.jpg | Training/OC/_422.jpg | test/train | OC/OC | 0.9539 | 128 |
| Testing/MC/_405.jpg | Testing/MC/_408.jpg | train/train | MC/MC | 0.943 | 126 |
| Testing/OT/_401.jpg | Training/OT/_440.jpg | test/train | OT/OT | 0.8772 | 126 |
| Validation/CoS/_400.jpg | Training/CoS/_457.jpg | test/train | CoS/CoS | 0.9897 | 124 |
| Training/MC/_416.jpg | Training/MC/_430.jpg | train/train | MC/MC | 0.9749 | 121 |
| Training/MC/_416.jpg | Validation/MC/_400.jpg | train/train | MC/MC | 0.9733 | 119 |
| Training/MC/_463.jpg | Validation/MC/_400.jpg | train/train | MC/MC | 0.9486 | 89 |
| Training/MC/_458.jpg | Validation/MC/_400.jpg | train/train | MC/MC | 0.9433 | 88 |
| Training/MC/_422.jpg | Training/MC/_450.jpg | train/train | MC/MC | 0.9277 | 88 |
| Training/MC/_416.jpg | Training/MC/_463.jpg | train/train | MC/MC | 0.9363 | 78 |
| Training/MC/_430.jpg | Training/MC/_458.jpg | train/train | MC/MC | 0.9476 | 77 |
| Training/MC/_416.jpg | Training/MC/_458.jpg | train/train | MC/MC | 0.9361 | 77 |
| Testing/CaS/_400.jpg | Training/CaS/_420.jpg | test/train | CaS/CaS | 0.9745 | 76 |
| Training/MC/_430.jpg | Training/MC/_463.jpg | train/train | MC/MC | 0.9425 | 74 |
| Testing/MC/_405.jpg | Training/MC/_450.jpg | train/train | MC/MC | 0.9022 | 73 |
| Testing/CaS/_404.jpg | Training/CaS/_451.jpg | train/train | CaS/CaS | 0.9731 | 71 |
| Training/CaS/_415.jpg | Training/CaS/_451.jpg | train/train | CaS/CaS | 0.9574 | 71 |
| Training/OT/_405.jpg | Training/OT/_447.jpg | train/train | OT/OT | 0.9316 | 69 |
| Training/OT/_418.jpg | Training/OT/_423.jpg | train/val | OT/OT | 0.9108 | 69 |
| Training/CaS/_426.jpg | Validation/CaS/_404.jpg | train/val | CaS/CaS | 0.9724 | 57 |
| Training/CoS/_414.jpg | Training/CoS/_441.jpg | train/val | CoS/CoS | 0.9157 | 52 |
| Testing/Gum/_402.jpg | Training/Gum/_424.jpg | val/val | Gum/Gum | 0.897 | 49 |
| Training/CoS/_435.jpg | Training/CoS/_423.jpg | train/val | CoS/CoS | 0.9615 | 48 |
| Training/CoS/_445.jpg | Training/CoS/_449.jpg | train/train | CoS/CoS | 0.9837 | 47 |
| Testing/CaS/_403.jpg | Training/CaS/_448.jpg | test/train | CaS/CaS | 0.9653 | 47 |
| Training/CoS/_435.jpg | Training/CoS/_445.jpg | train/train | CoS/CoS | 0.9768 | 46 |
| Training/CoS/_449.jpg | Training/CoS/_423.jpg | train/val | CoS/CoS | 0.9542 | 45 |
| Training/CoS/_445.jpg | Training/CoS/_423.jpg | train/val | CoS/CoS | 0.9524 | 43 |
| Testing/CaS/_400.jpg | Training/CaS/_435.jpg | test/train | CaS/CaS | 0.8864 | 43 |
| Training/OC/_440.jpg | Validation/OC/_404.jpg | train/val | OC/OC | 0.8681 | 43 |
| Training/CaS/_420.jpg | Training/CaS/_435.jpg | train/train | CaS/CaS | 0.9139 | 41 |
| Training/CoS/_422.jpg | Training/CoS/_424.jpg | train/train | CoS/CoS | 0.9626 | 37 |
| Training/CaS/_421.jpg | Training/CaS/_450.jpg | test/train | CaS/CaS | 0.9665 | 31 |
| Training/CaS/_428.jpg | Training/CaS/_410.jpg | test/val | CaS/CaS | 0.9452 | 31 |
| Training/CoS/_440.jpg | Training/CoS/_442.jpg | train/train | CoS/CoS | 0.9681 | 30 |
| Training/CaS/_421.jpg | Training/CaS/_460.jpg | test/train | CaS/CaS | 0.9668 | 26 |
| Training/CoS/_409.jpg | Training/CoS/_412.jpg | train/val | CoS/CoS | 0.8694 | 24 |
| Training/CoS/_400.jpg | Training/CoS/_421.jpg | test/val | CoS/CoS | 0.9527 | 18 |
| Testing/CoS/_401.jpg | Training/CoS/_451.jpg | train/train | CoS/CoS | 0.9328 | 15 |
| Training/MC/_421.jpg | Training/MC/_449.jpg | train/train | MC/MC | 0.8832 | 15 |
