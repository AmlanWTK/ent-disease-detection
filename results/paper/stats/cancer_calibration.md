# Cancer detection and calibration on the honest MOD test photographs

Cancer = MC + OC (7-class models) or the merged cancer class (6-class models). 95% intervals: bootstrap over test photographs (2,000 resamples). Temperature fitted on out-of-fold predictions only, then applied once.

| Model | Test photos (cancer) | Cancer AUROC (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | ECE | ECE after scaling (T) | Brier | Brier after scaling |
|---|---|---|---|---|---|---|---|---|
| mouth_mod_v1 | 74 (20) | 0.831 (0.71-0.93) | 35% (14-57) | 98% (94-100) | 0.106 | - (no OOF) | 0.558 | - |
| mouth_mod_v2_cancer_merged | 74 (20) | 0.938 (0.87-0.98) | 65% (43-86) | 98% (94-100) | 0.111 | - (no OOF) | 0.434 | - |
| mouth_mod_v3_ensemble | 74 (20) | 0.934 (0.87-0.98) | 75% (54-93) | 89% (80-96) | 0.128 | 0.140 (T = 0.76) | 0.394 | 0.383 |
| mouth_mod_v4_ensemble | 74 (20) | 0.943 (0.88-0.99) | 55% (33-76) | 98% (94-100) | 0.127 | 0.155 (T = 0.95) | 0.397 | 0.394 |
| mouth_mod_v5_dinov2 | 74 (20) | 0.923 (0.85-0.98) | 75% (54-93) | 89% (80-96) | 0.109 | 0.095 (T = 0.89) | 0.346 | 0.339 |
| mouth_mod_v6_external | 74 (20) | 0.920 (0.85-0.97) | 80% (61-95) | 87% (78-96) | 0.127 | 0.112 (T = 0.91) | 0.394 | 0.386 |
| mouth_mod_v7_dinov2_base | 74 (20) | 0.933 (0.86-0.98) | 80% (61-95) | 89% (80-96) | 0.152 | 0.113 (T = 0.84) | 0.313 | 0.297 |
| mouth_mod_v8_dinov2_base_336 | 74 (20) | 0.925 (0.85-0.98) | 80% (61-95) | 87% (78-95) | 0.121 | 0.070 (T = 0.88) | 0.299 | 0.290 |
| mouth_mod_v9_dinov2_base_x10 | 74 (20) | 0.936 (0.87-0.98) | 75% (54-93) | 87% (78-95) | 0.170 | 0.135 (T = 0.72) | 0.302 | 0.280 |
| honest_6cls | 74 (20) | 0.901 (0.81-0.97) | 80% (61-95) | 89% (80-96) | 0.105 | - (no OOF) | 0.358 | - |
| honest_7cls | 74 (20) | 0.930 (0.86-0.98) | 75% (54-93) | 93% (85-98) | 0.076 | - (no OOF) | 0.395 | - |
