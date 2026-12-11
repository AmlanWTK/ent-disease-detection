# Cancer detection and calibration on the honest MOD test photographs

Cancer = MC + OC (7-class models) or the merged cancer class (6-class models). 95% intervals: bootstrap over test photographs (2,000 resamples). Temperature fitted on out-of-fold predictions only, then applied once.

| Model | Test photos (cancer) | Cancer AUROC (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | ECE | ECE after scaling (T) | Brier | Brier after scaling |
|---|---|---|---|---|---|---|---|---|
| mouth_mod_v9c_dinov2_base_x10 | 62 (19) | 0.919 (0.84-0.98) | 79% (60-95) | 84% (72-94) | 0.113 | 0.119 (T = 0.74) | 0.370 | 0.357 |
