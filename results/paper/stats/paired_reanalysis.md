# Paired reanalysis of the main comparisons

10000 resamples. Produced by scripts/paired_reanalysis.py from saved predictions only.

## 1. MOD leak gap per network (split v1c sweep; released test folder minus the same files regrouped by v1c)

Each image's correctness is averaged over seeds 42-44. Paired: one draw of photograph groups (union of both test sets) scores both sets. Null-centred p = share of resampled gaps at least as far from the estimate as the estimate is from zero; Holm over the four networks.

| Network | Gap (points) | Paired 95% CI | Independent 95% CI (earlier method) | p, null-centred (Holm) | Test images (released / regrouped) | Photo groups (released / regrouped / union) |
|---|---|---|---|---|---|---|
| DINOv2-base | +36.9 | +26.1 to +48.0 | +26.4 to +47.7 | < 0.0001 (< 0.0001) | 1028 / 623 | 452 / 61 / 455 |
| ViT-B/16 | +40.4 | +29.7 to +51.1 | +29.9 to +51.3 | < 0.0001 (< 0.0001) | 1028 / 623 | 452 / 61 / 455 |
| ResNet-50 | +47.9 | +37.4 to +58.3 | +37.6 to +58.3 | < 0.0001 (< 0.0001) | 1028 / 623 | 452 / 61 / 455 |
| InceptionResNetV2 | +42.6 | +33.5 to +51.8 | +33.8 to +52.0 | < 0.0001 (< 0.0001) | 1028 / 623 | 452 / 61 / 455 |

## 2. External cancer-vs-rest AUROC, paired comparisons (Sri Lankan photographs)

Paired bootstrap over merged patient groups (both models on each resample); null-centred bootstrap p; permutation p (the two models' within-model score ranks swapped for all photographs of a random half of the patient groups; Venkatraman and Begg 1996). Holm over the 8 comparisons. 'Reported' = the paper's earlier values (uncentred tail-area p).

| View | Comparison | Difference | Paired 95% CI | p, null-centred (Holm) | p, permutation (Holm) | Reported: CI; p (Holm) | Photos / patient groups / cancer photos |
|---|---|---|---|---|---|---|---|
| whole | released folders vs the same files regrouped by split v1 | -0.025 | -0.065 to +0.014 | 0.2067 (0.4134) | 0.2157 (0.4314) | -0.066 to +0.014; 0.199 (0.398) | 2986 / 651 / 129 |
| whole | released folders vs group split v1 | -0.066 | -0.106 to -0.025 | 0.0015 (0.0075) | 0.0034 (0.0170) | -0.106 to -0.027; 0.002 (0.008) | 2986 / 651 / 129 |
| whole | random split of augmented images vs group split v1 | -0.049 | -0.100 to -0.008 | 0.0370 (0.1110) | 0.0269 (0.0807) | -0.097 to -0.007; 0.021 (0.063) | 2986 / 651 / 129 |
| whole | v9 vs released folders | +0.069 | +0.035 to +0.106 | 0.0006 (0.0036) | 0.0002 (0.0014) | +0.036 to +0.106; 0.000 (0.000) | 2986 / 651 / 129 |
| crop | released folders vs the same files regrouped by split v1 | -0.058 | -0.090 to -0.029 | 0.0001 (0.0008) | 0.0003 (0.0018) | -0.092 to -0.028; 0.000 (0.000) | 2986 / 651 / 129 |
| crop | released folders vs group split v1 | -0.049 | -0.083 to -0.016 | 0.0047 (0.0188) | 0.0073 (0.0292) | -0.083 to -0.018; 0.001 (0.005) | 2986 / 651 / 129 |
| crop | random split of augmented images vs group split v1 | -0.003 | -0.046 to +0.037 | 0.8960 (0.8960) | 0.8966 (0.8966) | -0.046 to +0.036; 0.923 (0.923) | 2986 / 651 / 129 |
| crop | v9 vs released folders | +0.077 | +0.045 to +0.112 | 0.0001 (0.0008) | 0.0001 (0.0008) | +0.046 to +0.112; 0.000 (0.000) | 2986 / 651 / 129 |
