# External results without overlapping Sri Lankan patients

No externally tested model was trained on PANGIL; these checks show the results do not depend on the patients it shares with the Sri Lankan set.

## Without the 4 patients whose photos reached v6

Removed the patients of the 7 Sri Lankan photos whose Roboflow re-uploads were among v6's training rows (15 rows): N-232, N-235, N-277, R-79. Left: 2960 of 2986 photos, 710 of 714 patients, 129 of 129 cancer photos.

### Cancer-vs-rest AUROC (95% CI, bootstrap over patients)

| Model | View | All 714 patients | Without these patients |
|---|---|---|---|
| v9 (development model, 10-model ensemble) | whole | 0.856 (0.82-0.90) | 0.857 (0.82-0.90) |
| v7 (DINOv2-base, 5-model ensemble) | whole | 0.861 (0.82-0.90) | 0.862 (0.82-0.90) |
| Leak exp.: our group split | whole | 0.853 (0.82-0.89) | 0.853 (0.82-0.88) |
| Leak exp.: released MOD regrouped by photo | whole | 0.812 (0.78-0.85) | 0.814 (0.78-0.85) |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | 0.787 (0.74-0.84) | 0.788 (0.73-0.84) |
| Leak exp.: augmented MOD random split (99.9%) | whole | 0.804 (0.75-0.85) | 0.805 (0.75-0.85) |
| v9 (development model, 10-model ensemble) | crop | 0.845 (0.81-0.89) | 0.846 (0.81-0.88) |
| v7 (DINOv2-base, 5-model ensemble) | crop | 0.847 (0.81-0.89) | 0.848 (0.81-0.89) |
| Leak exp.: our group split | crop | 0.817 (0.77-0.86) | 0.818 (0.78-0.86) |
| Leak exp.: released MOD regrouped by photo | crop | 0.825 (0.78-0.88) | 0.827 (0.78-0.88) |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | 0.767 (0.72-0.82) | 0.768 (0.72-0.82) |
| Leak exp.: augmented MOD random split (99.9%) | crop | 0.814 (0.76-0.87) | 0.815 (0.76-0.87) |

### Paired comparisons (Holm over the same 8)

| View | Comparison | All: difference, Holm p | Without these patients: difference (95% CI), Holm p |
|---|---|---|---|
| whole | same released files: its folders (leaky) vs regrouped by photo | -0.025, 0.398 | -0.026 (-0.067 to +0.014), 0.334 |
| whole | released folders (leaky) vs our group split | -0.066, 0.008 | -0.066 (-0.107 to -0.024), 0.000 |
| whole | augmented MOD random split (leaky) vs our group split | -0.049, 0.063 | -0.049 (-0.099 to -0.006), 0.048 |
| whole | v9 vs released folders (leaky) | +0.069, 0.000 | +0.070 (+0.036 to +0.109), 0.000 |
| crop | same released files: its folders (leaky) vs regrouped by photo | -0.058, 0.000 | -0.059 (-0.090 to -0.031), 0.000 |
| crop | released folders (leaky) vs our group split | -0.049, 0.005 | -0.050 (-0.083 to -0.017), 0.008 |
| crop | augmented MOD random split (leaky) vs our group split | -0.003, 0.923 | -0.003 (-0.049 to +0.037), 0.905 |
| crop | v9 vs released folders (leaky) | +0.077, 0.000 | +0.079 (+0.047 to +0.112), 0.000 |

Largest AUROC change: 0.002. Every comparison on the same side of p = 0.05: False.

## Without the 53 patients found in PANGIL

Removed every Sri Lankan patient with a photo found in the Roboflow PANGIL collection (71 matched photos; all photos of these patients removed). Left: 2759 of 2986 photos, 661 of 714 patients, 113 of 129 cancer photos.

### Cancer-vs-rest AUROC (95% CI, bootstrap over patients)

| Model | View | All 714 patients | Without these patients |
|---|---|---|---|
| v9 (development model, 10-model ensemble) | whole | 0.856 (0.82-0.90) | 0.869 (0.83-0.90) |
| v7 (DINOv2-base, 5-model ensemble) | whole | 0.861 (0.82-0.90) | 0.869 (0.83-0.91) |
| Leak exp.: our group split | whole | 0.853 (0.82-0.89) | 0.853 (0.82-0.89) |
| Leak exp.: released MOD regrouped by photo | whole | 0.812 (0.78-0.85) | 0.824 (0.79-0.86) |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | 0.787 (0.74-0.84) | 0.790 (0.73-0.84) |
| Leak exp.: augmented MOD random split (99.9%) | whole | 0.804 (0.75-0.85) | 0.812 (0.75-0.87) |
| v9 (development model, 10-model ensemble) | crop | 0.845 (0.81-0.89) | 0.853 (0.82-0.89) |
| v7 (DINOv2-base, 5-model ensemble) | crop | 0.847 (0.81-0.89) | 0.851 (0.81-0.90) |
| Leak exp.: our group split | crop | 0.817 (0.77-0.86) | 0.816 (0.77-0.87) |
| Leak exp.: released MOD regrouped by photo | crop | 0.825 (0.78-0.88) | 0.827 (0.78-0.88) |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | 0.767 (0.72-0.82) | 0.764 (0.70-0.82) |
| Leak exp.: augmented MOD random split (99.9%) | crop | 0.814 (0.76-0.87) | 0.814 (0.75-0.87) |

### Paired comparisons (Holm over the same 8)

| View | Comparison | All: difference, Holm p | Without these patients: difference (95% CI), Holm p |
|---|---|---|---|
| whole | same released files: its folders (leaky) vs regrouped by photo | -0.025, 0.398 | -0.034 (-0.073 to +0.002), 0.183 |
| whole | released folders (leaky) vs our group split | -0.066, 0.008 | -0.063 (-0.110 to -0.020), 0.015 |
| whole | augmented MOD random split (leaky) vs our group split | -0.049, 0.063 | -0.041 (-0.098 to +0.002), 0.183 |
| whole | v9 vs released folders (leaky) | +0.069, 0.000 | +0.080 (+0.049 to +0.114), 0.000 |
| crop | same released files: its folders (leaky) vs regrouped by photo | -0.058, 0.000 | -0.063 (-0.096 to -0.035), 0.000 |
| crop | released folders (leaky) vs our group split | -0.049, 0.005 | -0.052 (-0.090 to -0.014), 0.020 |
| crop | augmented MOD random split (leaky) vs our group split | -0.003, 0.923 | -0.002 (-0.047 to +0.038), 0.973 |
| crop | v9 vs released folders (leaky) | +0.077, 0.000 | +0.089 (+0.055 to +0.124), 0.000 |

Largest AUROC change: 0.014. Every comparison on the same side of p = 0.05: True.

