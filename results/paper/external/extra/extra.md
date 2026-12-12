# External test: extra analyses (S6e-S6h)

2986 photographs, 714 patients: Healthy 722, Benign 748, OPMD 1387, OCA 129. Cancer = OCA (prevalence 4.3%). Decision rule: each model's own (argmax), not tuned. 95% intervals: 2000 bootstrap resamples over patients.

## S6e. Cancer versus everything else: more measures

| Model | View | AUROC | AUPRC | Sensitivity | Specificity | PPV | NPV |
|---|---|---|---|---|---|---|---|
| v9 (development model, 10-model ensemble) | whole | 0.856 (0.81–0.90) | 0.253 (0.17–0.34) | 80.6% (73–89) | 72.8% (70–75) | 11.8% (8–16) | 98.8% (98–99) |
| v9 (development model, 10-model ensemble) | crop | 0.845 (0.81–0.89) | 0.205 (0.14–0.28) | 77.5% (69–87) | 74.6% (72–77) | 12.1% (8–16) | 98.7% (98–99) |
| v7 (DINOv2-base, 5-model ensemble) | whole | 0.861 (0.82–0.90) | 0.273 (0.18–0.37) | 80.6% (72–89) | 72.3% (70–75) | 11.6% (8–16) | 98.8% (98–99) |
| v7 (DINOv2-base, 5-model ensemble) | crop | 0.847 (0.80–0.89) | 0.252 (0.17–0.34) | 76.0% (67–85) | 75.1% (73–78) | 12.1% (8–16) | 98.6% (98–99) |
| Leak exp.: our group split | whole | 0.853 (0.82–0.89) | 0.236 (0.15–0.34) | 71.3% (63–79) | 80.5% (78–82) | 14.2% (9–19) | 98.4% (98–99) |
| Leak exp.: our group split | crop | 0.817 (0.77–0.86) | 0.171 (0.11–0.24) | 56.6% (45–67) | 83.1% (81–85) | 13.1% (8–18) | 97.7% (97–99) |
| Leak exp.: released MOD regrouped by photo | whole | 0.812 (0.78–0.85) | 0.157 (0.10–0.22) | 82.2% (75–89) | 64.9% (62–67) | 9.5% (7–13) | 98.8% (98–99) |
| Leak exp.: released MOD regrouped by photo | crop | 0.825 (0.78–0.87) | 0.181 (0.13–0.25) | 82.2% (75–90) | 68.6% (66–71) | 10.6% (7–14) | 98.8% (98–100) |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | 0.787 (0.73–0.84) | 0.162 (0.11–0.23) | 76.7% (67–86) | 67.8% (66–70) | 9.7% (6–13) | 98.5% (98–99) |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | 0.767 (0.72–0.82) | 0.127 (0.08–0.19) | 61.2% (49–73) | 73.4% (71–76) | 9.4% (6–13) | 97.7% (96–99) |
| Leak exp.: augmented MOD random split (99.9%) | whole | 0.804 (0.75–0.85) | 0.183 (0.12–0.26) | 62.8% (53–73) | 79.5% (78–81) | 12.2% (8–17) | 97.9% (97–99) |
| Leak exp.: augmented MOD random split (99.9%) | crop | 0.814 (0.76–0.87) | 0.167 (0.10–0.25) | 69.8% (60–81) | 80.3% (79–82) | 13.8% (9–19) | 98.3% (97–99) |

## S6f. Calibration of p(cancer)

| Model | View | Mean predicted | Observed | ECE (10 bins) | Brier | Calibration slope |
|---|---|---|---|---|---|---|
| v9 (development model, 10-model ensemble) | whole | 26.7% | 4.3% | 0.223 | 0.102 | 1.55 |
| v9 (development model, 10-model ensemble) | crop | 25.2% | 4.3% | 0.209 | 0.097 | 1.35 |
| v7 (DINOv2-base, 5-model ensemble) | whole | 29.0% | 4.3% | 0.247 | 0.109 | 1.86 |
| v7 (DINOv2-base, 5-model ensemble) | crop | 27.3% | 4.3% | 0.230 | 0.102 | 1.59 |
| Leak exp.: our group split | whole | 22.3% | 4.3% | 0.179 | 0.093 | 0.98 |
| Leak exp.: our group split | crop | 20.0% | 4.3% | 0.157 | 0.088 | 0.76 |
| Leak exp.: released MOD regrouped by photo | whole | 29.2% | 4.3% | 0.249 | 0.143 | 0.82 |
| Leak exp.: released MOD regrouped by photo | crop | 27.1% | 4.3% | 0.228 | 0.132 | 0.84 |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | 27.5% | 4.3% | 0.232 | 0.132 | 0.75 |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | 23.8% | 4.3% | 0.194 | 0.114 | 0.64 |
| Leak exp.: augmented MOD random split (99.9%) | whole | 19.7% | 4.3% | 0.154 | 0.096 | 0.67 |
| Leak exp.: augmented MOD random split (99.9%) | crop | 19.4% | 4.3% | 0.151 | 0.094 | 0.68 |

## S6g. By category: share called cancer, and AUROC of cancer against each category alone

| Model | View | Called cancer: healthy | benign | OPMD | cancer (sensitivity) | AUROC vs healthy | vs benign | vs OPMD |
|---|---|---|---|---|---|---|---|---|
| v9 (development model, 10-model ensemble) | whole | 11.4% | 29.5% | 34.2% | 80.6% | 0.926 | 0.843 | 0.827 |
| v9 (development model, 10-model ensemble) | crop | 11.4% | 24.6% | 33.2% | 77.5% | 0.912 | 0.856 | 0.803 |
| v7 (DINOv2-base, 5-model ensemble) | whole | 11.1% | 30.9% | 34.6% | 80.6% | 0.935 | 0.850 | 0.828 |
| v7 (DINOv2-base, 5-model ensemble) | crop | 11.1% | 24.7% | 32.1% | 76.0% | 0.912 | 0.855 | 0.808 |
| Leak exp.: our group split | whole | 8.2% | 22.5% | 23.9% | 71.3% | 0.922 | 0.832 | 0.828 |
| Leak exp.: our group split | crop | 8.2% | 15.1% | 22.4% | 56.6% | 0.880 | 0.831 | 0.777 |
| Leak exp.: released MOD regrouped by photo | whole | 19.5% | 37.8% | 41.8% | 82.2% | 0.891 | 0.812 | 0.771 |
| Leak exp.: released MOD regrouped by photo | crop | 19.5% | 25.7% | 40.6% | 82.2% | 0.885 | 0.851 | 0.781 |
| Leak exp.: released MOD folders (as published, 99.6%) | whole | 20.4% | 34.4% | 37.1% | 76.7% | 0.856 | 0.776 | 0.758 |
| Leak exp.: released MOD folders (as published, 99.6%) | crop | 20.4% | 21.9% | 32.4% | 61.2% | 0.813 | 0.798 | 0.728 |
| Leak exp.: augmented MOD random split (99.9%) | whole | 11.9% | 24.1% | 23.0% | 62.8% | 0.857 | 0.781 | 0.788 |
| Leak exp.: augmented MOD random split (99.9%) | crop | 11.9% | 21.0% | 23.1% | 69.8% | 0.865 | 0.805 | 0.793 |

Confusion matrices (category x predicted MOD class) are in extra.json.

## S6h. Is the leak penalty robust? Paired differences, first minus second model

| Comparison | View | Subset | Photos (cancer) | Measure | Difference (95% CI) | Resamples with first lower |
|---|---|---|---|---|---|---|
| same released files: its folders (leaky) vs regrouped by photo | whole | all photos | 2986 (129) | AUROC | -0.025 (-0.065 to +0.014) | 89.2% |
| same released files: its folders (leaky) vs regrouped by photo | whole | all photos | 2986 (129) | AUPRC | +0.006 (-0.042 to +0.058) | 40.5% |
| same released files: its folders (leaky) vs regrouped by photo | whole | without healthy photos | 2264 (129) | AUROC | -0.021 (-0.065 to +0.021) | 84.5% |
| same released files: its folders (leaky) vs regrouped by photo | whole | cancer vs OPMD | 1516 (129) | AUROC | -0.014 (-0.059 to +0.031) | 71.7% |
| same released files: its folders (leaky) vs regrouped by photo | whole | cancer vs benign | 877 (129) | AUROC | -0.036 (-0.078 to +0.006) | 95.0% |
| same released files: its folders (leaky) vs regrouped by photo | whole | cancer vs healthy | 851 (129) | AUROC | -0.034 (-0.067 to -0.004) | 99.0% |
| same released files: its folders (leaky) vs regrouped by photo | crop | all photos | 2986 (129) | AUROC | -0.058 (-0.089 to -0.031) | 100.0% |
| same released files: its folders (leaky) vs regrouped by photo | crop | all photos | 2986 (129) | AUPRC | -0.054 (-0.107 to -0.003) | 97.9% |
| same released files: its folders (leaky) vs regrouped by photo | crop | without healthy photos | 2264 (129) | AUROC | -0.053 (-0.086 to -0.023) | 100.0% |
| same released files: its folders (leaky) vs regrouped by photo | crop | cancer vs OPMD | 1516 (129) | AUROC | -0.053 (-0.089 to -0.020) | 99.9% |
| same released files: its folders (leaky) vs regrouped by photo | crop | cancer vs benign | 877 (129) | AUROC | -0.053 (-0.084 to -0.024) | 100.0% |
| same released files: its folders (leaky) vs regrouped by photo | crop | cancer vs healthy | 851 (129) | AUROC | -0.072 (-0.100 to -0.046) | 100.0% |
| released folders (leaky) vs our group split | whole | all photos | 2986 (129) | AUROC | -0.066 (-0.105 to -0.027) | 100.0% |
| released folders (leaky) vs our group split | whole | all photos | 2986 (129) | AUPRC | -0.073 (-0.157 to -0.002) | 98.0% |
| released folders (leaky) vs our group split | whole | without healthy photos | 2264 (129) | AUROC | -0.066 (-0.108 to -0.023) | 100.0% |
| released folders (leaky) vs our group split | whole | cancer vs OPMD | 1516 (129) | AUROC | -0.071 (-0.113 to -0.028) | 100.0% |
| released folders (leaky) vs our group split | whole | cancer vs benign | 877 (129) | AUROC | -0.056 (-0.100 to -0.014) | 99.7% |
| released folders (leaky) vs our group split | whole | cancer vs healthy | 851 (129) | AUROC | -0.065 (-0.103 to -0.031) | 100.0% |
| released folders (leaky) vs our group split | crop | all photos | 2986 (129) | AUROC | -0.049 (-0.083 to -0.018) | 99.9% |
| released folders (leaky) vs our group split | crop | all photos | 2986 (129) | AUPRC | -0.044 (-0.088 to -0.006) | 98.9% |
| released folders (leaky) vs our group split | crop | without healthy photos | 2264 (129) | AUROC | -0.043 (-0.078 to -0.011) | 99.4% |
| released folders (leaky) vs our group split | crop | cancer vs OPMD | 1516 (129) | AUROC | -0.049 (-0.086 to -0.014) | 99.7% |
| released folders (leaky) vs our group split | crop | cancer vs benign | 877 (129) | AUROC | -0.033 (-0.068 to +0.001) | 97.0% |
| released folders (leaky) vs our group split | crop | cancer vs healthy | 851 (129) | AUROC | -0.068 (-0.104 to -0.033) | 100.0% |
| augmented MOD random split (leaky) vs our group split | whole | all photos | 2986 (129) | AUROC | -0.049 (-0.099 to -0.008) | 99.2% |
| augmented MOD random split (leaky) vs our group split | whole | all photos | 2986 (129) | AUPRC | -0.053 (-0.148 to +0.031) | 89.6% |
| augmented MOD random split (leaky) vs our group split | whole | without healthy photos | 2264 (129) | AUROC | -0.044 (-0.097 to -0.000) | 97.6% |
| augmented MOD random split (leaky) vs our group split | whole | cancer vs OPMD | 1516 (129) | AUROC | -0.040 (-0.092 to +0.005) | 95.7% |
| augmented MOD random split (leaky) vs our group split | whole | cancer vs benign | 877 (129) | AUROC | -0.051 (-0.106 to -0.005) | 98.8% |
| augmented MOD random split (leaky) vs our group split | whole | cancer vs healthy | 851 (129) | AUROC | -0.065 (-0.111 to -0.028) | 100.0% |
| augmented MOD random split (leaky) vs our group split | crop | all photos | 2986 (129) | AUROC | -0.003 (-0.045 to +0.037) | 55.1% |
| augmented MOD random split (leaky) vs our group split | crop | all photos | 2986 (129) | AUPRC | -0.003 (-0.068 to +0.059) | 57.9% |
| augmented MOD random split (leaky) vs our group split | crop | without healthy photos | 2264 (129) | AUROC | +0.002 (-0.044 to +0.043) | 46.7% |
| augmented MOD random split (leaky) vs our group split | crop | cancer vs OPMD | 1516 (129) | AUROC | +0.017 (-0.030 to +0.061) | 24.0% |
| augmented MOD random split (leaky) vs our group split | crop | cancer vs benign | 877 (129) | AUROC | -0.026 (-0.075 to +0.020) | 85.5% |
| augmented MOD random split (leaky) vs our group split | crop | cancer vs healthy | 851 (129) | AUROC | -0.015 (-0.055 to +0.023) | 77.8% |
| v9 vs released folders (leaky) | whole | all photos | 2986 (129) | AUROC | +0.069 (+0.035 to +0.105) | 0.0% |
| v9 vs released folders (leaky) | whole | all photos | 2986 (129) | AUPRC | +0.090 (+0.029 to +0.152) | 0.1% |
| v9 vs released folders (leaky) | whole | without healthy photos | 2264 (129) | AUROC | +0.068 (+0.033 to +0.108) | 0.0% |
| v9 vs released folders (leaky) | whole | cancer vs OPMD | 1516 (129) | AUROC | +0.069 (+0.033 to +0.109) | 0.0% |
| v9 vs released folders (leaky) | whole | cancer vs benign | 877 (129) | AUROC | +0.067 (+0.030 to +0.109) | 0.0% |
| v9 vs released folders (leaky) | whole | cancer vs healthy | 851 (129) | AUROC | +0.069 (+0.038 to +0.103) | 0.0% |
| v9 vs released folders (leaky) | crop | all photos | 2986 (129) | AUROC | +0.077 (+0.046 to +0.112) | 0.0% |
| v9 vs released folders (leaky) | crop | all photos | 2986 (129) | AUPRC | +0.078 (+0.031 to +0.134) | 0.1% |
| v9 vs released folders (leaky) | crop | without healthy photos | 2264 (129) | AUROC | +0.070 (+0.038 to +0.105) | 0.0% |
| v9 vs released folders (leaky) | crop | cancer vs OPMD | 1516 (129) | AUROC | +0.076 (+0.040 to +0.114) | 0.0% |
| v9 vs released folders (leaky) | crop | cancer vs benign | 877 (129) | AUROC | +0.059 (+0.027 to +0.094) | 0.0% |
| v9 vs released folders (leaky) | crop | cancer vs healthy | 851 (129) | AUROC | +0.100 (+0.065 to +0.138) | 0.0% |
