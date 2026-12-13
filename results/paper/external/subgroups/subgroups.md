# Sri Lankan photographs: cancer-vs-rest AUROC by sex and age band

Descriptive only, no tests. 95% intervals: 2000 bootstrap resamples over the subgroup's patients. Cells with fewer than 10 cancer patients are left blank. Sex as recorded in the dataset's Gender field (M/F).

| Subgroup | Patients | Photos | Cancer patients | Cancer photos |
| --- | --- | --- | --- | --- |
| all patients | 714 | 2986 | 61 | 129 |
| male | 420 | 1738 | 35 | 71 |
| female | 294 | 1248 | 26 | 58 |
| age < 40 | 213 | 916 | 1 | 1 |
| age 40-59 | 277 | 1210 | 31 | 49 |
| age >= 60 | 224 | 860 | 29 | 79 |

## AUROC, whole photographs

| Model | all patients | male | female | age < 40 | age 40-59 | age >= 60 |
| --- | --- | --- | --- | --- | --- | --- |
| v9 (development model, 10-model ensemble) | 0.856 (0.815-0.898) | 0.839 (0.771-0.908) | 0.890 (0.843-0.935) | - | 0.879 (0.806-0.933) | 0.798 (0.733-0.861) |
| v7 (DINOv2-base, 5-model ensemble) | 0.861 (0.817-0.905) | 0.843 (0.779-0.915) | 0.897 (0.842-0.944) | - | 0.884 (0.811-0.935) | 0.797 (0.726-0.867) |
| Leak exp.: our group split | 0.853 (0.821-0.886) | 0.841 (0.788-0.896) | 0.876 (0.834-0.915) | - | 0.844 (0.770-0.901) | 0.822 (0.776-0.871) |
| Leak exp.: released MOD regrouped by photo | 0.812 (0.776-0.851) | 0.800 (0.747-0.863) | 0.835 (0.777-0.884) | - | 0.833 (0.767-0.887) | 0.736 (0.677-0.790) |
| Leak exp.: released MOD folders (as published, 99.6%) | 0.787 (0.733-0.838) | 0.797 (0.725-0.871) | 0.792 (0.716-0.866) | - | 0.793 (0.698-0.869) | 0.752 (0.684-0.826) |
| Leak exp.: augmented MOD random split (99.9%) | 0.804 (0.751-0.854) | 0.792 (0.734-0.854) | 0.822 (0.725-0.897) | - | 0.832 (0.753-0.893) | 0.747 (0.667-0.820) |

## Paired AUROC difference (first minus second), whole photographs

| Pair | all patients | male | female | age < 40 | age 40-59 | age >= 60 |
| --- | --- | --- | --- | --- | --- | --- |
| same released files: its folders (leaky) vs regrouped by photo | -0.025 (-0.066 to +0.014) | -0.004 (-0.060 to +0.047) | -0.042 (-0.096 to +0.013) | - | -0.040 (-0.102 to +0.014) | +0.016 (-0.046 to +0.077) |
| released folders (leaky) vs our group split | -0.066 (-0.106 to -0.027) | -0.044 (-0.099 to +0.009) | -0.083 (-0.145 to -0.026) | - | -0.050 (-0.103 to -0.002) | -0.069 (-0.132 to -0.004) |
| augmented MOD random split (leaky) vs our group split | -0.049 (-0.097 to -0.007) | -0.049 (-0.100 to +0.002) | -0.054 (-0.149 to +0.007) | - | -0.012 (-0.046 to +0.025) | -0.075 (-0.162 to +0.001) |
| v9 vs released folders (leaky) | +0.069 (+0.036 to +0.106) | +0.043 (-0.002 to +0.100) | +0.097 (+0.053 to +0.144) | - | +0.086 (+0.042 to +0.136) | +0.045 (-0.005 to +0.102) |

## AUROC, crop photographs

| Model | all patients | male | female | age < 40 | age 40-59 | age >= 60 |
| --- | --- | --- | --- | --- | --- | --- |
| v9 (development model, 10-model ensemble) | 0.845 (0.805-0.888) | 0.840 (0.778-0.909) | 0.866 (0.814-0.915) | - | 0.888 (0.825-0.936) | 0.772 (0.712-0.835) |
| v7 (DINOv2-base, 5-model ensemble) | 0.847 (0.805-0.893) | 0.856 (0.792-0.925) | 0.854 (0.798-0.910) | - | 0.889 (0.815-0.943) | 0.773 (0.714-0.837) |
| Leak exp.: our group split | 0.817 (0.774-0.862) | 0.823 (0.761-0.890) | 0.819 (0.753-0.883) | - | 0.822 (0.742-0.888) | 0.771 (0.708-0.837) |
| Leak exp.: released MOD regrouped by photo | 0.825 (0.781-0.875) | 0.812 (0.740-0.893) | 0.851 (0.791-0.907) | - | 0.850 (0.786-0.904) | 0.766 (0.696-0.840) |
| Leak exp.: released MOD folders (as published, 99.6%) | 0.767 (0.716-0.821) | 0.766 (0.686-0.853) | 0.787 (0.708-0.853) | - | 0.798 (0.714-0.863) | 0.714 (0.638-0.786) |
| Leak exp.: augmented MOD random split (99.9%) | 0.814 (0.759-0.870) | 0.806 (0.741-0.873) | 0.827 (0.728-0.905) | - | 0.850 (0.767-0.910) | 0.759 (0.674-0.839) |

## Paired AUROC difference (first minus second), crop photographs

| Pair | all patients | male | female | age < 40 | age 40-59 | age >= 60 |
| --- | --- | --- | --- | --- | --- | --- |
| same released files: its folders (leaky) vs regrouped by photo | -0.058 (-0.092 to -0.028) | -0.046 (-0.097 to -0.002) | -0.064 (-0.100 to -0.034) | - | -0.053 (-0.105 to -0.006) | -0.052 (-0.099 to -0.010) |
| released folders (leaky) vs our group split | -0.049 (-0.083 to -0.018) | -0.057 (-0.110 to -0.006) | -0.032 (-0.082 to +0.016) | - | -0.024 (-0.063 to +0.014) | -0.057 (-0.112 to -0.006) |
| augmented MOD random split (leaky) vs our group split | -0.003 (-0.046 to +0.036) | -0.017 (-0.075 to +0.045) | +0.009 (-0.059 to +0.057) | - | +0.029 (-0.025 to +0.088) | -0.012 (-0.083 to +0.052) |
| v9 vs released folders (leaky) | +0.077 (+0.046 to +0.112) | +0.074 (+0.020 to +0.131) | +0.079 (+0.043 to +0.123) | - | +0.091 (+0.051 to +0.134) | +0.058 (+0.008 to +0.109) |
