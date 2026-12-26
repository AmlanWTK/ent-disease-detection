# Split-v1c external test: paired AUROC comparisons (protocol docs/v1c_external_protocol.md)

Cancer vs rest on 2986 Sri Lankan photographs (129 cancer), 651 merged patient groups, 10000 resamples. Produced by scripts/paired_external_v1c.py.

## Primary (Holm over the 8 comparisons)

| View | Comparison | AUROC A | AUROC B | A - B | Paired 95% CI | p, null-centred (Holm) | p, permutation (Holm) |
|---|---|---|---|---|---|---|---|
| whole | released folders vs the same files regrouped by split v1c | 0.787 | 0.830 | -0.042 | -0.089 to +0.004 | 0.0715 (0.2860) | 0.0955 (0.3560) |
| whole | released folders vs group split v1c | 0.787 | 0.832 | -0.045 | -0.098 to +0.006 | 0.0894 (0.2860) | 0.0890 (0.3560) |
| whole | random split of augmented images vs group split v1c | 0.804 | 0.832 | -0.029 | -0.071 to +0.016 | 0.1962 (0.3924) | 0.2020 (0.4040) |
| whole | v9c vs released folders | 0.855 | 0.787 | +0.067 | +0.035 to +0.103 | 0.0002 (0.0014) | 0.0001 (0.0008) |
| crop | released folders vs the same files regrouped by split v1c | 0.767 | 0.836 | -0.069 | -0.107 to -0.032 | 0.0005 (0.0030) | 0.0014 (0.0084) |
| crop | released folders vs group split v1c | 0.767 | 0.831 | -0.064 | -0.112 to -0.018 | 0.0094 (0.0470) | 0.0087 (0.0435) |
| crop | random split of augmented images vs group split v1c | 0.814 | 0.831 | -0.017 | -0.072 to +0.034 | 0.5295 (0.5295) | 0.5347 (0.5347) |
| crop | v9c vs released folders | 0.857 | 0.767 | +0.089 | +0.057 to +0.125 | < 0.0001 (< 0.0001) | 0.0001 (0.0008) |

## Secondary (descriptive: interval only, no test)

| View | Comparison | AUROC A | AUROC B | A - B | Paired 95% CI |
|---|---|---|---|---|---|
| whole | v9c vs v9 | 0.855 | 0.856 | -0.001 | -0.009 to +0.007 |
| whole | group split v1c vs group split v1 | 0.832 | 0.853 | -0.021 | -0.070 to +0.024 |
| whole | released files regrouped by v1c vs by v1 | 0.830 | 0.812 | +0.018 | -0.022 to +0.053 |
| crop | v9c vs v9 | 0.857 | 0.845 | +0.012 | +0.002 to +0.022 |
| crop | group split v1c vs group split v1 | 0.831 | 0.817 | +0.014 | -0.020 to +0.054 |
| crop | released files regrouped by v1c vs by v1 | 0.836 | 0.825 | +0.011 | -0.022 to +0.039 |
