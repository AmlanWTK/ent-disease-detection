# Repeated group cross-validation over the 501 MOD photographs

5-fold, class-stratified by photo group, 3 repeats; 6 classes (MC + OC merged). Test = one fold, validation = the next, training = the other three. Same recipe as the paper.

| Network | Folds | Macro F1, fold mean (SD) | Accuracy, fold mean | Pooled out-of-fold macro F1 per repeat | Pooled accuracy per repeat |
|---|---|---|---|---|---|
| dinov2_base | 15/15 | 0.742 (0.049) | 74.4% | 0.738, 0.752, 0.744 | 73.5%, 75.2%, 74.3% |
| dinov2_small | 15/15 | 0.715 (0.046) | 71.9% | 0.700, 0.752, 0.703 | 70.5%, 75.0%, 70.3% |
| vit_b_16 | 15/15 | 0.707 (0.042) | 70.7% | 0.707, 0.718, 0.701 | 70.7%, 71.9%, 69.7% |
| mobilenet_v3_large | 15/15 | 0.616 (0.061) | 61.7% | 0.621, 0.612, 0.617 | 62.3%, 61.3%, 61.7% |
| resnet50 | 15/15 | 0.566 (0.068) | 58.0% | 0.569, 0.589, 0.564 | 57.7%, 59.3%, 57.1% |
| efficientnet_b0 | 15/15 | 0.562 (0.054) | 56.9% | 0.568, 0.576, 0.556 | 56.5%, 58.3%, 55.9% |

## Pairwise differences in fold macro F1 (corrected repeated k-fold t-test, test/train ratio 0.33; Holm over 15 pairs)

| A | B | A - B (95% CI) | p | p (Holm) |
|---|---|---|---|---|
| efficientnet_b0 | dinov2_small | -0.153 (-0.229 to -0.077) | <0.001 | 0.011 |
| efficientnet_b0 | vit_b_16 | -0.144 (-0.220 to -0.068) | 0.001 | 0.016 |
| efficientnet_b0 | dinov2_base | -0.180 (-0.280 to -0.080) | 0.002 | 0.023 |
| resnet50 | vit_b_16 | -0.140 (-0.224 to -0.056) | 0.003 | 0.036 |
| resnet50 | dinov2_small | -0.149 (-0.241 to -0.057) | 0.004 | 0.040 |
| resnet50 | dinov2_base | -0.176 (-0.287 to -0.064) | 0.004 | 0.045 |
| mobilenet_v3_large | vit_b_16 | -0.090 (-0.161 to -0.019) | 0.016 | 0.148 |
| mobilenet_v3_large | dinov2_base | -0.126 (-0.234 to -0.017) | 0.026 | 0.211 |
| mobilenet_v3_large | dinov2_small | -0.099 (-0.186 to -0.012) | 0.028 | 0.211 |
| mobilenet_v3_large | efficientnet_b0 | +0.054 (+0.004 to +0.105) | 0.037 | 0.222 |
| mobilenet_v3_large | resnet50 | +0.050 (-0.036 to +0.136) | 0.234 | 1.000 |
| vit_b_16 | dinov2_base | -0.035 (-0.112 to +0.041) | 0.337 | 1.000 |
| dinov2_small | dinov2_base | -0.027 (-0.093 to +0.040) | 0.408 | 1.000 |
| vit_b_16 | dinov2_small | -0.009 (-0.060 to +0.043) | 0.718 | 1.000 |
| efficientnet_b0 | resnet50 | -0.004 (-0.073 to +0.065) | 0.901 | 1.000 |
