# Repeated cross-validation without test photographs that have a verified copy in training

Folds rebuilt exactly as in cv_benchmark.py (groups of split v1, 3 repeats x 5 folds). A test photograph is 'copied' if its split v1c group (verified copy links) also has a photograph in that fold's training set: 5-15 per fold, 143 test predictions in all (47.7 of 501 photographs per repeat). Counting copies in the validation fold as well: 8-16 per fold, 186 in all. Clean = copied photographs removed; the model and its predictions are unchanged.

| Network | Folds | Macro F1, fold mean: all (SD) | clean (SD) | change | clean, also without validation copies | Accuracy, fold mean: all | clean | change | Accuracy on the copied photographs |
|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | 15/15 | 0.616 (0.061) | 0.597 (0.063) | -0.020 | 0.593 | 61.7% | 59.4% | -2.3 | 83.9% (n=143) |
| efficientnet_b0 | 15/15 | 0.562 (0.054) | 0.541 (0.051) | -0.022 | 0.537 | 56.9% | 54.3% | -2.6 | 81.8% (n=143) |
| resnet50 | 15/15 | 0.566 (0.068) | 0.557 (0.064) | -0.010 | 0.558 | 58.0% | 56.7% | -1.3 | 69.9% (n=143) |
| vit_b_16 | 15/15 | 0.707 (0.042) | 0.682 (0.050) | -0.024 | 0.678 | 70.7% | 68.0% | -2.7 | 96.5% (n=143) |
| dinov2_small | 15/15 | 0.715 (0.046) | 0.697 (0.044) | -0.018 | 0.699 | 71.9% | 69.7% | -2.2 | 93.0% (n=143) |
| dinov2_base | 15/15 | 0.742 (0.049) | 0.721 (0.050) | -0.021 | 0.722 | 74.4% | 72.0% | -2.4 | 97.2% (n=143) |

Pooled out-of-fold results per repeat (all / clean):

- mobilenet_v3_large: macro F1 0.621 / 0.605, 0.612 / 0.584, 0.617 / 0.605; accuracy 62.3% / 60.4%, 61.3% / 57.8%, 61.7% / 60.0%
- efficientnet_b0: macro F1 0.568 / 0.557, 0.576 / 0.551, 0.556 / 0.533; accuracy 56.5% / 55.0%, 58.3% / 55.1%, 55.9% / 52.7%
- resnet50: macro F1 0.569 / 0.561, 0.589 / 0.574, 0.564 / 0.561; accuracy 57.7% / 56.3%, 59.3% / 57.6%, 57.1% / 56.5%
- vit_b_16: macro F1 0.707 / 0.689, 0.718 / 0.693, 0.701 / 0.675; accuracy 70.7% / 68.4%, 71.9% / 68.9%, 69.7% / 66.7%
- dinov2_small: macro F1 0.700 / 0.690, 0.752 / 0.729, 0.703 / 0.684; accuracy 70.5% / 68.8%, 75.0% / 72.4%, 70.3% / 67.9%
- dinov2_base: macro F1 0.738 / 0.721, 0.752 / 0.730, 0.744 / 0.721; accuracy 73.5% / 71.4%, 75.2% / 72.7%, 74.3% / 71.7%

## Pairwise differences in fold macro F1 (corrected repeated k-fold t-test, test/train ratio 0.33; Holm over 15 pairs)

| A | B | All: A - B (95% CI), p (Holm) | Clean: A - B (95% CI), p (Holm) | Clean, also without validation copies: p (Holm) |
|---|---|---|---|---|
| efficientnet_b0 | dinov2_small | -0.153 (-0.229 to -0.077), 0.011 | -0.156 (-0.237 to -0.076), 0.015 | 0.005 |
| efficientnet_b0 | vit_b_16 | -0.144 (-0.220 to -0.068), 0.016 | -0.142 (-0.221 to -0.062), 0.025 | 0.017 |
| efficientnet_b0 | dinov2_base | -0.180 (-0.280 to -0.080), 0.023 | -0.180 (-0.285 to -0.075), 0.033 | 0.021 |
| resnet50 | vit_b_16 | -0.140 (-0.224 to -0.056), 0.036 | -0.126 (-0.210 to -0.041), 0.075 | 0.064 |
| resnet50 | dinov2_small | -0.149 (-0.241 to -0.057), 0.040 | -0.140 (-0.234 to -0.047), 0.075 | 0.050 |
| resnet50 | dinov2_base | -0.176 (-0.287 to -0.064), 0.045 | -0.164 (-0.276 to -0.052), 0.075 | 0.050 |
| mobilenet_v3_large | vit_b_16 | -0.090 (-0.161 to -0.019), 0.148 | -0.086 (-0.161 to -0.011), 0.254 | 0.225 |
| mobilenet_v3_large | dinov2_base | -0.126 (-0.234 to -0.017), 0.211 | -0.124 (-0.240 to -0.008), 0.264 | 0.225 |
| mobilenet_v3_large | dinov2_small | -0.099 (-0.186 to -0.012), 0.211 | -0.100 (-0.189 to -0.012), 0.254 | 0.159 |
| mobilenet_v3_large | efficientnet_b0 | +0.054 (+0.004 to +0.105), 0.222 | +0.056 (+0.003 to +0.109), 0.264 | 0.228 |
| mobilenet_v3_large | resnet50 | +0.050 (-0.036 to +0.136), 1.000 | +0.040 (-0.040 to +0.120), 1.000 | 1.000 |
| vit_b_16 | dinov2_base | -0.035 (-0.112 to +0.041), 1.000 | -0.038 (-0.121 to +0.044), 1.000 | 1.000 |
| dinov2_small | dinov2_base | -0.027 (-0.093 to +0.040), 1.000 | -0.024 (-0.090 to +0.042), 1.000 | 1.000 |
| vit_b_16 | dinov2_small | -0.009 (-0.060 to +0.043), 1.000 | -0.015 (-0.066 to +0.037), 1.000 | 1.000 |
| efficientnet_b0 | resnet50 | -0.004 (-0.073 to +0.065), 1.000 | -0.016 (-0.085 to +0.053), 1.000 | 1.000 |

Pairs significant after Holm: all 6, clean 3, clean without validation copies 4. Pairs that change side of 0.05 (all vs clean): resnet50 vs vit_b_16, resnet50 vs dinov2_small, resnet50 vs dinov2_base.
Ranking by fold macro F1, all: dinov2_base, dinov2_small, vit_b_16, mobilenet_v3_large, resnet50, efficientnet_b0; clean: dinov2_base, dinov2_small, vit_b_16, mobilenet_v3_large, resnet50, efficientnet_b0.
