# Sweep statistics: is the leak gap real, and do networks differ?

## Seed level (3 seeds per network; 95% t-interval)

| Network | Leak gap, mean (95% CI), points | Honest accuracy, mean (95% CI) |
|---|---|---|
| DINOv2-base | +30.0 (+22.7 to +37.2) | 68.5% (54.9 to 82.0) |
| ViT-B/16 | +33.2 (+31.2 to +35.3) | 64.9% (61.5 to 68.2) |
| ResNet-50 | +39.4 (+29.9 to +49.0) | 53.2% (48.0 to 58.3) |
| InceptionResNetV2 | +38.1 (+34.9 to +41.3) | 56.8% (51.0 to 62.6) |

All 12 network x seed gaps: mean +35.2 points (95% CI +32.3 to +38.0), range +27.6 to +43.6; every one is positive (sign test p = 0.0005).

## Photo level (each photo's correctness averaged over 3 seeds; bootstrap over test photo groups)

Test photo groups: released folders 452, regrouped 72, honest split 74. p two-sided, Holm within each table. These intervals hold the trained models fixed (seed variation is in the seed-level table).

| Network | Leak gap (95% CI), points | p | p (Holm) |
|---|---|---|---|
| DINOv2-base | +30.0 (+20.8 to +39.7) | <0.001 | <0.001 |
| ViT-B/16 | +33.2 (+24.2 to +42.7) | <0.001 | <0.001 |
| ResNet-50 | +39.4 (+29.9 to +49.8) | <0.001 | <0.001 |
| InceptionResNetV2 | +38.1 (+29.4 to +46.9) | <0.001 | <0.001 |

### Does the gap differ between networks? (first minus second)

| Networks | Difference (95% CI), points | p | p (Holm) |
|---|---|---|---|
| DINOv2-base vs ViT-B/16 | -3.2 (-9.7 to +2.3) | 0.267 | 0.534 |
| DINOv2-base vs ResNet-50 | -9.4 (-15.9 to -3.0) | 0.003 | 0.018 |
| DINOv2-base vs InceptionResNetV2 | -8.1 (-15.0 to -1.3) | 0.018 | 0.090 |
| ViT-B/16 vs ResNet-50 | -6.2 (-11.6 to -0.7) | 0.029 | 0.116 |
| ViT-B/16 vs InceptionResNetV2 | -4.9 (-11.1 to +1.2) | 0.126 | 0.378 |
| ResNet-50 vs InceptionResNetV2 | +1.3 (-4.8 to +7.6) | 0.671 | 0.671 |

### Honest split: accuracy difference between networks (first minus second)

| Networks | Difference (95% CI), points | p | p (Holm) |
|---|---|---|---|
| DINOv2-base vs ViT-B/16 | +3.6 (-4.1 to +10.8) | 0.368 | 0.736 |
| DINOv2-base vs ResNet-50 | +15.3 (+5.4 to +25.2) | 0.004 | 0.024 |
| DINOv2-base vs InceptionResNetV2 | +11.7 (+2.3 to +22.1) | 0.021 | 0.105 |
| ViT-B/16 vs ResNet-50 | +11.7 (+0.5 to +22.5) | 0.043 | 0.172 |
| ViT-B/16 vs InceptionResNetV2 | +8.1 (-1.8 to +18.5) | 0.118 | 0.354 |
| ResNet-50 vs InceptionResNetV2 | -3.6 (-14.0 to +6.3) | 0.494 | 0.736 |
