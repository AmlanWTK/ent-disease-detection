# Sweep statistics: is the leak gap real, and do networks differ?

## Seed level (3 seeds per network; 95% t-interval)

| Network | Leak gap, mean (95% CI), points | Honest accuracy, mean (95% CI) |
|---|---|---|
| DINOv2-base | +36.8 (+30.4 to +43.3) | 58.6% (43.4 to 73.8) |
| ViT-B/16 | +40.4 (+33.0 to +47.7) | 57.5% (49.2 to 65.9) |
| ResNet-50 | +47.9 (+45.3 to +50.5) | 48.4% (44.4 to 52.4) |
| InceptionResNetV2 | +42.6 (+33.2 to +52.1) | 51.6% (44.7 to 58.6) |

All 12 network x seed gaps: range +33.9 to +48.6 points (mean +41.9); every one is positive. The runs share one training set and one test set, so they are not pooled into an interval or test; the seed-level intervals reflect training randomness only.

## Photo level (each photo's correctness averaged over 3 seeds; bootstrap over test photo groups)

Test photo groups: released folders 452, regrouped 61, honest split 62. p two-sided, Holm within each table. These intervals hold the trained models fixed (seed variation is in the seed-level table).

| Network | Leak gap (95% CI), points | p | p (Holm) |
|---|---|---|---|
| DINOv2-base | +36.9 (+26.3 to +48.0) | <0.001 | <0.001 |
| ViT-B/16 | +40.4 (+29.2 to +51.1) | <0.001 | <0.001 |
| ResNet-50 | +47.9 (+37.0 to +58.2) | <0.001 | <0.001 |
| InceptionResNetV2 | +42.6 (+33.4 to +51.8) | <0.001 | <0.001 |

### Does the gap differ between networks? (first minus second)

| Networks | Difference (95% CI), points | p | p (Holm) |
|---|---|---|---|
| DINOv2-base vs ViT-B/16 | -3.5 (-7.0 to -0.2) | 0.034 | 0.170 |
| DINOv2-base vs ResNet-50 | -11.0 (-19.0 to -2.8) | 0.013 | 0.078 |
| DINOv2-base vs InceptionResNetV2 | -5.8 (-14.9 to +2.8) | 0.202 | 0.444 |
| ViT-B/16 vs ResNet-50 | -7.5 (-14.4 to -0.3) | 0.046 | 0.184 |
| ViT-B/16 vs InceptionResNetV2 | -2.3 (-10.0 to +5.2) | 0.553 | 0.553 |
| ResNet-50 vs InceptionResNetV2 | +5.2 (-1.6 to +12.0) | 0.148 | 0.444 |

### Honest split: accuracy difference between networks (first minus second)

| Networks | Difference (95% CI), points | p | p (Holm) |
|---|---|---|---|
| DINOv2-base vs ViT-B/16 | +1.1 (-6.5 to +8.6) | 0.826 | 1.000 |
| DINOv2-base vs ResNet-50 | +10.2 (-1.6 to +22.0) | 0.085 | 0.492 |
| DINOv2-base vs InceptionResNetV2 | +7.0 (-4.3 to +18.3) | 0.212 | 0.848 |
| ViT-B/16 vs ResNet-50 | +9.1 (-1.1 to +19.4) | 0.082 | 0.492 |
| ViT-B/16 vs InceptionResNetV2 | +5.9 (-3.2 to +16.1) | 0.243 | 0.848 |
| ResNet-50 vs InceptionResNetV2 | -3.2 (-14.5 to +7.5) | 0.577 | 1.000 |
