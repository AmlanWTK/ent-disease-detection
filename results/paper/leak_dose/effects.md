# Leak dose-response: effect on the leaked photographs

Effect = accuracy of the leak run on its leaked test photographs minus accuracy of the no-leak run of the same seed on the same photographs. Spill-over = the same difference on the test photographs that were not leaked. Mean over seeds 42-44 (per-seed values in effects.json).

| Leaked share | Copy type | Leaked photos | Accuracy before → after (leaked photos) | Effect (points) | Spill-over on other photos (points) |
|---|---|---|---|---|---|
| 10% | Mirror, flip, 90°/180° copies | 7 | 71.4% → 100.0% | +28.6 (+0, +57, +29) | -3.6 |
| 10% | ±20°, shear, zoom copies | 7 | 71.4% → 100.0% | +28.6 (+0, +57, +29) | -1.2 |
| 25% | Mirror, flip, 90°/180° copies | 17 | 74.5% → 100.0% | +25.5 (+24, +35, +18) | +0.0 |
| 25% | ±20°, shear, zoom copies | 17 | 74.5% → 100.0% | +25.5 (+24, +35, +18) | -1.5 |
| 50% | Mirror, flip, 90°/180° copies | 31 | 69.9% → 100.0% | +30.1 (+35, +32, +23) | -2.2 |
| 50% | ±20°, shear, zoom copies | 31 | 69.9% → 95.7% | +25.8 (+35, +32, +10) | -4.3 |
| 100% | Mirror, flip, 90°/180° copies | 62 | 69.9% → 98.4% | +28.5 (+27, +29, +29) | – |
| 100% | ±20°, shear, zoom copies | 62 | 69.9% → 95.7% | +25.8 (+27, +21, +29) | – |

- Effect on leaked photos, all 24 leak runs: mean +27.3 points (range +0.0 to +57.1); positive in 22 of 24.
- Spill-over on non-leaked photos, 18 partial-leak runs: mean -2.1 points (range -9.7 to +6.5).
