# Leak dose-response on split v1c

DINOv2-base, sweep recipe, 7 classes. Test: the 62 original test photographs of split v1c in every run. For a share f of them, 4 augmented copies are added to training (dihedral: mirror, flip, 90 and 180 degrees; distorted: +-20 degrees, shear, zoom). Cells: mean over seeds (min-max); n = seeds.

| Leaked share f | Copy type | Accuracy, all 62 | Accuracy, leaked photos | Accuracy, other photos | Gain over f = 0 (points) | n |
|---|---|---|---|---|---|---|
| 0% | no leak | 69.9% (67.7-71.0) | - | 69.9% (67.7-71.0) | +0.0 | 3 |
| 10% | mirror / flip / 90 / 180 degrees | 69.9% (69.4-71.0) | 100.0% (100.0-100.0) | 66.1% (65.5-67.3) | +0.0 | 3 |
| 10% | +-20 degrees / shear / zoom | 72.0% (71.0-74.2) | 100.0% (100.0-100.0) | 68.5% (67.3-70.9) | +2.2 | 3 |
| 25% | mirror / flip / 90 / 180 degrees | 76.9% (75.8-79.0) | 100.0% (100.0-100.0) | 68.1% (66.7-71.1) | +7.0 | 3 |
| 25% | +-20 degrees / shear / zoom | 75.8% (72.6-80.6) | 100.0% (100.0-100.0) | 66.7% (62.2-73.3) | +5.9 | 3 |
| 50% | mirror / flip / 90 / 180 degrees | 83.9% (77.4-91.9) | 100.0% (100.0-100.0) | 67.7% (54.8-83.9) | +14.0 | 3 |
| 50% | +-20 degrees / shear / zoom | 80.6% (74.2-85.5) | 95.7% (87.1-100.0) | 65.6% (61.3-71.0) | +10.8 | 3 |
| 100% | mirror / flip / 90 / 180 degrees | 98.4% (96.8-100.0) | 98.4% (96.8-100.0) | - | +28.5 | 3 |
| 100% | +-20 degrees / shear / zoom | 95.7% (88.7-100.0) | 95.7% (88.7-100.0) | - | +25.8 | 3 |

## Within the same model: leaked against non-leaked test photographs (0 < f < 1)

| Copy type | Leaked share f | Leaked minus other photos, points (per seed) |
|---|---|---|
| mirror / flip / 90 / 180 degrees | 10% | +34.5, +32.7, +34.5 (mean +33.9) |
| mirror / flip / 90 / 180 degrees | 25% | +33.3, +28.9, +33.3 (mean +31.9) |
| mirror / flip / 90 / 180 degrees | 50% | +16.1, +35.5, +45.2 (mean +32.3) |
| +-20 degrees / shear / zoom | 10% | +32.7, +29.1, +32.7 (mean +31.5) |
| +-20 degrees / shear / zoom | 25% | +26.7, +35.6, +37.8 (mean +33.3) |
| +-20 degrees / shear / zoom | 50% | +29.0, +35.5, +25.8 (mean +30.1) |

## Slope: accuracy points gained per 10% of test photos leaked (least squares, all runs)

- mirror / flip / 90 / 180 degrees: +2.97 points per 10% leaked (15 runs)
- +-20 degrees / shear / zoom: +2.57 points per 10% leaked (15 runs)
