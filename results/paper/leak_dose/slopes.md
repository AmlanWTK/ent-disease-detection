# Leak dose-response: per-seed slopes

Least-squares slope of test accuracy on the leaked share, per seed (no-leak run + four leak levels), in accuracy points per 10% of test photographs leaked. 95% t-interval over seeds (df = 2); it describes these seeds only.

| Copy type | Seed 42 | Seed 43 | Seed 44 | Mean | 95% t-interval | Rounded: range over seeds; interval |
|---|---|---|---|---|---|---|
| simple copies (mirror / flip / 90 / 180 degrees) | 3.11 | 2.81 | 2.98 | 2.97 | 2.60 to 3.34 | 2.8–3.1; 2.6–3.3 |
| distorted copies (+-20 degrees / shear / zoom) | 2.82 | 1.97 | 2.90 | 2.57 | 1.28 to 3.85 | 2.0–2.9; 1.3–3.8 |

Source: results/paper/leak_dose/leak_dose.json (scripts/leak_dose_slopes.py).
