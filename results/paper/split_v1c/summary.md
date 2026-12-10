# Split v1c: split v1 with verified copy groups kept in one partition

Photos: 501. Copy links used: 63 (13 eye check, 50 keypoint-verified; overlapping pairs counted twice). Groups: 469 in v1, 433 in v1c. Photos moved: 18 (test -> train 9, test -> val 3, val -> train 6).

| Partition | CaS | CoS | Gum | MC | OC | OLP | OT | Total v1 | Total v1c |
|---|---|---|---|---|---|---|---|---|---|
| train | 54 → 59 | 50 → 54 | 43 | 61 | 34 → 36 | 65 | 44 → 48 | 351 | 366 |
| val | 12 | 11 → 9 | 9 → 10 | 13 | 7 → 6 | 14 | 10 → 9 | 76 | 73 |
| test | 12 → 7 | 10 → 8 | 9 → 8 | 13 | 7 → 6 | 14 | 9 → 6 | 74 | 62 |

Checks passed: every group lies in one partition; no verified copy link crosses partitions.
Moved photos are listed in moves.csv.

rel_v1c (data/mouth/leak_experiment/rel_v1c.csv): 5143 released images, 166 change partition; train 3761 / val 759 / test 623

rel_v1c (data/mouth/leak_experiment_mac/rel_v1c.csv): 5143 released images, 166 change partition; train 3761 / val 759 / test 623
