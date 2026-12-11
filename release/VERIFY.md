# Release verification

Release: `release/`. 0 check(s) failed.

| Result | Check | Detail |
|---|---|---|
| pass | every file matches MANIFEST.json (SHA-256) | 223 files, commit ffc24ebfa9 |
| pass | split v1: each photograph listed once | 501 rows |
| pass | split v1: every photo group in one partition | 0 of 469 groups cross |
| pass | split v1c: each photograph listed once | 501 rows |
| pass | split v1c: every photo group in one partition | 0 of 433 groups cross |
| pass | photographs: paper says 501 | files give 501 |
| pass | splits v1 and v1c list the same photographs with the same classes |  |
| pass | v1 groups: paper says 469 | files give 469 |
| pass | v1c groups: paper says 433 | files give 433 |
| pass | v1 train/val/test: paper says (351, 76, 74) | files give (351, 76, 74) |
| pass | v1c train/val/test: paper says (366, 73, 62) | files give (366, 73, 62) |
| pass | split v1c only merges v1 groups (never splits one) |  |
| pass | mod_split_v1c_moves.csv lists exactly the photographs whose partition changed |  |
| pass | v1c moved photos: paper says 18 | files give 18 |
| pass | mod_hashes.csv covers every photograph of the split |  |
| pass | no two photographs in different v1c partitions within hash distance 6 | 125250 pairs |
| pass | copy links: paper says 63 | files give 63 |
| pass | eye-check links: paper says 13 | files give 13 |
| pass | eye-check distinct pairs: paper says 12 | files give 12 |
| pass | keypoint pairs: paper says 50 | files give 50 |
| pass | pairs found both ways: paper says 10 | files give 10 |
| pass | distinct copy pairs: paper says 52 | files give 52 |
| pass | every copy link lies inside one v1c group and partition | 0 links fail |
| pass | every copy link joins photographs of the same class |  |
| pass | v1 groups merged: paper says 66 | files give 66 |
| pass | merged groups: paper says 30 | files give 30 |
| pass | released images: paper says 5143 | files give 5143 |
| pass | released test images: paper says 1028 | files give 1028 |
| pass | released test images with a training sibling: paper says 1028 | files give 1028 |
| pass | release regrouped by split v1: all images of one photograph in one partition | 0 of 468 photographs cross |
| pass | release regrouped by split v1c: every image placed, and all images of one photograph or copy group in one partition | 0 of 897 groups cross; train/val/test (3761, 759, 623) |
| pass | Sri Lankan patient groups: paper says 651 | files give 651 |
| pass | Sri Lankan image_s42.csv (split by photo, the leaky protocol): patients do cross | 384 of 651 patient groups on more than one side |
| pass | Sri Lankan image_s43.csv (split by photo, the leaky protocol): patients do cross | 392 of 651 patient groups on more than one side |
| pass | Sri Lankan image_s44.csv (split by photo, the leaky protocol): patients do cross | 399 of 651 patient groups on more than one side |
| pass | Sri Lankan patient_s42.csv: no patient group in more than one partition | 3000 photos, 651 patient groups |
| pass | Sri Lankan patient_s43.csv: no patient group in more than one partition | 3000 photos, 651 patient groups |
| pass | Sri Lankan patient_s44.csv: no patient group in more than one partition | 3000 photos, 651 patient groups |
| pass | every external prediction file covers the same photographs | 12 files |
| pass | external photographs: paper says 2986 | files give 2986 |
| pass | external patients: paper says 714 | files give 714 |
| pass | Roboflow overlap photos: paper says 71 | files give 71 |
| pass | Roboflow overlap patients: paper says 53 | files give 53 |
| pass | v6 photos: paper says 7 | files give 7 |
| pass | v6 patients: paper says 4 | files give 4 |
| pass | overlap photos among the 2,986 evaluated | 71 of 71 |
