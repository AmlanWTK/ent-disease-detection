# Copy audit: Kaggle "Oral Diseases" (salmansajid05/oral-diseases, version 3)

Six-class set as used in published work: 11653 images; originals shipped for three classes: 667.

## A. Augmented images traced to an original photograph (same class)

| Class | Augmented images | Originals | Traced by invariant dHash (<= 6) | Traced by embedding + SIFT (>= 15 inliers) | Traced by either | Augmented images per traced original (median) |
|---|---|---|---|---|---|---|
| Caries | 2382 | 219 | 1 (0%) | 1908 (80%) | 1908 (80%) | 9 (from 210 originals) |
| Mouth Ulcer | 2541 | 265 | 0 (0%) | 1336 (53%) | 1336 (53%) | 7 (from 190 originals) |
| Tooth Discoloration | 1834 | 183 | 0 (0%) | 1390 (76%) | 1390 (76%) | 9 (from 173 originals) |

## B. Copy groups in the six-class set

Links: 1604 identical files, 17197 invariant-hash pairs (<= 4), 24029 SIFT-verified neighbour pairs (cosine >= 0.8, >= 50 inliers), 4634 links through a traced original.

| Class | Images | Copy groups | Images in a group of 2 or more | Largest group |
|---|---|---|---|---|
| Caries | 2382 | 469 | 2098 (88%) | 31 |
| Mouth Ulcer | 2541 | 1103 | 1616 (64%) | 36 |
| Tooth Discoloration | 1834 | 413 | 1582 (86%) | 32 |
| Gingivitis | 2349 | 303 | 2285 (97%) | 60 |
| Calculus | 1296 | 149 | 1277 (99%) | 45 |
| Hypodontia | 1251 | 332 | 1055 (84%) | 18 |
| All | 11653 | 2691 | 9913 (85%) | 92 |

## D. The same photograph under two labels

Each image's most similar image of another class (cosine >= 0.8), verified: 1437 distinct pairs with >= 50 SIFT inliers (1132 pairs within invariant dHash 4), involving 1843 images. These are counted, not merged into groups.

| Classes | Verified pairs |
|---|---|
| Calculus / Gingivitis | 1107 |
| Caries / Gingivitis | 132 |
| Calculus / Caries | 61 |
| Gingivitis / Tooth Discoloration | 53 |
| Calculus / Tooth Discoloration | 33 |
| Calculus / Hypodontia | 27 |
| Gingivitis / Hypodontia | 19 |
| Caries / Hypodontia | 5 |

## C. Random 80/20 split stratified by class (as in published work), 5 seeds

Test images with a member of their copy group in training: 84.8-85.0% (mean 84.9%).

Run time 13 min.
