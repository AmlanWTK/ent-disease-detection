# Copy audit: Kaggle "Oral Diseases" (salmansajid05/oral-diseases, version 3)

Six-class set as used in published work: 11653 images; originals shipped for three classes: 667.

## A. Augmented images traced to an original photograph (same class)

| Class | Augmented images | Originals | Traced by invariant dHash (<= 6) | Traced by embedding + SIFT (>= 15 inliers) | Traced by either | Augmented images per traced original (median) |
|---|---|---|---|---|---|---|
| Caries | 2382 | 219 | 4 (0%) | 2246 (94%) | 2246 (94%) | 9 (from 218 originals) |
| Mouth Ulcer | 2541 | 265 | 7 (0%) | 2170 (85%) | 2171 (85%) | 9 (from 257 originals) |
| Tooth Discoloration | 1834 | 183 | 0 (0%) | 1702 (93%) | 1702 (93%) | 10 (from 183 originals) |

## B. Copy groups in the six-class set

Links: 1604 identical files, 21087 invariant-hash pairs (<= 6), 30311 SIFT-verified neighbour pairs (cosine >= 0.8, >= 15 inliers), 6119 links through a traced original.

| Class | Images | Copy groups | Images in a group of 2 or more | Largest group |
|---|---|---|---|---|
| Caries | 2382 | 195 | 2365 (99%) | 84 |
| Mouth Ulcer | 2541 | 351 | 2395 (94%) | 38 |
| Tooth Discoloration | 1834 | 182 | 1813 (99%) | 40 |
| Gingivitis | 2349 | 242 | 2300 (98%) | 439 |
| Calculus | 1296 | 123 | 1279 (99%) | 86 |
| Hypodontia | 1251 | 262 | 1133 (91%) | 21 |
| All | 11653 | 1294 | 11285 (97%) | 525 |

## D. The same photograph under two labels

Each image's most similar image of another class (cosine >= 0.8), verified: 1561 distinct pairs with >= 15 SIFT inliers (1136 pairs within invariant dHash 6), involving 1981 images. These are counted, not merged into groups.

| Classes | Verified pairs |
|---|---|
| Calculus / Gingivitis | 1177 |
| Caries / Gingivitis | 151 |
| Calculus / Caries | 79 |
| Gingivitis / Tooth Discoloration | 55 |
| Calculus / Tooth Discoloration | 41 |
| Calculus / Hypodontia | 27 |
| Gingivitis / Hypodontia | 22 |
| Caries / Hypodontia | 6 |
| Caries / Tooth Discoloration | 1 |
| Caries / Mouth Ulcer | 1 |
| Gingivitis / Mouth Ulcer | 1 |

## C. Random 80/20 split stratified by class (as in published work), 5 seeds

Test images with a member of their copy group in training: 96.4-97.0% (mean 96.7%).

Run time 12 min.
