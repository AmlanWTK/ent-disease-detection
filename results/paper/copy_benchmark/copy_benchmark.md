# Copy-detection benchmark

501 original MOD photographs (split v1c, 433 copy groups). Cell: share of copies whose best-scoring original is the true source (or its copy group) with a score at or above the detector's threshold; the threshold is the 99.5th percentile of each original's best score against originals of other copy groups (false-match rate 0.5%). Thresholds: Identical file (MD5) 1, dHash, as stored -11, dHash, flip/rotation-invariant -7, pHash, flip/rotation-invariant -12, DINOv2-small embedding 0.94245, Embedding top-10 + SIFT/RANSAC 14.

| Kind of copy | n | Identical file (MD5) | dHash, as stored | dHash, flip/rotation-invariant | pHash, flip/rotation-invariant | DINOv2-small embedding | Embedding top-10 + SIFT/RANSAC |
|---|---|---|---|---|---|---|---|
| mirror (release) | 501 | 0% | 2% | 100% | 100% | 100% | 100% |
| vertical flip (release) | 501 | 0% | 2% | 100% | 100% | 100% | 100% |
| rotate 90 (release) | 501 | 0% | 0% | 100% | 100% | 100% | 100% |
| rotate 180 (release) | 501 | 0% | 0% | 100% | 100% | 100% | 100% |
| rotate +-20 (release) | 501 | 0% | 1% | 0% | 1% | 3% | 98% |
| shear 0.2 (release) | 501 | 0% | 42% | 6% | 48% | 32% | 100% |
| zoom 20% (release) | 501 | 0% | 7% | 1% | 4% | 47% | 98% |
| shift 10% (release) | 501 | 0% | 0% | 0% | 0% | 54% | 100% |
| Keras recipe (random) (compound) | 501 | 0% | 3% | 0% | 4% | 16% | 92% |
| mirror + rotate 20 + shear + zoom (compound) | 501 | 0% | 0% | 0% | 0% | 9% | 99% |
| crop 30% (other) | 501 | 0% | 0% | 0% | 0% | 15% | 95% |
| brightness +30% (other) | 501 | 0% | 100% | 99% | 100% | 99% | 100% |
| colour jitter (other) | 501 | 0% | 100% | 100% | 100% | 100% | 100% |
| blur (other) | 501 | 0% | 100% | 100% | 100% | 80% | 82% |
| JPEG q30 (other) | 501 | 0% | 100% | 100% | 100% | 93% | 100% |
| half size (other) | 501 | 0% | 100% | 100% | 100% | 100% | 98% |
| grayscale (other) | 501 | 0% | 100% | 100% | 100% | 36% | 100% |
| released, matched by hash (released) | 536 | 0% | 98% | 99% | 98% | 98% | 100% |
| released, name stem only (released) | 4500 | 0% | 2% | 0% | 3% | 7% | 98% |

## Retrieval only (top-ranked original is the true source, no threshold)

| Kind of copy | Identical file (MD5) | dHash, as stored | dHash, flip/rotation-invariant | pHash, flip/rotation-invariant | DINOv2-small embedding | Embedding top-10 + SIFT/RANSAC |
|---|---|---|---|---|---|---|
| mirror | 0% | 8% | 100% | 100% | 100% | 100% |
| vertical flip | 0% | 8% | 100% | 100% | 100% | 100% |
| rotate 90 | 0% | 0% | 100% | 100% | 100% | 100% |
| rotate 180 | 0% | 1% | 100% | 100% | 100% | 100% |
| rotate +-20 | 0% | 14% | 6% | 4% | 92% | 99% |
| shear 0.2 | 0% | 90% | 74% | 76% | 100% | 100% |
| zoom 20% | 0% | 41% | 21% | 15% | 98% | 99% |
| shift 10% | 0% | 1% | 1% | 1% | 99% | 100% |
| Keras recipe (random) | 0% | 11% | 10% | 9% | 95% | 98% |
| mirror + rotate 20 + shear + zoom | 0% | 2% | 9% | 4% | 95% | 100% |
| crop 30% | 0% | 1% | 1% | 1% | 92% | 98% |
| brightness +30% | 0% | 100% | 100% | 100% | 100% | 100% |
| colour jitter | 0% | 100% | 100% | 100% | 100% | 100% |
| blur | 0% | 100% | 100% | 100% | 100% | 100% |
| JPEG q30 | 0% | 100% | 100% | 100% | 100% | 100% |
| half size | 0% | 100% | 100% | 100% | 100% | 100% |
| grayscale | 0% | 100% | 100% | 100% | 100% | 100% |
| released, matched by hash | 0% | 98% | 100% | 99% | 100% | 100% |
| released, name stem only | 0% | 9% | 9% | 7% | 93% | 99% |

## At the paper's operating points (hash distance <= 6, pHash <= 10, 15 SIFT inliers)

| Kind of copy | Identical file (MD5) | dHash, as stored | dHash, flip/rotation-invariant | pHash, flip/rotation-invariant | Embedding top-10 + SIFT/RANSAC |
|---|---|---|---|---|---|
| mirror | 0% | 0% | 100% | 100% | 100% |
| vertical flip | 0% | 0% | 100% | 100% | 100% |
| rotate 90 | 0% | 0% | 100% | 100% | 100% |
| rotate 180 | 0% | 0% | 99% | 100% | 100% |
| rotate +-20 | 0% | 0% | 0% | 0% | 98% |
| shear 0.2 | 0% | 3% | 3% | 28% | 100% |
| zoom 20% | 0% | 1% | 0% | 1% | 98% |
| shift 10% | 0% | 0% | 0% | 0% | 100% |
| Keras recipe (random) | 0% | 0% | 0% | 2% | 92% |
| mirror + rotate 20 + shear + zoom | 0% | 0% | 0% | 0% | 99% |
| crop 30% | 0% | 0% | 0% | 0% | 94% |
| brightness +30% | 0% | 98% | 98% | 99% | 100% |
| colour jitter | 0% | 100% | 100% | 100% | 100% |
| blur | 0% | 100% | 100% | 100% | 78% |
| JPEG q30 | 0% | 100% | 100% | 100% | 100% |
| half size | 0% | 100% | 100% | 100% | 98% |
| grayscale | 0% | 100% | 100% | 100% | 100% |
| released, matched by hash | 0% | 97% | 99% | 98% | 100% |
| released, name stem only | 0% | 0% | 0% | 1% | 98% |

False-match rate at those operating points (originals of other copy groups reaching the cut-off): dHash, as stored 0.0%, dHash, flip/rotation-invariant 0.2%, pHash, flip/rotation-invariant 0.0%, Embedding top-10 + SIFT/RANSAC 0.4%.

Run time 6 min.
