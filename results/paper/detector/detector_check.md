# Copy detector check (pre-submission review B1, B2)

501 original photographs of split v1 (469 groups). The split joins photographs whose flip/rotation-invariant dHash (central 80%) is within 6 bits.

## 1. Planted copies: share found by the hash

| Copy | t=0 | t=2 | t=4 | t=6 | t=8 | t=10 | t=12 | t=16 | Nearest photo is the source |
|---|---|---|---|---|---|---|---|---|---|
| mirror | 18% | 78% | 98% | 100% | 100% | 100% | 100% | 100% | 100% |
| flip | 34% | 87% | 99% | 100% | 100% | 100% | 100% | 100% | 100% |
| rotate 90 | 32% | 88% | 99% | 100% | 100% | 100% | 100% | 100% | 100% |
| rotate 180 | 12% | 67% | 95% | 99% | 100% | 100% | 100% | 100% | 100% |
| rotate 270 | 22% | 81% | 98% | 100% | 100% | 100% | 100% | 100% | 100% |
| rotate +20 | 0% | 0% | 0% | 0% | 0% | 1% | 4% | 16% | 8% |
| rotate -20 | 0% | 0% | 0% | 0% | 1% | 2% | 4% | 21% | 9% |
| shear | 0% | 0% | 0% | 3% | 13% | 33% | 54% | 92% | 76% |
| zoom 8% | 0% | 0% | 0% | 2% | 5% | 14% | 30% | 69% | 51% |
| brightness +20% (not in the release) | 44% | 89% | 98% | 100% | 100% | 100% | 100% | 100% | 100% |
| JPEG q50 (not in the release) | 66% | 99% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| half size (not in the release) | 31% | 89% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

## 1b. Planted copies: share found by the embedding (dinov2_small, cosine >= tau = 0.984; median best cosine between different groups 0.875)

| Copy | Found | Nearest photo is the source | Median cosine to the source |
|---|---|---|---|
| mirror | 100% | 100% | 1.000 |
| flip | 100% | 100% | 1.000 |
| rotate 90 | 100% | 100% | 1.000 |
| rotate 180 | 100% | 100% | 1.000 |
| rotate 270 | 100% | 100% | 1.000 |
| rotate +20 | 0% | 88% | 0.878 |
| rotate -20 | 0% | 89% | 0.878 |
| shear | 0% | 99% | 0.926 |
| zoom 8% | 1% | 96% | 0.950 |
| brightness +20% | 91% | 100% | 0.996 |
| JPEG q50 | 59% | 100% | 0.986 |
| half size | 75% | 100% | 0.990 |

## 2. False links between different photographs

| Threshold | Photos with another group within t | Pairs of different classes within t |
|---|---|---|
| 0 | 0 | 1 |
| 2 | 0 | 1 |
| 4 | 0 | 2 |
| 6 (used) | 2 | 4 |
| 8 | 24 | 14 |
| 10 | 56 | 31 |
| 12 | 161 | 136 |
| 16 | 483 | 1897 |

## 3. Split v1 at other thresholds

Test photographs (of 74) with a training or validation photograph within t:

| t=0 | t=2 | t=4 | t=6 | t=8 | t=10 | t=12 | t=16 |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 3 | 8 | 27 | 71 |

With the embedding: 1 of 74 test photographs have a training or validation photograph above tau.

## 4. Visual check

The 12 closest test-vs-training pairs by hash and by embedding: `closest_pairs.csv` (names) and `data\mouth\detector_check\closest_pairs.jpg` (images, local only). Look at each pair: same photograph, same lesion photographed twice, or different?
