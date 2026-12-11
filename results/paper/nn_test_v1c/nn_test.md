# Nearest-neighbour test: does a lookup of the closest training image explain the score?

Frozen dinov2_small embeddings (no training, no MOD labels used to learn features); each test image takes the class of its most similar training image (cosine). Intervals resample photographs. 'Own photo' = the nearest training image is an augmented copy of the same original photograph.

| Split | Train / test images | Test photos | 1-NN accuracy (95% CI) | Fine-tuned DINOv2-base (mean of seeds) | Test images with a copy in training | Nearest is own photo | 1-NN acc. when nearest is own photo / other | Median best cosine |
|---|---|---|---|---|---|---|---|---|
| Released augmented MOD, its own folders (as published) | 3087 / 1028 | 452 | 98.6% (98-100) | 99.6% (3) | 1028 of 1028 | 93.8% | 99.5% / 85.9% | 0.918 |
| Released augmented MOD, regrouped by split v1c | 3761 / 623 | 61 | 50.2% (40-60) | 62.8% (3) | 0 of 623 | 0.0% | - / 50.2% | 0.826 |
| Original photos, our group split v1c | 366 / 62 | 62 | 46.8% (34-60) | 58.6% (3) | 0 of 62 | 0.0% | - / 46.8% | 0.846 |

Gap (released folders minus regrouped by photo): 1-NN 48.4 points; fine-tuned DINOv2-base 36.8 points.
