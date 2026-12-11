# The dataset authors' recipe on leaky and leak-free splits

Rashid et al. (2024) report 99.51% with InceptionResNetV2 on their release's own folders. Same recipe here (InceptionResNetV2, 224 px, 1/255 input, Keras augmentation, Adam 1e-4, batch 4, up to 50 epochs, early stop on val_loss with patience 10, best-val-accuracy checkpoint). Intervals resample test photographs.

| Split | Seed | Train / test images | Test accuracy (95% CI) | Macro F1 | Acc. on test images with a copy in training | Acc. on the rest | Best epoch / run |
|---|---|---|---|---|---|---|---|
| Released augmented MOD, its own folders (as published) | 42 | 3087 / 1028 | 99.1% (98-100) | 0.991 | 99.1% (n=1028) | - (n=0) | 28 / 39 |
| Released augmented MOD, regrouped by split v1c (copies corrected) | 42 | 3761 / 623 | 58.8% (48-69) | 0.565 | - (n=0) | 58.8% (n=623) | 6 / 13 |
| Our group split v1c (501 photos, verified copies kept together) | 42 | 366 / 62 | 54.8% (44-66) | 0.557 | - (n=0) | 54.8% (n=62) | 5 / 14 |
| Released augmented MOD, its own folders (as published) | 43 | 3087 / 1028 | 96.4% (95-98) | 0.966 | 96.4% (n=1028) | - (n=0) | 7 / 17 |
| Released augmented MOD, regrouped by split v1c (copies corrected) | 43 | 3761 / 623 | 51.8% (40-63) | 0.463 | - (n=0) | 51.8% (n=623) | 14 / 14 |
| Our group split v1c (501 photos, verified copies kept together) | 43 | 366 / 62 | 62.9% (52-74) | 0.625 | - (n=0) | 62.9% (n=62) | 4 / 12 |
| Released augmented MOD, its own folders (as published) | 44 | 3087 / 1028 | 98.4% (97-99) | 0.983 | 98.4% (n=1028) | - (n=0) | 7 / 18 |
| Released augmented MOD, regrouped by split v1c (copies corrected) | 44 | 3761 / 623 | 56.0% (46-66) | 0.548 | - (n=0) | 56.0% (n=623) | 14 / 22 |
| Our group split v1c (501 photos, verified copies kept together) | 44 | 366 / 62 | 51.6% (39-65) | 0.516 | - (n=0) | 51.6% (n=62) | 16 / 36 |

Mean over seeds: Released augmented MOD, its own folders (as published) 98.0%; Released augmented MOD, regrouped by split v1c (copies corrected) 55.5%; Our group split v1c (501 photos, verified copies kept together) 56.5%
Gap, release's folders minus regrouped (rel_v1c): +42.4 points (paper's figure 99.51%).
Gap per seed (rel_v1c, points): seed 42 +40.4, seed 43 +44.5, seed 44 +42.3.
