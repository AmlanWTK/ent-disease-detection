# The dataset authors' recipe on leaky and leak-free splits

Rashid et al. (2024) report 99.51% with InceptionResNetV2 on their release's own folders. Same recipe here (InceptionResNetV2, 224 px, 1/255 input, Keras augmentation, Adam 1e-4, batch 4, up to 50 epochs, early stop on val_loss with patience 10, best-val-accuracy checkpoint). Intervals resample test photographs.

| Split | Seed | Train / test images | Test accuracy (95% CI) | Macro F1 | Acc. on test images with a copy in training | Acc. on the rest | Best epoch / run |
|---|---|---|---|---|---|---|---|
| Released augmented MOD, its own folders (as published) | 42 | 3087 / 1028 | 99.1% (98-100) | 0.991 | 99.1% (n=1028) | - (n=0) | 28 / 39 |
| Released augmented MOD, regrouped by photo | 42 | 3629 / 741 | 61.1% (50-70) | 0.600 | - (n=0) | 61.1% (n=741) | 11 / 15 |
| Our group split v1 (501 original photos) | 42 | 351 / 74 | 51.3% (41-62) | 0.442 | - (n=0) | 51.3% (n=74) | 2 / 13 |
| Released augmented MOD, its own folders (as published) | 43 | 3087 / 1028 | 96.4% (95-98) | 0.966 | 96.4% (n=1028) | - (n=0) | 7 / 17 |
| Released augmented MOD, regrouped by photo | 43 | 3629 / 741 | 66.8% (58-75) | 0.667 | - (n=0) | 66.8% (n=741) | 1 / 13 |
| Our group split v1 (501 original photos) | 43 | 351 / 74 | 51.3% (41-62) | 0.515 | - (n=0) | 51.3% (n=74) | 8 / 19 |
| Released augmented MOD, its own folders (as published) | 44 | 3087 / 1028 | 98.4% (97-99) | 0.983 | 98.4% (n=1028) | - (n=0) | 7 / 18 |
| Released augmented MOD, regrouped by photo | 44 | 3629 / 741 | 63.8% (53-73) | 0.631 | - (n=0) | 63.8% (n=741) | 5 / 16 |
| Our group split v1 (501 original photos) | 44 | 351 / 74 | 50.0% (39-61) | 0.505 | - (n=0) | 50.0% (n=74) | 7 / 12 |

Mean over seeds: Released augmented MOD, its own folders (as published) 98.0%; Released augmented MOD, regrouped by photo 63.9%; Our group split v1 (501 original photos) 50.9%
Gap, release's folders minus regrouped: +34.0 points (paper's figure 99.51%).
Gap per seed (points): seed 42 +38.0, seed 43 +29.6, seed 44 +34.5.
