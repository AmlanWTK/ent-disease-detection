# The dataset authors' recipe on leaky and leak-free splits

Rashid et al. (2024) report 99.51% with InceptionResNetV2 on their release's own folders. Same recipe here (InceptionResNetV2, 224 px, 1/255 input, Keras augmentation, Adam 1e-4, batch 4, up to 50 epochs, early stop on val_loss with patience 10, best-val-accuracy checkpoint). Intervals resample test photographs.

| Split | Seed | Train / test images | Test accuracy (95% CI) | Macro F1 | Acc. on test images with a copy in training | Acc. on the rest | Best epoch / run |
|---|---|---|---|---|---|---|---|
| Released augmented MOD, its own folders (as published) | 42 | 3087 / 1028 | 99.1% (98-100) | 0.991 | 99.1% (n=1028) | - (n=0) | 28 / 39 |
| Released augmented MOD, its own folders (as published) | 43 | 3087 / 1028 | 96.4% (95-98) | 0.966 | 96.4% (n=1028) | - (n=0) | 7 / 17 |
| Released augmented MOD, its own folders (as published) | 44 | 3087 / 1028 | 98.4% (97-99) | 0.983 | 98.4% (n=1028) | - (n=0) | 7 / 18 |

Mean over seeds: Released augmented MOD, its own folders (as published) 98.0%
