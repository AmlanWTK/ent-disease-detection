# Architecture x seed sweep: is the leak gap one network's quirk?

One recipe for every run: AdamW, lr 3e-4 (new last layer) / 3e-5 (pretrained body), up to 30 epochs, early stop on val macro F1, 7 classes, single network, no TTA. 224 px (InceptionResNetV2: 299 px).
Cells: mean ± SD over seeds (min-max). Per-run 95% intervals (bootstrap over test photos) are in `sweep.json`.

## Test accuracy

| Network | Released augmented MOD, its own folders (as published) | Released augmented MOD, regrouped by split v1c (copies corrected) | Our group split v1c (501 photos, verified copies kept together) | Seeds |
|---|---|---|---|---|
| DINOv2-base (self-supervised ViT-B/14) | 99.6 ± 0.1% (99.5-99.7) | 62.8 ± 2.5% (61.2-65.6) | - | 3 |
| ViT-B/16 (ImageNet) | 99.5 ± 0.1% (99.3-99.6) | 59.1 ± 3.1% (55.7-61.8) | - | 3 |
| ResNet-50 (ImageNet) | 98.7 ± 0.1% (98.6-98.8) | - | - | 3 |
| InceptionResNetV2 (ImageNet, 299 px) | 98.0 ± 0.3% (97.7-98.2) | - | - | 3 |

## Test macro F1

| Network | Released augmented MOD, its own folders (as published) | Released augmented MOD, regrouped by split v1c (copies corrected) | Our group split v1c (501 photos, verified copies kept together) |
|---|---|---|---|
| DINOv2-base (self-supervised ViT-B/14) | 0.996 ± 0.001 | 0.618 ± 0.029 | - |
| ViT-B/16 (ImageNet) | 0.995 ± 0.001 | 0.580 ± 0.038 | - |
| ResNet-50 (ImageNet) | 0.987 ± 0.001 | - | - |
| InceptionResNetV2 (ImageNet, 299 px) | 0.981 ± 0.002 | - | - |

## Runs

| Run | Train / test images | Test photos | Accuracy (95% CI) | Macro F1 | Test images with a copy in training | Best epoch | Minutes | GPU peak (GB) |
|---|---|---|---|---|---|---|---|---|
| rel_shipped_dinov2_base_s42 | 3087 / 1028 | 452 | 99.6% (99-100) | 0.996 | 1028 of 1028 | 27 | 22.6 | - |
| rel_shipped_dinov2_base_s43 | 3087 / 1028 | 452 | 99.5% (99-100) | 0.995 | 1028 of 1028 | 11 | 15.8 | - |
| rel_shipped_dinov2_base_s44 | 3087 / 1028 | 452 | 99.7% (99-100) | 0.997 | 1028 of 1028 | 18 | 15.9 | 1.68 |
| rel_shipped_vit_b_16_s42 | 3087 / 1028 | 452 | 99.6% (99-100) | 0.996 | 1028 of 1028 | 24 | 10.6 | 1.64 |
| rel_shipped_vit_b_16_s43 | 3087 / 1028 | 452 | 99.3% (98-100) | 0.993 | 1028 of 1028 | 16 | 8.5 | 1.64 |
| rel_shipped_vit_b_16_s44 | 3087 / 1028 | 452 | 99.5% (99-100) | 0.995 | 1028 of 1028 | 19 | 10.4 | 1.64 |
| rel_shipped_resnet50_s42 | 3087 / 1028 | 452 | 98.8% (98-100) | 0.989 | 1028 of 1028 | 27 | 6.1 | 1.68 |
| rel_shipped_resnet50_s43 | 3087 / 1028 | 452 | 98.6% (98-99) | 0.987 | 1028 of 1028 | 22 | 5.8 | 1.68 |
| rel_shipped_resnet50_s44 | 3087 / 1028 | 452 | 98.6% (98-100) | 0.986 | 1028 of 1028 | 23 | 5.8 | 1.68 |
| rel_shipped_inception_resnet_v2_s42 | 3087 / 1028 | 452 | 97.7% (96-99) | 0.978 | 1028 of 1028 | 17 | 13.0 | 3.67 |
| rel_shipped_inception_resnet_v2_s43 | 3087 / 1028 | 452 | 98.2% (97-99) | 0.982 | 1028 of 1028 | 13 | 10.0 | 3.67 |
| rel_shipped_inception_resnet_v2_s44 | 3087 / 1028 | 452 | 98.0% (97-99) | 0.982 | 1028 of 1028 | 23 | 14.5 | 3.67 |
| rel_v1c_dinov2_base_s42 | 3761 / 623 | 61 | 61.5% (49-73) | 0.593 | 0 of 623 | 21 | 32.3 | 1.68 |
| rel_v1c_dinov2_base_s43 | 3761 / 623 | 61 | 65.6% (54-76) | 0.650 | 0 of 623 | 13 | 11.4 | 1.68 |
| rel_v1c_dinov2_base_s44 | 3761 / 623 | 61 | 61.2% (49-73) | 0.610 | 0 of 623 | 15 | 11.5 | 1.68 |
| rel_v1c_vit_b_16_s42 | 3761 / 623 | 61 | 61.8% (51-72) | 0.618 | 0 of 623 | 28 | 28.1 | 1.64 |
| rel_v1c_vit_b_16_s43 | 3761 / 623 | 61 | 55.7% (44-66) | 0.541 | 0 of 623 | 4 | 5.7 | 1.64 |
| rel_v1c_vit_b_16_s44 | 3761 / 623 | 61 | 59.9% (48-71) | 0.582 | 0 of 623 | 11 | 21.5 | 1.64 |
