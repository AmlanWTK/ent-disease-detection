# Architecture x seed sweep: is the leak gap one network's quirk?

One recipe for every run: AdamW, lr 3e-4 (new last layer) / 3e-5 (pretrained body), up to 30 epochs, early stop on val macro F1, 7 classes, single network, no TTA. 224 px (InceptionResNetV2: 299 px).
Cells: mean ± SD over seeds (min-max). Per-run 95% intervals (bootstrap over test photos) are in `sweep.json`.

## Test accuracy

| Network | Released augmented MOD, its own folders (as published) | Released augmented MOD, regrouped by photo | Our group split v1 (501 original photos) | Seeds |
|---|---|---|---|---|
| DINOv2-base (self-supervised ViT-B/14) | 99.6 ± 0.1% (99.5-99.7) | 69.6 ± 3.0% (66.3-72.1) | 68.5 ± 5.5% (63.5-74.3) | 3 |
| ViT-B/16 (ImageNet) | 99.5 ± 0.1% (99.3-99.6) | 66.3 ± 0.7% (65.5-66.7) | 64.9 ± 1.4% (63.5-66.2) | 3 |
| ResNet-50 (ImageNet) | 98.7 ± 0.1% (98.6-98.8) | 59.3 ± 3.9% (55.1-62.6) | 53.2 ± 2.1% (51.3-55.4) | 3 |
| InceptionResNetV2 (ImageNet, 299 px) | 98.0 ± 0.3% (97.7-98.2) | 59.9 ± 1.5% (58.3-61.3) | 56.8 ± 2.3% (55.4-59.5) | 3 |

## Test macro F1

| Network | Released augmented MOD, its own folders (as published) | Released augmented MOD, regrouped by photo | Our group split v1 (501 original photos) |
|---|---|---|---|
| DINOv2-base (self-supervised ViT-B/14) | 0.996 ± 0.001 | 0.694 ± 0.038 | 0.684 ± 0.059 |
| ViT-B/16 (ImageNet) | 0.995 ± 0.001 | 0.654 ± 0.002 | 0.630 ± 0.012 |
| ResNet-50 (ImageNet) | 0.987 ± 0.001 | 0.582 ± 0.036 | 0.527 ± 0.023 |
| InceptionResNetV2 (ImageNet, 299 px) | 0.981 ± 0.002 | 0.595 ± 0.018 | 0.560 ± 0.023 |

## Leak gap: released folders minus regrouped by photo (same network, same seed)

| Network | Gap per seed (points) | Mean gap | Smallest gap |
|---|---|---|---|
| DINOv2-base (self-supervised ViT-B/14) | s42: +29.0, s43: +33.2, s44: +27.6 | **+30.0** | +27.6 |
| ViT-B/16 (ImageNet) | s42: +34.2, s43: +32.6, s44: +32.8 | **+33.2** | +32.6 |
| ResNet-50 (ImageNet) | s42: +38.6, s43: +36.0, s44: +43.6 | **+39.4** | +36.0 |
| InceptionResNetV2 (ImageNet, 299 px) | s42: +39.4, s43: +38.1, s44: +36.8 | **+38.1** | +36.8 |

Over all 12 network x seed pairs: gap +27.6 to +43.6 points (mean +35.2).

## Honest split (74 test photos)

Mean accuracy per network: DINOv2-base 68.5%, ViT-B/16 64.9%, ResNet-50 53.2%, InceptionResNetV2 56.8%.
Seed-to-seed SD within one network: 1.4-5.5 points, which is the noise floor for any comparison of networks on this test set.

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
| rel_v1_dinov2_base_s42 | 3629 / 741 | 72 | 70.6% (61-80) | 0.712 | 0 of 741 | 22 | 16.4 | - |
| rel_v1_dinov2_base_s43 | 3629 / 741 | 72 | 66.3% (55-76) | 0.650 | 0 of 741 | 2 | 6.3 | 1.68 |
| rel_v1_dinov2_base_s44 | 3629 / 741 | 72 | 72.1% (62-81) | 0.719 | 0 of 741 | 20 | 35.6 | 1.68 |
| rel_v1_vit_b_16_s42 | 3629 / 741 | 72 | 65.5% (55-75) | 0.654 | 0 of 741 | 6 | 6.3 | 1.64 |
| rel_v1_vit_b_16_s43 | 3629 / 741 | 72 | 66.7% (56-76) | 0.652 | 0 of 741 | 8 | 6.9 | 1.64 |
| rel_v1_vit_b_16_s44 | 3629 / 741 | 72 | 66.7% (57-76) | 0.656 | 0 of 741 | 14 | 8.9 | 1.64 |
| rel_v1_resnet50_s42 | 3629 / 741 | 72 | 60.2% (49-71) | 0.591 | 0 of 741 | 10 | 10.1 | 1.68 |
| rel_v1_resnet50_s43 | 3629 / 741 | 72 | 62.6% (52-73) | 0.613 | 0 of 741 | 19 | 10.5 | 1.68 |
| rel_v1_resnet50_s44 | 3629 / 741 | 72 | 55.1% (45-65) | 0.542 | 0 of 741 | 4 | 5.4 | 1.68 |
| rel_v1_inception_resnet_v2_s42 | 3629 / 741 | 72 | 58.3% (49-68) | 0.577 | 0 of 741 | 5 | 156.6 | 3.67 |
| rel_v1_inception_resnet_v2_s43 | 3629 / 741 | 72 | 60.1% (50-69) | 0.596 | 0 of 741 | 11 | 13.6 | 3.67 |
| rel_v1_inception_resnet_v2_s44 | 3629 / 741 | 72 | 61.3% (52-70) | 0.613 | 0 of 741 | 4 | 7.1 | 3.67 |
| honest_dinov2_base_s42 | 351 / 74 | 74 | 74.3% (64-84) | 0.745 | 0 of 74 | 20 | 5.8 | - |
| honest_dinov2_base_s43 | 351 / 74 | 74 | 63.5% (53-74) | 0.627 | 0 of 74 | 23 | 3.7 | 1.68 |
| honest_dinov2_base_s44 | 351 / 74 | 74 | 67.6% (57-78) | 0.679 | 0 of 74 | 15 | 1.8 | 1.68 |
| honest_vit_b_16_s42 | 351 / 74 | 74 | 64.9% (54-76) | 0.628 | 0 of 74 | 17 | 1.8 | 1.64 |
| honest_vit_b_16_s43 | 351 / 74 | 74 | 66.2% (55-76) | 0.642 | 0 of 74 | 12 | 1.5 | 1.64 |
| honest_vit_b_16_s44 | 351 / 74 | 74 | 63.5% (53-74) | 0.619 | 0 of 74 | 11 | 1.4 | 1.64 |
| honest_resnet50_s42 | 351 / 74 | 74 | 52.7% (42-65) | 0.517 | 0 of 74 | 22 | 1.6 | 1.68 |
| honest_resnet50_s43 | 351 / 74 | 74 | 55.4% (45-68) | 0.554 | 0 of 74 | 28 | 1.6 | 1.68 |
| honest_resnet50_s44 | 351 / 74 | 74 | 51.3% (39-64) | 0.510 | 0 of 74 | 27 | 1.6 | 1.68 |
| honest_inception_resnet_v2_s42 | 351 / 74 | 74 | 55.4% (43-68) | 0.543 | 0 of 74 | 26 | 2.9 | 3.67 |
| honest_inception_resnet_v2_s43 | 351 / 74 | 74 | 55.4% (45-66) | 0.550 | 0 of 74 | 29 | 2.9 | 3.67 |
| honest_inception_resnet_v2_s44 | 351 / 74 | 74 | 59.5% (49-70) | 0.586 | 0 of 74 | 19 | 2.7 | 3.67 |
