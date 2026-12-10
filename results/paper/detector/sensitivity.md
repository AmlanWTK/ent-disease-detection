# Sensitivity analysis: test photographs with a copy in training or validation removed

Copy groups among the 501 photographs: 30 (72 photos), from the eye check and the SIFT-verified pairs. Group split v1: 12 of 74 test photographs have a copy in training or validation.

## Group split v1

| Predictions | Accuracy, all 74 (95% CI) | Accuracy, clean (95% CI) | Change | Macro F1, all | Macro F1, clean |
|---|---|---|---|---|---|
| mouth_mod_v1 | 62.2% (51-73) | 56.5% (44-68) (n=62) | -5.7 | 0.604 | 0.552 |
| mouth_mod_v2_cancer_merged | 73.0% (62-82) | 67.7% (56-79) (n=62) | -5.2 | 0.725 | 0.663 |
| mouth_mod_v3_ensemble | 68.9% (58-80) | 62.9% (52-74) (n=62) | -6.0 | 0.672 | 0.589 |
| mouth_mod_v4_ensemble | 70.3% (59-80) | 64.5% (53-76) (n=62) | -5.8 | 0.696 | 0.622 |
| mouth_mod_v5_dinov2 | 78.4% (69-88) | 74.2% (63-85) (n=62) | -4.2 | 0.774 | 0.714 |
| mouth_mod_v6_external | 74.3% (64-84) | 72.6% (61-84) (n=62) | -1.7 | 0.706 | 0.670 |
| mouth_mod_v7_dinov2_base | 81.1% (72-89) | 77.4% (66-87) (n=62) | -3.7 | 0.818 | 0.774 |
| mouth_mod_v8_dinov2_base_336 | 78.4% (69-88) | 74.2% (63-84) (n=62) | -4.2 | 0.787 | 0.721 |
| mouth_mod_v9_dinov2_base_x10 | 79.7% (70-89) | 75.8% (65-85) (n=62) | -3.9 | 0.809 | 0.764 |
| paper_leak_honest_6cls | 74.3% (64-84) | 71.0% (60-82) (n=62) | -3.4 | 0.732 | 0.667 |
| paper_leak_honest_7cls | 74.3% (64-84) | 69.4% (58-79) (n=62) | -5.0 | 0.745 | 0.693 |
| sweep_honest_dinov2_base_s42 | 74.3% (64-84) | 69.4% (58-79) (n=62) | -5.0 | 0.745 | 0.693 |
| sweep_honest_dinov2_base_s43 | 63.5% (53-74) | 56.5% (44-68) (n=62) | -7.1 | 0.627 | 0.563 |
| sweep_honest_dinov2_base_s44 | 67.6% (57-78) | 61.3% (50-73) (n=62) | -6.3 | 0.679 | 0.619 |
| sweep_honest_inception_resnet_v2_s42 | 55.4% (43-68) | 51.6% (40-63) (n=62) | -3.8 | 0.543 | 0.471 |
| sweep_honest_inception_resnet_v2_s43 | 55.4% (45-66) | 51.6% (39-63) (n=62) | -3.8 | 0.550 | 0.510 |
| sweep_honest_inception_resnet_v2_s44 | 59.5% (49-70) | 56.5% (44-68) (n=62) | -3.0 | 0.586 | 0.547 |
| sweep_honest_resnet50_s42 | 52.7% (42-65) | 46.8% (35-58) (n=62) | -5.9 | 0.517 | 0.450 |
| sweep_honest_resnet50_s43 | 55.4% (45-68) | 51.6% (39-63) (n=62) | -3.8 | 0.554 | 0.518 |
| sweep_honest_resnet50_s44 | 51.4% (39-64) | 45.2% (32-56) (n=62) | -6.2 | 0.510 | 0.438 |
| sweep_honest_vit_b_16_s42 | 64.9% (54-76) | 59.7% (47-71) (n=62) | -5.2 | 0.628 | 0.570 |
| sweep_honest_vit_b_16_s43 | 66.2% (55-76) | 61.3% (48-73) (n=62) | -4.9 | 0.642 | 0.595 |
| sweep_honest_vit_b_16_s44 | 63.5% (53-74) | 59.7% (47-71) (n=62) | -3.8 | 0.619 | 0.584 |

## Released augmented MOD regrouped by photograph (rel_v1)

84 of 741 test images (8 source photographs of 72) have a copy of their photograph among the training images. Intervals resample source photographs.

| Predictions | Accuracy, all (95% CI) | Accuracy, clean (95% CI) | Change | Macro F1, all | Macro F1, clean |
|---|---|---|---|---|---|
| paper_leak_rel_v1_6cls | 73.3% (64-82) | 69.9% (60-79) (n=657) | -3.4 | 0.728 | 0.685 |
| paper_leak_rel_v1_7cls | 70.6% (61-80) | 66.8% (56-77) (n=657) | -3.8 | 0.712 | 0.666 |
| sweep_rel_v1_dinov2_base_s42 | 70.6% (61-80) | 66.8% (56-77) (n=657) | -3.8 | 0.712 | 0.666 |
| sweep_rel_v1_dinov2_base_s43 | 66.3% (55-76) | 63.3% (52-74) (n=657) | -2.9 | 0.650 | 0.608 |
| sweep_rel_v1_dinov2_base_s44 | 72.1% (62-81) | 68.5% (58-79) (n=657) | -3.6 | 0.719 | 0.671 |
| sweep_rel_v1_inception_resnet_v2_s42 | 58.3% (49-68) | 53.4% (43-63) (n=657) | -4.9 | 0.577 | 0.511 |
| sweep_rel_v1_inception_resnet_v2_s43 | 60.1% (50-69) | 55.7% (45-67) (n=657) | -4.3 | 0.596 | 0.528 |
| sweep_rel_v1_inception_resnet_v2_s44 | 61.3% (52-70) | 57.4% (47-66) (n=657) | -3.9 | 0.613 | 0.568 |
| sweep_rel_v1_resnet50_s42 | 60.2% (49-71) | 55.3% (43-66) (n=657) | -4.9 | 0.591 | 0.527 |
| sweep_rel_v1_resnet50_s43 | 62.6% (52-73) | 57.8% (46-69) (n=657) | -4.8 | 0.613 | 0.552 |
| sweep_rel_v1_resnet50_s44 | 55.1% (45-65) | 51.9% (41-63) (n=657) | -3.2 | 0.542 | 0.502 |
| sweep_rel_v1_vit_b_16_s42 | 65.5% (55-75) | 61.0% (50-72) (n=657) | -4.4 | 0.654 | 0.593 |
| sweep_rel_v1_vit_b_16_s43 | 66.7% (56-76) | 62.4% (52-74) (n=657) | -4.3 | 0.652 | 0.603 |
| sweep_rel_v1_vit_b_16_s44 | 66.7% (57-76) | 62.4% (52-73) (n=657) | -4.3 | 0.656 | 0.605 |

Copied test photographs of split v1:

- Testing/CaS/_400.jpg
- Testing/CaS/_403.jpg
- Testing/OC/_403.jpg
- Testing/OT/_401.jpg
- Testing/OT/_404.jpg
- Training/CaS/_409.jpg
- Training/CaS/_421.jpg
- Training/CaS/_428.jpg
- Training/CoS/_400.jpg
- Training/Gum/_426.jpg
- Validation/CoS/_400.jpg
- Validation/OT/_406.jpg
