# Model results (auto-generated)

Made by `python scripts/model_results.py` from each `models/*/metrics.json`. Do not edit by hand.
Why each model was trained and what we learned: see [MODEL_LOG.md](MODEL_LOG.md).

Last updated: 2026-12-07 23:54

## Best models (used by the live demo)

- Disease: **mouth_mod_v9_dinov2_base_x10** (test macro F1 80.6% with cancer boost x1.405)
- Bleeding: **bleeding_v5_mouth640** (WCE test: 81.4% of bleeding frames caught, 100.0% of clean frames OK; alarm conf 0.29)

## Disease classifiers

Same 74 test images for every version (leakage-free split v1). CV = cross-validation over the train+val images (only for ensembles; more reliable than 74 test images).

| Version | Trained | Network | Models | Tricks | Classes | Test accuracy (95% CI) | Test macro F1 (95% CI) | CV macro F1 | Note |
|---|---|---|---|---|---|---|---|---|---|
| mouth_mod_v1 | 2026-11-29 10:05 | mobilenet_v3_large @ 224px | 1 | endoscope-aug | 7 | 62.2% | 60.4% | - |  |
| mouth_mod_v3_ensemble | 2026-11-29 15:51 | efficientnet_b0 @ 320px | 5 | endoscope-aug, two-stage 2, mix 0.5, flip-TTA | 6 | 68.9% (58-80) | 67.2% (55-77) | 71.8% | ensemble + B0@320 + two-stage + mix + TTA against overfitting |
| mouth_mod_v4_ensemble | 2026-11-29 19:43 | mobilenet_v3_large @ 224px | 5 | endoscope-aug, flip-TTA | 6 | 70.3% (59-80) | 69.7% (58-79) | 73.0% | v2 recipe + 5-model ensemble + TTA (keep only what helped in v3) |
| mouth_mod_v2_cancer_merged | 2026-11-30 09:10 | mobilenet_v3_large @ 224px | 1 | endoscope-aug | 6 | 73.0% | 72.5% | - |  |
| mouth_mod_v5_dinov2 | 2026-11-30 09:47 | dinov2_small @ 224px | 5 | endoscope-aug, flip-TTA | 6 | 78.4% (69-88) | 77.3% (66-86) | 77.4% | v4 recipe with DINOv2-small instead of MobileNetV3 (stronger pretrained features) |
| mouth_mod_v6_external | 2026-11-30 10:56 | dinov2_small @ 224px | 5 | endoscope-aug, flip-TTA, +628 external photos | 6 | 74.3% (64-84) | 70.7% (59-80) | 68.5% | v5 recipe (DINOv2) + external photos (train only) |
| mouth_mod_v7_dinov2_base | 2026-11-30 11:06 | dinov2_base @ 224px | 5 | endoscope-aug, flip-TTA | 6 | 81.1% (72-89) | 81.8% (71-89) | 80.0% | v5 recipe with DINOv2-base (86M) instead of DINOv2-small (22M) |
| mouth_mod_v8_dinov2_base_336 | 2026-11-30 12:10 | dinov2_base @ 336px | 5 | endoscope-aug, flip-TTA | 6 | 78.4% (69-88) | 78.7% (68-88) | 80.2% | v7 recipe at 336 px instead of 224 px (finer lesion texture) |
| mouth_mod_v9_dinov2_base_x10 | 2026-12-01 10:27 | dinov2_base @ 224px | 10 | endoscope-aug, flip-TTA | 6 | 79.7% (70-89) | 80.9% (70-89) | 82.5% | v7 recipe as a 10-model ensemble (5 folds x 2 repeats with reshuffled folds) |

## Bleeding detectors

WCE columns: the same 369 WCEBleedGen test frames for every version. Mouth column: test frames from added mouth sources (e.g. Roboflow BleedingGum), only for detectors trained with them.

| Version | Trained | Start weights | Epochs | mAP@0.5 | Alarm conf | Bleeding frames caught (WCE) | Clean frames OK (WCE) | Mouth frames: caught / clean OK | Note |
|---|---|---|---|---|---|---|---|---|---|
| bleeding_v1 | 2026-11-29 13:08 | yolo11n.pt | ? | 0.499 | 0.35 | 61.9% (120/194) | 98.9% (173/175) | - |  |
| bleeding_v2 | 2026-11-29 17:35 | bleeding_v1/best.pt | 60 | 0.524 | 0.13 | 91.8% (178/194) | 93.1% (163/175) | - | continued from v1 (mAP still rising) + tuned alarm |
| bleeding_v3_mouth | 2026-12-01 12:00 | bleeding_v2/best.pt | 60 | 0.520 | 0.06 | 98.5% (191/194) | 86.9% (152/175) | 0.0% / 99.0% (199 frames) | fine-tuned from v2 on WCEBleedGen + Roboflow mouth bleeding photos (WCE splits unchanged) |
| bleeding_v4_mouth | 2026-12-01 12:31 | bleeding_v2/best.pt | 60 | 0.483 | 0.05 | 100.0% (194/194) | 90.9% (159/175) | 18.8% / 94.5% (199 frames) | v3 idea with mouth bleeding boxes actually imported (polygon labels -> boxes); WCE splits unchanged |
| bleeding_v5_mouth640 | 2026-12-01 13:08 | bleeding_v4_mouth/best.pt | 60 | 0.487 | 0.29 | 81.4% (158/194) | 100.0% (175/175) | 62.5% / 95.1% (199 frames) | v4 at 640 px, mouth bleeding photos x5, alarm tuned on mouth val photos |

## Cancer boost (tune_cancer.py)

Cancer probability x weight, so fewer cancers are missed. Weight chosen without the test images; test numbers before -> after.

| Version | Weight | Chosen on | Test cancer recall | Cancer precision | Non-cancer called cancer | Test macro F1 |
|---|---|---|---|---|---|---|
| mouth_mod_v2_cancer_merged | 4.621 | val split (76 images) | 65.0% -> **85.0%** (17/20) | 92.9% -> 63.0% | 1 -> 10 | 72.5% -> 68.4% |
| mouth_mod_v4_ensemble | 4.621 | out-of-fold predictions on train+val (427 images) | 55.0% -> **85.0%** (17/20) | 91.7% -> 65.4% | 1 -> 9 | 69.7% -> 74.9% |
| mouth_mod_v5_dinov2 | 1.185 | out-of-fold predictions on train+val (427 images) | 75.0% -> **80.0%** (16/20) | 71.4% -> 66.7% | 6 -> 8 | 77.3% -> 77.7% |
| mouth_mod_v6_external | 1.666 | out-of-fold predictions on train+val (427 images) | 80.0% -> **90.0%** (18/20) | 69.6% -> 62.1% | 7 -> 11 | 70.7% -> 71.0% |
| mouth_mod_v7_dinov2_base | 1.405 | out-of-fold predictions on train+val (427 images) | 80.0% -> **80.0%** (16/20) | 72.7% -> 69.6% | 6 -> 7 | 81.8% -> 80.5% |
| mouth_mod_v8_dinov2_base_336 | 1.291 | out-of-fold predictions on train+val (427 images) | 80.0% -> **80.0%** (16/20) | 69.6% -> 64.0% | 7 -> 9 | 78.7% -> 79.5% |
| mouth_mod_v9_dinov2_base_x10 | 1.405 | out-of-fold predictions on train+val (427 images, each averaged over 2 members) | 75.0% -> **80.0%** (16/20) | 68.2% -> 66.7% | 7 -> 8 | 80.9% -> 80.6% |

### What each part adds: mouth_mod_v3_ensemble

| Variant | Accuracy | Macro F1 |
|---|---|---|
| one model | 64.9% | 64.1% |
| one model + flip TTA | 64.9% | 63.5% |
| 5-model ensemble | 67.6% | 66.3% |
| 5-model ensemble + flip TTA | 68.9% | 67.2% |

### What each part adds: mouth_mod_v4_ensemble

| Variant | Accuracy | Macro F1 |
|---|---|---|
| one model | 67.6% | 67.4% |
| one model + flip TTA | 66.2% | 65.5% |
| 5-model ensemble | 68.9% | 68.5% |
| 5-model ensemble + flip TTA | 70.3% | 69.7% |

### What each part adds: mouth_mod_v5_dinov2

| Variant | Accuracy | Macro F1 |
|---|---|---|
| one model | 67.6% | 64.8% |
| one model + flip TTA | 68.9% | 67.2% |
| 5-model ensemble | 77.0% | 74.8% |
| 5-model ensemble + flip TTA | 78.4% | 77.3% |

### What each part adds: mouth_mod_v6_external

| Variant | Accuracy | Macro F1 |
|---|---|---|
| one model | 73.0% | 66.1% |
| one model + flip TTA | 71.6% | 65.1% |
| 5-model ensemble | 75.7% | 74.0% |
| 5-model ensemble + flip TTA | 74.3% | 70.7% |

### What each part adds: mouth_mod_v7_dinov2_base

| Variant | Accuracy | Macro F1 |
|---|---|---|
| one model | 75.7% | 77.2% |
| one model + flip TTA | 75.7% | 76.8% |
| 5-model ensemble | 82.4% | 83.7% |
| 5-model ensemble + flip TTA | 81.1% | 81.8% |

### What each part adds: mouth_mod_v8_dinov2_base_336

| Variant | Accuracy | Macro F1 |
|---|---|---|
| one model | 74.3% | 75.4% |
| one model + flip TTA | 75.7% | 76.9% |
| 5-model ensemble | 77.0% | 78.6% |
| 5-model ensemble + flip TTA | 78.4% | 78.7% |

### What each part adds: mouth_mod_v9_dinov2_base_x10

| Variant | Accuracy | Macro F1 |
|---|---|---|
| one model | 68.9% | 69.2% |
| one model + flip TTA | 73.0% | 73.5% |
| 5-model ensemble (repeat 1) | 78.4% | 80.0% |
| 5-model ensemble (repeat 1) + flip TTA | 79.7% | 80.9% |
| 10-model ensemble | 79.7% | 80.4% |
| 10-model ensemble + flip TTA | 79.7% | 80.9% |
