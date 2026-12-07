# Archived results (auto-generated)

Written by `python scripts/archive_results.py` on 2026-12-07 15:43. Do not edit by hand.
Raw files per version: `results/models/<version>/` (test_report.txt, metrics.json, ...).
Why each version was made and what changed: [docs/VERSION_CHANGES.md](../docs/VERSION_CHANGES.md) and [docs/MODEL_LOG.md](../docs/MODEL_LOG.md).

Live demo uses: `models\mouth_mod_v9_dinov2_base_x10\best.pt`, `models\bleeding_v5_mouth640\best.pt`

| Trained | Version | Task | Git commit | Headline numbers | Note |
|---|---|---|---|---|---|
| 2026-11-29 15:51 | mouth_mod_v3_ensemble | disease | c0733f4 | test acc 68.9%, macro F1 0.6724, CV macro F1 0.7178 | ensemble + B0@320 + two-stage + mix + TTA against overfitting |
| 2026-11-29 17:35 | bleeding_v2 | bleeding | c0733f4 | WCE: 91.8% bleeding caught, 93.1% clean OK; mAP@0.5 0.524; alarm conf 0.13 | continued from v1 (mAP still rising) + tuned alarm |
| 2026-11-29 19:43 | mouth_mod_v4_ensemble | disease | 3948e78 | test acc 70.3%, macro F1 0.6965, CV macro F1 0.7295; with cancer boost x4.621: acc 75.7%, macro F1 0.7491, cancer 17/20 | v2 recipe + 5-model ensemble + TTA (keep only what helped in v3) |
| 2026-11-30 09:47 | mouth_mod_v5_dinov2 | disease | f39882f | test acc 78.4%, macro F1 0.7735, CV macro F1 0.7737; with cancer boost x1.185: acc 78.4%, macro F1 0.7774, cancer 16/20 | v4 recipe with DINOv2-small instead of MobileNetV3 (stronger pretrained features) |
| 2026-11-30 10:56 | mouth_mod_v6_external | disease | 26ecb4b | test acc 74.3%, macro F1 0.7065, CV macro F1 0.6847; with cancer boost x1.666: acc 74.3%, macro F1 0.7097, cancer 18/20 | v5 recipe (DINOv2) + external photos (train only) |
| 2026-11-30 11:06 | mouth_mod_v7_dinov2_base | disease | 26ecb4b | test acc 81.1%, macro F1 0.8184, CV macro F1 0.8004; with cancer boost x1.405: acc 79.7%, macro F1 0.805, cancer 16/20 | v5 recipe with DINOv2-base (86M) instead of DINOv2-small (22M) |
| 2026-11-30 12:10 | mouth_mod_v8_dinov2_base_336 | disease | dd4915a | test acc 78.4%, macro F1 0.787, CV macro F1 0.802; with cancer boost x1.291: acc 78.4%, macro F1 0.7952, cancer 16/20 | v7 recipe at 336 px instead of 224 px (finer lesion texture) |
| 2026-12-01 10:27 | mouth_mod_v9_dinov2_base_x10 | disease | a0f87c8 | test acc 79.7%, macro F1 0.8094, CV macro F1 0.8246; with cancer boost x1.405: acc 79.7%, macro F1 0.8064, cancer 16/20 | v7 recipe as a 10-model ensemble (5 folds x 2 repeats with reshuffled folds) |
| 2026-12-01 12:00 | bleeding_v3_mouth | bleeding | ca7268e | WCE: 98.5% bleeding caught, 86.9% clean OK; mAP@0.5 0.520; alarm conf 0.06; mouth: 0/0 bleeding caught, 99.0% clean OK | fine-tuned from v2 on WCEBleedGen + Roboflow mouth bleeding photos (WCE splits unchanged) |
| 2026-12-01 12:31 | bleeding_v4_mouth | bleeding | b4ea280 | WCE: 100.0% bleeding caught, 90.9% clean OK; mAP@0.5 0.483; alarm conf 0.05; mouth: 3/16 bleeding caught, 94.5% clean OK | v3 idea with mouth bleeding boxes actually imported (polygon labels -> boxes); WCE splits unchanged |
| 2026-12-01 13:08 | bleeding_v5_mouth640 | bleeding | 0c12193 | WCE: 81.4% bleeding caught, 100.0% clean OK; mAP@0.5 0.487; alarm conf 0.29; mouth: 10/16 bleeding caught, 95.1% clean OK | v4 at 640 px, mouth bleeding photos x5, alarm tuned on mouth val photos |
| ? | bleeding_v1 | bleeding |  | WCE: 61.9% bleeding caught, 98.9% clean OK; mAP@0.5 0.499; alarm conf None |  |
| ? | mouth_mod_v1 | disease |  | test acc 62.2%, macro F1 0.604 |  |
| ? | mouth_mod_v2_cancer_merged | disease |  | test acc 73.0%, macro F1 0.725; with cancer boost x4.621: acc 70.3%, macro F1 0.684, cancer 17/20 |  |
