# Version changes: what changed from one model to the next

A short map of every experiment: which version it was built from, the **one thing** that changed, the numbers
before → after, and the verdict. Full reasoning and per-class tables: [MODEL_LOG.md](MODEL_LOG.md).
Raw result files of every version (test reports, metrics, cancer-boost reports): `results/models/<version>/`,
index in [results/INDEX.md](../results/INDEX.md) (copied by `run_mouth.bat` after each run).

**Rules that keep the numbers comparable**
- Disease: always the **same 74 test photos** (leakage-free split v1, copies of a photo never cross splits).
  "CV" = cross-validation over the other 427 photos (5 folds, same folds every time): more reliable than 74 photos.
- Bleeding: always the **same 369 WCEBleedGen test frames**. From v3 on, also 199 Roboflow mouth photos (16 with bleeding).
- A new version never overwrites an old folder.

## Disease classifier (mouth photos, Kaggle MOD)

Test = 74 photos. F1 = macro F1 (average over classes). "Boost" = cancer probability × weight (more cancers caught).

| Version | Built from | What changed | Test acc | Test F1 | CV F1 | Verdict |
|---|---|---|---|---|---|---|
| v1 | - | Baseline: MobileNetV3, 224 px, one model, 7 classes | 62.2% | 0.604 | - | baseline |
| v2 | v1 | Mouth cancer + oral cancer merged into one "cancer" class (6 classes) | 73.0% | 0.725 | - | **better** (+10.8 acc) |
| v3 | v2 | 5-model ensemble + EfficientNet-B0 at 320 px + two-stage training + MixUp/CutMix + flip TTA | 68.9% | 0.672 | 0.718 | worse (too many changes at once) |
| v4 | v2 | Only the parts of v3 that helped: v2 recipe as a 5-model ensemble + flip TTA | 70.3% | 0.696 | 0.730 | not better on test, better CV |
| v4 + boost | v4 | Cancer boost ×4.62 (tuned without test photos) | 75.7% | 0.749 | - | **better**: cancer recall 55% → 85% |
| v5 | v4 | Network: MobileNetV3 → DINOv2-small (stronger pretrained features); boost ×1.19 | 78.4% | 0.777 | 0.774 | **better** (+4.4 CV) |
| v6 | v5 | + 628 external photos (471 thrush crops, 157 cancer), training only | 74.3% | 0.706 | 0.685 | worse: thrush recall 22% (source shortcut) |
| v7 | v5 | Network: DINOv2-small → DINOv2-base; boost ×1.41 | 79.7% | 0.805 | 0.800 | **better** (+2.6 CV) |
| v8 | v7 | Input 224 → 336 px; boost ×1.29 | 78.4% | 0.795 | 0.802 | no gain (memorises more), 2.25× slower |
| **v9** | v7 | 5 → 10 models (5 folds × 2 repeats); boost ×1.405 | 79.7% | 0.806 | **0.825** | **better** (+2.5 CV), test tie. **In use** |
| v10 | v7 | + up to 80 Rangsit lichen planus photos (training only, capped against v6's shortcut) | | | | waiting: the download has no photos, asked the authors |

Test numbers from v5 on are with the cancer boost (as the live demo runs). Without boost: v5 78.4% / 0.774,
v7 81.1% / 0.818, v8 78.4% / 0.787, v9 79.7% / 0.809.

**The path that worked:** v1 → v2 (merge cancer classes) → v4 (ensemble) → boost → v5 (DINOv2) → v7 (bigger DINOv2) → v9 (more models).
**Dead ends:** v3 (many changes at once), v6 (external photos from other sources), v8 (higher resolution).

v9 test recall per class (with boost): cold sores 100%, canker sores 83%, cancer 80%, lichen planus 79%,
gingivostomatitis 67%, thrush 67%.

### Paper experiment (not versions of the live model)

`paper_leak`: the same DINOv2-base model trained on four splits of MOD (our group split, the shipped folders, augmented
MOD split by group, augmented MOD split at random as published), with 7 and 6 classes, plus a leak audit of the shipped
folders. Results (`results/paper/leak/leak_table.md`): augmented MOD split at random **99.9%** vs split by group
**69.6%** (same images, +30.3 points); shipped folders 83.3% / 85.2% vs our split 74.3% (7 / 6 classes); 14 of 54
shipped test photos (26%) have a copy in training. 95% intervals resample photos, not images: group split 60–79%,
random split 99.6–100%. Statistics (`results/paper/stats/`): on the 74 test photos no two of our models differ
significantly (0 of 37 after Holm), so versions are chosen on CV. Details in MODEL_LOG.

`paper_leak_released` (2026-12-08): the same model on the dataset authors' own augmented release (5,143 images).
Every released test image belongs to an original photo that also has images in its Training/Validation folders (1028
of 1028, grouped by Keras file name + hash). Its own folders: **99.6%**; the same files regrouped by photo: **70.6%**
(7 classes) / **73.3%** (6 classes), +29.0 / +26.3 points.

`external_zenodo` (code 2026-12-08, waiting for the remote run): external test of v9, v7 and the paper_leak models on
3,000 Sri Lankan phone photos (714 patients; Zenodo 10664056). No training. Cancer-vs-rest AUROC and accuracy on the
four shared diseases, patient-level 95% intervals; healthy photos and non-MOD diseases reported apart. Details in
MODEL_LOG.

`paper_sweep` (run 2026-12-08, 34 of 36 runs): leak gap (released folders minus regrouped by photo) +27.6 to +43.6
points over 10 network x seed pairs (mean +34.7); honest split: DINOv2-base 68.5%, ViT-B/16 64.9%, InceptionResNetV2
56.8%, ResNet-50 53.2% (seed SD 1.4-5.5 points). Two InceptionResNetV2 runs failed while other jobs filled the shared
GPU; `run_after.bat` reran them (60.1%, 61.3%): all 36 runs done, gap +27.6 to +43.6 points over 12 pairs (mean +35.2).

`zenodo_leak` (code 2026-12-08, waiting for the remote run): 6 new models (DINOv2-base x 2 splits x 3 seeds) on the
Sri Lankan photos, random-by-photo vs by-patient split. Details in MODEL_LOG.

## Bleeding detector (YOLO11n)

"Caught" = bleeding frames that raise the alarm. "Clean OK" = clean frames without alarm.

| Version | Built from | What changed | WCE caught | WCE clean OK | Mouth bleeding caught | Clean mouth OK | Verdict |
|---|---|---|---|---|---|---|---|
| v1 | - | YOLO11n, 40 epochs, WCEBleedGen (gut capsule frames), alarm conf 0.35 | 62% | 99% | - | - | baseline |
| v2 | v1 | +60 epochs (low learning rate) + alarm threshold tuned on val (0.13) | 92.3% | 93.1% | 4/16* | 88.5%* | **much better** |
| v3 | v2 | + Roboflow mouth photos, but **0 bleeding boxes imported** (polygon labels skipped: our bug) | 98.5% | 86.9% | not measurable | 99.0% | failed import |
| v4 | v2 | Same as v3 with the import fixed: 79 mouth bleeding photos in training | **100%** | 90.9% | 3/16 | 94.5% | better on WCE, mouth tie (in use until v5) |
| **v5** | v4 | 640 px + mouth bleeding photos shown 5× + alarm tuned on mouth photos (conf 0.29) | 81.4% | **100%** | **10/16** | 95.1% | **much better on mouth. In use** (user decision; pick rule now mouth first) |

\* v2 measured on the mouth photos afterwards (in v4's comparison); it never trained on them.

**Mouth bleeding:** 3–4 of 16 test photos up to v4; **v5 catches 10 of 16** (640 px input + mouth photos shown 5× +
mouth-tuned alarm). Still only 16 test photos and clinic photos, not endoscope frames: our own labelled frames remain
the real test.

## How to update this file

After each remote run: add the new row (built from, the one change, numbers, verdict), and change "In use" if the
live demo switched. The numbers come from `results/INDEX.md` / `results/models/<version>/test_report.txt`.

## 2026-12-09: pre-submission checks (no new models)

- `scripts/detector_check.py` (step `detector`): plants 12 kinds of copies of each of the 501 MOD photographs and
  measures how many the dHash finds at thresholds 0-16 (and the DINOv2-small embedding at its tau), false links between
  different photographs, how many split-v1 test photographs have a training photograph within each threshold, and the
  closest test-vs-training pairs (names in results/, contact sheet in data/ only). Review items B1, B2.
- `scripts/mod_cancer_stats.py` (step `cancer_stats`): cancer-vs-rest AUROC, sensitivity, specificity on the 74 honest
  MOD test photographs with photo-level intervals, and temperature scaling fitted on out-of-fold predictions. Items C4, D3.
- Both tested here on synthetic data only; real numbers come from the training PC.

## 2026-12-09: submission tooling (no new models)

- `scripts/cv_benchmark.py` (step `cv_benchmark`, GPU, about one night): 6 networks x 3 repeats x 5-fold group CV over
  all 501 MOD photos, 6 classes; corrected repeated k-fold t-test (Nadeau-Bengio) with Holm. Review items C2, C3.
  Model weights are deleted after each fold; predictions kept in results/paper/cv_benchmark/runs/.
- `scripts/make_release.py` (step `release`): builds release/ (split, dHash per photo, released-image mapping,
  per-model predictions, MANIFEST with SHA-256). Refuses to write if it finds images, model files, home paths or
  e-mail addresses. Docs in docs/release/ (README, REPRODUCE: every paper number -> script -> file).
- `scripts/manuscript_docx.py`: manuscript Markdown export -> submission/manuscript.docx (double-spaced, line
  numbers, page numbers, title page, word counts), highlights.docx, cover_letter.docx. submission/ is git-ignored.
- All three tested here on synthetic data / the current draft only.

## 2026-12-09: README paper section, graphical abstract, fill-in drafts

- README: a "Paper" section at the top (findings, how to use split v1, reproduction, citations).
- `scripts/paper_figures.py`: new `graphical_abstract` (same files, two splits, 99.6% vs 70.6%; sweep range if present).
  Produced by the `figures` step.
- `docs/pending_drafts.md`: fill-in texts for 4.8, cancer on MOD, S3, S5c, S6, S7, S8, with A/B wording for either outcome.

## 2026-12-09: balanced accuracy in the Sri Lankan patient-leak table

- `scripts/zenodo_leak.py`: balanced accuracy (mean per-class recall) with a bootstrap over test patients, per run and
  in the per-seed gaps. The random and by-patient splits have different test mixes (seed 43: 451 photos / 20 OCA vs
  669 / 11 OCA), which moves accuracy and macro F1 but not balanced accuracy. Rerunning the step skips trained runs and
  only rebuilds the table.

## 2026-12-09: cv_benchmark uses whatever GPU memory is free

- `scripts/cv_benchmark.py`: before each run it reads free GPU memory (nvidia-smi) and starts the largest pending run
  that fits, capped at what is free (`--gpu-mem-fraction`), so small networks train while the shared GPU is busy and
  big ones take big windows. When nothing fits it checks again every 5 minutes. A failed run raises that network's
  memory estimate and is retried up to 3 times; needs are learned from the peaks finished runs record. Training recipe
  unchanged. An explicit `--gpu-mem-fraction` keeps the old fixed behaviour.
- `scripts/run_and_push.py`: the cv_benchmark step no longer waits for 5 GB before starting.

## 2026-12-09: nearest-neighbour test (no new models)
- `scripts/nn_test.py` (CBM benchmark item 6): frozen DINOv2-small embeddings, each test image takes the class of its
  nearest training image (1-NN, cosine). On rel_shipped, rel_v1 and honest: 1-NN accuracy with photo-level intervals,
  the share of test images whose nearest training image is a copy of the same photograph, and the fine-tuned
  DINOv2-base accuracy from the sweep for comparison. Writes `results/paper/nn_test/`; embeddings cached locally in
  `data/mouth/nn_test/` (git-ignored). No training.
- `scripts/run_and_push.py`: new step `nn_test`.

## 2026-12-10: cv_benchmark results (Supplement S8)
- 90 runs finished (452 min). Fold macro F1: DINOv2-base 0.742, DINOv2-small 0.715, ViT-B/16 0.707,
  MobileNetV3-Large 0.616, ResNet-50 0.566, EfficientNet-B0 0.562. Transformers beat ResNet-50 and EfficientNet-B0
  after Holm; no other pair differs. Filled into Supplement S8 and manuscript 4.4, with a Methods bullet and the
  Nadeau and Bengio reference. Details in MODEL_LOG.md (cv_benchmark).

## 2026-12-10: nearest-neighbour test results (Supplement S9)
- `nn_test` ran on the PC (3 min). 1-NN on frozen DINOv2-small: 98.6% on the released folders (nearest training image
  is a copy of the same photo for 93.8% of test images), 57.1% regrouped by photo, 54.0% on split v1; fine-tuned
  DINOv2-base 99.6 / 69.6 / 68.5%. Filled into manuscript 4.2 and Methods 3.7, and Supplement S9.

## 2026-12-10: reproducible literature search (Supplement S10)

- New `scripts/lit_search.py`: re-runs the Europe PMC and OpenAlex queries of manuscript section 2.1 and writes
  `results/paper/literature/` (search log, every record, screening decisions). 132 records, 9 included, 123 excluded
  with reasons; NFR-EDL added from other routes for 10 studies. No model change.

## 2026-12-10: number check and CLAIM 2024 checklist (no new models)

- New `scripts/number_check.py` writes `results/paper/number_check.md`: 473 manuscript numbers, Level A (Methods, Results,
  2.1) against each section's own result files, Level B (abstract, highlights, discussion, conclusion) against the
  Results/tables/supplement. Reports, per section, the chance that a random number would pass (high where a section's
  sources hold many values, e.g. 4.4), so 4.1, 4.2, Table 2 and the abstract were also checked by hand. Found: abstract
  "best model reached 79.7%" (v7 scored 81.1%), highlight "70-80%" missing the "strong models" qualifier, ref 22 wording
  merging two steps (all laid as suggestions in the doc), and the S2b source naming a work file (fixed).
- Supplement S11: CLAIM 2024 checklist (27 reported, 2 not applicable, 9 partly, 6 to add). Three quick gaps laid as
  suggestions (retrospective design, ImageNet normalisation, softmax averaging of ensembles).

## 2026-12-10: failure analysis, MOD label source, Figure 3 at 300 dpi, citation files (no new models)

- New `scripts/confusion_table.py` -> `results/paper/stats/confusion.md` (from the released test predictions): v9 makes
  15 errors on the 74 test photos, 12 involving cancer; over v2-v9, 38 of 145 errors (26%) confuse lichen planus and
  cancer, and 7 photos are wrong in every model. Added to Section 4.4 and as Supplement S5d.
- Section 3.1 now states the MOD source and labels from Rashid et al. (dental clinics in Okara, Punjab, and dental
  websites; expert dental practitioners; no age, sex, device or histology reported); Section 5.4 notes that no
  inter-rater data exist. S11 now: 36 reported, 2 n/a, 3 partly, 3 to add (versions, demographics, funding).
- `scripts/paper_figures.py` draws Figure 3 (`results/paper/figures/fig3_coverage.pdf/.png`, 300 dpi, from
  release/predictions) instead of the 150-dpi `results/paper/stats/coverage.png`. `scripts/leak_experiment.py` now
  saves Figure 1 (`audit_examples`) at 300 dpi plus PDF; redraw it on the PC with `--audit-only`.
- `CITATION.cff` and `.zenodo.json` templates (authors and licence still to fill; the repository has no LICENSE file yet).
- Licence chosen: MIT (`LICENSE`, covering code and tables only; datasets keep their own terms). `CITATION.cff`,
  `.zenodo.json` and `release/README.md` updated to match.

## 2026-12-10: reproduction of the dataset authors' recipe (script ready; runs on the PC)

- New `scripts/rashid_repro.py`: Rashid et al.'s InceptionResNetV2 recipe exactly as their paper states it (224 px,
  1/255 input, Keras ImageDataGenerator augmentation from their text and Table 3, Adam 1e-4, batch 4, 50 epochs, early
  stop on val_loss, best-val-accuracy checkpoint) on rel_shipped, rel_v1 and honest, seeds 42-44 (9 runs) ->
  models/paper_rashid/, results/paper/rashid_repro/. Patience is not stated in the paper: 10 (option --patience).
- New `scripts/check_keras_equivalence.py`: our loader and augmentation give pixel-identical output to Keras'
  load_img and ImageDataGenerator.apply_transform (0 difference over 50 random transforms), and timm's weights are
  Keras' ImageNet weights (pooled features within 3.2e-6). Result in results/paper/rashid_repro/keras_equivalence.txt.
- `requirements.txt`: scipy added.

## 2026-12-10: eye check of the closest pairs finds residual copies in group split v1

- Authors' eye check of the 24 closest test-vs-train/val pairs (`results/paper/detector/eye_check.csv`; A = same
  photograph, C = different, ? = unsure): 13 rows A, covering 11 of the 74 test photographs; 1 unsure. All were below
  both detector thresholds (hash distance 7-9 vs 6; DINOv2 cosine 0.926-0.990 vs tau 0.984).
- Quick effect from the released predictions: every honest model gets the 11 flagged photos right far more often than
  the rest (v9: 11/11 vs 48/63); without them, v9 falls from 79.7% to 76.2% and the other honest models by 1.3-6.4
  points. Honest-split numbers are therefore upper bounds, and the leak gaps (released vs regrouped) are conservative.
- New `scripts/residual_copies.py` (run on the PC): finds every candidate pair among the 501 photos (DINOv2 cosine
  >= 0.85), verifies each with SIFT + RANSAC affine inliers against a different-class null, checks agreement with the
  eye check, and recomputes every model's test accuracy without the copied test photos. Tested on synthetic photos:
  planted 20-degree rotation, 8% zoom and mirror+rotation copies found (414-506 inliers; null max 3), no false links.
- `scripts/rashid_repro.py` speed-up (same results; checked cached vs uncached on a smoke run): images are loaded and
  resized once into memory, validation/test batches come straight from memory, more DataLoader workers, pinned
  memory, cudnn.benchmark; each epoch line shows time waiting for data vs GPU time. Runs now go seed 42 on all three
  splits first. First PC attempt ran at ~5.5 min/epoch on the release split.
- `scripts/rashid_repro.py`: runs on Apple GPUs (MPS) too; the image cache is a memory-mapped .npy per run (one copy in
  RAM shared by all workers; deleted after the run); `--summary-only` also reads runs made on another machine from
  results/paper/rashid_repro/runs/, so seeds can be split between the PC (42) and the Mac (43, 44). Mac benchmark
  (M5, 8-core GPU): about 2 min per epoch on the release split.
- residual_copies.py run on the Mac (2026-12-10): 3,020 candidate pairs (cosine >= 0.85), null max 8 inliers, cut-off
  15; 50 verified copy pairs among 69 photos, all same-class (27 train-train, 8 train-val, 2 val-val, 13 involving a
  test photo). Agreement with the eye check 21/23 (eye A but 4-5 inliers: rows 22 and 24). Test photos with a copy:
  10 by SIFT, 11 by eye, 12 in the union (new: Testing/OT/_404 ~ Training/OT/_436, 369 inliers). Without the 12:
  v9 79.7% -> 75.8%, v7 81.1% -> 77.4%, leak-experiment honest model 74.3% -> 69.4%; all 12 are correct in all three.
- Authors' eye check of the 40 verified pairs not among the first 24 (`results/paper/detector/residual_eye_check.csv`):
  all 40 A (same photograph), including the borderline pairs at 15 inliers. So every SIFT-verified pair was confirmed
  by eye (61 of 61 judged pairs where SIFT said copy), and 2 eye-A pairs fell below the SIFT cut-off. Final: 12 of the
  74 test photographs have a copy in training or validation; sensitivity analysis on the clean 62.
- Sensitivity analysis written into the paper (2026-12-10). New `scripts/sensitivity_clean.py` joins the eye-check and
  SIFT-verified pairs into copy groups (30 groups, 72 photos) and recomputes every honest result without the copied test
  items, with photo-level bootstrap intervals: `results/paper/detector/sensitivity.md` / `.json`. Split v1: 12 of 74
  test photos copied; 23 models lose 1.7-7.1 points (v9 79.7 -> 75.8, v7 81.1 -> 77.4). Regrouped release: 84 of 741
  test images (8 photos) copied; 12 sweep runs lose 2.9-4.9 points (DINOv2-base s42 70.6 -> 66.8). Manuscript: 3.3
  sentence, 3.7 bullet, 4.4 paragraph, Table 2 "clean 62" column (direct edits); 5.4 and abstract as suggestions.
  Supplement: S3e (keypoint check + eye check), S3f (sensitivity table), S11 items 20 and 30; S3 intro as a suggestion.
  number_check.py: Section 4.4 also traced against detector/sensitivity.md and residual_copies.md (533 checked, 12
  untraced, all resolved earlier).
- Rashid reproduction complete (2026-12-10): 9 runs (PC: rel_shipped s42-44; Mac: rel_v1 and honest s42-44). Means:
  release folders 98.0%, regrouped 63.9%, split v1 50.9%; gap +34.0. rashid_repro.py now writes prediction paths
  relative to data/mouth/mod (portable(); no drive letters or home folders) and rewrites older prediction files in the
  summary, so PC and Mac runs match the same copy groups. .gitignore now tracks results/paper/rashid_repro/runs/.
  MODEL_LOG entry paper_rashid.

## 2026-12-10: Split v1c and professor review fixes

- New `scripts/make_split_v1c.py`: split v1 with every verified copy group in one partition (18 photos moved; test
  74 -> 62); writes `data/mouth/mod/split_v1c/`, `rel_v1c.csv`, `honest_v1c.csv`, `results/paper/split_v1c/`.
- `arch_sweep.py`, `rashid_repro.py`, `leak_experiment.py`: v1c protocols; Rashid summary reports gaps for rel_v1 and
  rel_v1c. New `run_v1c.bat` (PC). `.gitignore`: per-run folders of sweep_v1c and rashid_repro_v1c are kept.
- Manuscript: Table 1 gets a "Source of the split description" column; the NFR-EDL placeholder is resolved as "split
  not available"; Section 4.1 says the test siblings are in the Training folder (all 1,028 by photo grouping).
- `train_classifier.py --resume`: saves the full training state (weights, optimizer, scheduler, AMP scaler, RNG) after
  every epoch to `last.pt` and continues from it when run again; finished models and ensemble members are marked with
  `train_done.json` and skipped. Tested on the Mac: a run stopped after epoch 2 continued at epoch 3 with the same
  learning-rate schedule. `run_v1c.bat` uses it for v9c and the sweep (`--train-args "--resume"`).
- New `scripts/push_loop.py`: run_v1c.bat starts it in a second window; every hour it commits results/paper/sweep_v1c
  and results/paper/v9c (no images, no weights) and pushes them to the branch `pc-v1c-results`, so the PC never pulls
  during training. Stops after a final push when run_v1c.bat finishes.

## 2026-12-10 — ensemble training no longer runs out of GPU memory

- `src/mouth/train_classifier.py`: finished ensemble members are moved to the CPU after their out-of-fold predictions, and `predict` moves one member at a time to the GPU. Before, all members stayed on the GPU, so memory grew by about 0.6 GB per fold, and v9c hit the 5.5 GB cap (`GPU_MEM_FRACTION=0.55`) at fold 3. Predictions are unchanged: the same average over members and flips, computed member by member.

## 2026-12-10 — Figure 4: test-set reuse

- `scripts/paper_figures.py`: Figure 4, step 5 now says "fixed test set, reuse reported (5.4)" instead of "test set used once" (statistics audit, problem 2). Only fig4_pipeline was regenerated. The figure still shows split v1 counts; it will be redrawn for split v1c.

## 2026-12-10 — Figure 4 and graphical abstract redrawn

- `scripts/figures_v1c.py` (new): Figure 4 is now a protocol diagram, the published protocol (augment, then split) against ours (find copies, group, split by group with 5-fold group CV drawn as blocks, augment training only), with split v1c counts read from `split_v1c/split.csv`. The graphical abstract shows one real MOD photograph (OC, group 271) and its released copies in both folders, the regrouped split, and DINOv2-base accuracy on the two splits read from `sweep_v1c/sweep.json`, plus the dataset authors' recipe from `rashid_repro_v1c`. Because it shows MOD photographs it is written to `submission/figures/` (git-ignored) only; `submission_package.py` uses it when present.
- `scripts/paper_figures.py` no longer writes Figure 4. The graphical abstract's numbers are partial until the v1c sweep finishes; rerun `figures_v1c.py` then.
- Merged `pc-v1c-results` (v9c and the first v1c sweep runs).

## 2026-12-11 — split v1c results in; sweep statistics without pooling

- Merged the final `pc-v1c-results` push (24 sweep runs on rel_v1c / honest_v1c, v9c). MODEL_LOG `paper_v1c` filled in.
- `scripts/sweep_stats.py`: `--sweep-dir`, `--regroup`, `--honest` (split v1c: `--sweep-dir results/paper/sweep_v1c --regroup rel_v1c --honest honest_v1c`); reads per-run predictions from `<sweep dir>/runs/` when `models/` is not on this computer. The 12 network-seed gaps are now reported as a range only, without the pooled interval and sign test (statistics audit, problem 1).
- `scripts/paper_figures.py`: Figure 5 now plots `sweep_v1c` (`--sweep`, `--regroup rel_v1c`); the graphical abstract (`figures_v1c.py`) was redrawn with the final sweep.

## 2026-12-11 — v9c test statistics

- `results/paper/v9c/stats.*` and `cancer_calibration.*`: `paper_stats.py` and `mod_cancer_stats.py` run on the v9c test predictions (62 photos). Per-class recall, errors, coverage curve, cancer AUROC 0.919 (0.84-0.98), sensitivity 79%, specificity 84%, ECE 0.113. The out-of-fold threshold and temperature scaling need `oof_predictions.csv`, which is still on the PC.

## 2026-12-11 — v9c out-of-fold predictions, selective prediction, Figure 3

- `results/paper/v9c/oof_predictions.csv` (439 train+val photos), written on the PC by `src/mouth/predict_test.py` from the saved models (no retraining).
- `results/paper/v9c/stats.*`, `cancer_calibration.*` rerun with it: threshold 0.58 for 90% target accuracy (58% of test photos answered, 88.9% correct), 0.81 for 95% (23%, all correct); temperature T = 0.74, Brier 0.370 -> 0.357, ECE 0.113 -> 0.119.
- `scripts/paper_figures.py`: `fig_coverage` now takes the final model's predictions and reference curves; Figure 3 shows v9c with v9 (split v1) dashed, and the operating-point labels no longer overlap the curve.

## 2026-12-11 — Figure 2 on split v1c

- `scripts/leak_aug_v1c.py` (PC): augmented-MOD group split on v1c, 70.2% (62 photos, 95% CI 60-80). Results in `results/paper/leak_v1c/runs/aug_group_v1c_7cls` (the `.gitignore` rule `runs/` needs `git add -f`).
- `scripts/figures_v1c.py`: `fig_splits_v1c` draws Figure 2 with the split-dependent rows on v1c (aug_group_v1c; rel_v1c and honest_v1c from the seed-42 sweep runs); the Kaggle folders, the random split and the release's own folders are unchanged. Photo-level intervals match prediction paths on their last three parts (the PC writes absolute paths).
- `scripts/paper_figures.py`: panel (b) of Figure 2 names the split from the row label.

## 2026-12-11 — nearest-neighbour test and supplement on split v1c

- `scripts/nn_test.py`: split v1c protocols (`rel_v1c`, `honest_v1c`), the gap line uses `rel_v1c` when present, and split CSVs written on the PC (absolute `E:\...` paths) are mapped into this repository. Run on the Mac: `--splits rel_shipped,rel_v1c,honest_v1c --sweep results/paper/sweep_v1c/sweep.json --out results/paper/nn_test_v1c`. 1-NN: released folders 98.6%, regrouped by v1c 50.2% (40-60), split v1c 46.8% (34-60); gap 48.4 points against 36.8 for fine-tuned DINOv2-base (split v1: 41.6 and 30.0).
- Supplement S3e/S3f, S4, S4b, S5a-d and S9 updated to split v1c as suggestions in the doc (not accepted yet).

## 2026-12-11 — split v1c accepted in the manuscript and supplement; Word files and package rebuilt

- All 44 open suggestions accepted on the user's word (35 in the manuscript: split v1c results, statistics audit, test-reuse disclosure; 9 in the supplement). Rebuilt `submission/manuscript.docx`, `highlights.docx`, `cover_letter.docx`, `supplement.docx` (25 tables) and `submission/CBM_package/`.
- Abstract is now 273 words (the manuscript builder flags anything over 250).

## 2026-12-11 — abstract to 249 words; Figure 2 at page width

- Abstract shortened from 273 to 249 words (direct edit on the user's word, no result dropped): "kept apart", the split v1c clause folded into the DINOv2-base sentence, "On that split" and "95% CI of the" removed.
- `scripts/paper_figures.py`: Figure 2 is now 190 mm wide (7.48 in, 2244 x 1290 px at 300 dpi; was 267 mm) with smaller fonts (6.5-8 pt); panel titles placed as figure text so (b) is not cut off. Package rebuilt.

## 2026-12-11 — professor points 3 and 4 accepted; Word files rebuilt

- Accepted on the user's word: novelty paragraph against ref 22 (Section 2.2), "Not a screening tool" limitation (replaces the screening sentence in "External set differs in task"), screening sentences in the abstract conclusion and Section 6. Abstract 250 words, main text 6,761 words. Word files and `submission/CBM_package/` rebuilt.

## 2026-12-11 — professor review round 2: five fixes drafted as suggestions

- Checked: v6's 628 external photos came from Mendeley mhjyrn35p4 (157 malignant, Karnataka, India) and Roboflow PANGIL (471 thrush crops), per `results/data/mouth/mod/split_v2/import_summary.txt`; none from the Sri Lankan set; v9 and all external-test models use split v1 without them. `paired_auroc_tests` in `scripts/external_eval.py`: same photos, patient resamples shared by both models, Holm over 8 comparisons, thresholds from MOD OOF.
- `scripts/figures_v1c.py`: Figure 4 step 2 now shows 501 photographs -> 469 groups by hash -> 63 verified copy links -> 433 groups; step 3 says all 501 assigned, each group kept whole (`COPY_LINKS`, `groups_hash` from split_v1).
- Manuscript suggestions (not yet accepted): v6 sources + refs 29-30; photo/group counts in 3.3; paired-bootstrap detail in 3.7; v9 = development model / v9c / 62-photo set not fresh / Sri Lankan set the only independent test (abstract stays 250 words); ref 8 cited as its code repository with full author names; Table 1 leak-risk wording for inferred and abstract-only entries.

## 2026-12-11 — figures numbered in order of first citation; captions

- Doc suggestions (not yet accepted): figures renumbered by first citation (old 4 pipeline -> 2, 2 splits -> 3, 5 sweep -> 4, 3 coverage -> 5; 1 and 6 unchanged); Figure 1 cited in the contributions and 4.1, Figure 2 in the contributions and 3.3 (2B), Figure 6 in 4.7; a "Figure captions" section with all six captions before the figure list; the inline Figure 2 caption in 4.2 removed (now Figure 3 in the captions section).
- `scripts/submission_package.py`: FIGURES in the new order (rebuild the package after the suggestions are accepted). `scripts/paper_figures.py` / `external_eval.py`: v9 labelled "development", not "our best"; fig6 redrawn.

## 2026-12-11 — review round 2 and figure renumbering accepted; Word files rebuilt

- Accepted on the user's word: the five review-round-2 fixes (v6 sources + refs 29-30, photo/group counts, paired-bootstrap detail, v9/v9c wording, ref 8 + Table 1 wording) and the figure renumbering with the new "Figure captions" section. Figures are first cited in order 1-6; abstract 250 words, main text 7,058. Word files and `submission/CBM_package/` rebuilt with the new figure order.

## 2026-12-11 — professor's remaining checks: model identity, copy-link audit, v6 vs Sri Lankan overlap

- New `scripts/copy_links_table.py` -> `results/paper/split_v1c/copy_links.{csv,md}`: all 63 links (13 eye, 50 keypoints) = 52 distinct pairs (10 found both ways); 66 v1 groups merged into 30 (24 of 2, 6 of 3); 469 -> 433 groups checked against split_v1c/split.csv; 1 pair of v1 groups joined only through a chain; 34 links crossed v1 partitions; no cross-class links.
- Figure 2 (fig4_pipeline): "52 verified copy pairs merged" instead of "63 links". Figure 6: models labelled with their training split ("development, split v1", "Our group split v1", "regrouped by split v1").
- New `scripts/v6_external_overlap.py` (PC run pending): v6 source images vs the 2,986 Sri Lankan photos by MD5, invariant dHash, DINOv2-small cosine and SIFT+RANSAC; tested on fake data with a planted mirror and crop (both found).

## 2026-12-11 — v6 vs Sri Lankan overlap: PANGIL contains Sri Lankan photos

- PC run (`results/paper/external/v6_overlap/`, first run): 134 keypoint-verified pairs, all from Roboflow PANGIL: 119 PANGIL images are copies of 71 Sri Lankan photos of 53 patients, every one carrying the Sri Lankan file name (e.g. R-79-04_jpg.rf...). Mendeley Oral Images: 0 copies. All copies ranked in the top 134 of the 5,000 keypoint-checked pairs (none in the remaining 4,866), but 151 further pairs at dHash <= 6 with low cosine were not checked.
- Consequence: the manuscript statement that v6's photos came from collections "other than the external test set" is wrong for PANGIL. No reported external result is affected: v9, v7 and the four leak-experiment models never used split_v2 (checked in run_mouth.bat and the leak CSVs); v6 was never tested externally.
- `scripts/v6_external_overlap.py`: now always keypoint-checks every dHash <= 6 pair, counts v6 source files carrying a Sri Lankan file name, and counts how many of v6's 628 training rows (split_v2 'extra') come from Sri Lankan photos. Re-run on the PC pending.

## 2026-12-11 — v6 overlap re-run: final counts; manuscript corrections drafted

- Re-run (`results/paper/external/v6_overlap/`): 139 verified pairs (5 more from checking every dHash <= 6 pair; the other 146 hash matches had at most 5 inliers, i.e. chance). PANGIL: 156 of 2,605 files keep a Sri Lankan file name; with the copies, 71 Sri Lankan photos of 53 patients. 15 of v6's 628 training rows came from 7 of them (4 patients). Mendeley: 0 of 158. The 15 copies with a different name pair a PANGIL file with another shot of the same patient (e.g. R-252-03 vs R-252-02).
- Doc suggestions: Section 3.5 and the Table 2 caption corrected (the Roboflow collection is in part a re-upload of the Sri Lankan set; external results unaffected); checklist item 7 "check an external test set against every training source".

## 2026-12-11 — professor's remaining checks accepted; Word files rebuilt

- Accepted on the user's word: model-identity wording (3.4, 3.5 Models bullet, 4.7, abstract "our split v1", Figure 6 caption), copy-link counts (52 distinct pairs; 66 -> 30 groups) in 3.3 and the Figure 2 caption, the v6 re-upload correction (3.5, Table 2 caption), checklist item 7, and Supplement S3g. Abstract 250 words, main text 7,306. Word files and `submission/CBM_package/` rebuilt.

## 2026-12-11 — professor's round 3: PANGIL sensitivity check; five fixes drafted

- `scripts/external_exclusion.py` (new): reruns the external AUROCs and the 8 paired comparisons from the saved per-photo predictions without the 53 Sri Lankan patients found in PANGIL (227 photos; 2,759 photos / 661 patients / 113 cancer left). Reproduces the published numbers on all 714 patients. Without them: no AUROC moves more than 0.013; every comparison stays on the same side of p = 0.05. Output `results/paper/external/v6_overlap/exclusion.{md,json}`. Patient ID = first two '-' parts of the name (gives 714).
- Doc suggestions: independence wording (3.5, 4.7, limitations, Figure 6 caption) separates the six tested models from v6's exposure; Methods lists the four pairs and the Results count six leakage comparisons plus the v9 pair; 61.5% (one seed, leak recipe) vs 62.8% (three-seed mean, sweep recipe, 7 classes) explained; external transfer claims qualified in abstract, introduction, conclusion, highlights and cover letter; conclusion says the study is an audit, not an architecture ranking. Supplement S6d added. Abstract stays at 250 words.

## 2026-12-11 — professor's round 3 accepted; Word files rebuilt

- Accepted on the user's word: manuscript card (independence wording, four pairs / six leakage comparisons, 62.8% vs 61.5%, qualified transfer claims, audit framing) and Supplement S6d. Abstract 250 words, main text 7,622; supplement 27 tables. `submission/CBM_package/` rebuilt.

## 2026-12-11 — four-patient exclusion: list script for the PC

- `scripts/v6_training_sl_photos.py` (new): reads split_v2 (PC only) and writes the names of the Sri Lankan photos whose Roboflow re-uploads were v6 training rows, with their patients, to `results/paper/external/v6_overlap/v6_training_photos.json` (names only).
- `scripts/external_exclusion.py` now also runs the exclusion for those patients when that file exists. The 53-patient rerun's largest AUROC change is 0.0135 (manuscript said 0.013; to correct to 0.014).

## 2026-12-11 — four-patient exclusion run

- PC list (`v6_overlap/v6_training_photos.json`): 15 of 628 v6 rows from 7 photos of patients N-232, N-235, N-277, R-79; matches the overlap run.
- Without these 4 patients (26 photos, no cancer): AUROCs and paired differences move at most 0.002. The augmented-random-split vs group-split comparison on whole photos (-0.049) moves from Holm p 0.063 to 0.048 (bootstrap p at the threshold; estimate unchanged). Without all 53 PANGIL patients: max AUROC change 0.014 (0.0135), no significance change.
- Doc suggestions: Section 3.5 and limitations reworded with both checks (0.013 corrected to 0.014); Supplement S6d gets the four-patient table.

## 2026-12-11 — manuscript frozen for submission

- Accepted on the user's word: four-patient exclusion text (Section 3.5, limitations; 0.013 corrected to 0.014) and the S6d four-patient table. Manuscript doc rev 734, supplement doc rev 156. Abstract 250 words, main text 7,691; supplement 28 tables.
- Frozen: `submission/CBM_package/` rebuilt and copied, with both exports and SHA256 checksums, to `submission/frozen_2026-12-11/` (local, git-ignored). Git tag `manuscript-freeze-2026-12-11`. From here on, no scientific changes; only submission items (declarations, authors, title, repository URL and DOI, removing the Draft status and Submission materials sections).
- 02_manuscript.docx sha256 fd57d5e3…; 06_supplementary_material.docx sha256 72aa3e86….

## 2026-12-12 — professor's round 4: five fixes drafted (freeze reopened)

- Copy-pair arithmetic: the 13 eye-check links cover 12 distinct pairs (the closest-pair list ranks by hash and by embedding, so Testing/CaS/_400–Training/CaS/_420 appears twice); 12 + 50 − 10 = 52 is correct. `scripts/copy_links_table.py` now states and asserts this; copy_links.csv unchanged.
- Doc suggestions: Section 3.3 and Supplement S3e/S3g counts; Section 5.2 selective prediction (v1c: 36/62 at 88.9%, below target; 14/62 at 100%); abstract external sentence (significant vs our group split; same-files only on crops; word count unchanged); Section 4.7 "independent external evaluation, with one disclosed exception"; honest range 70–80% replaced by 48–59% single networks (v1c sweep, 7 classes) and ~70–75% strongest models (v9c 72.6% test; DINOv2-base 74.4% CV, 6 classes) in 5.2, conclusion and highlight.

## 2026-12-12 — round 4 accepted; manuscript re-frozen

- Accepted on the user's word: round-4 manuscript card (copy-pair count, selective prediction, abstract external sentence, independence wording, honest range) and supplement card (S3e/S3g counts). Manuscript doc rev 769, supplement rev 163. Abstract 250 words, main text 7,867; supplement 28 tables.
- Re-frozen: `submission/frozen_2026-12-12/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-12`. The 2026-12-11 tag and folder are kept as a record and superseded.
- 02_manuscript.docx sha256 2b1fd439…; 06_supplementary_material.docx sha256 6199dc20….

## 2026-12-12 — reproducibility package (teacher's work package 4)

- `release/` rebuilt on the Mac (`make_release.py --update --no-hashes`: keeps the hashes and v1 predictions built on the PC). New: `mod_split_v1c.csv` (primary split), `mod_copy_links.csv`, `mod_split_v1c_moves.csv`, `rel_v1c_split` column in `released_mod_to_photo.csv` (from the sweep's own rel_v1c.csv: 3,761 / 759 / 623), v1c predictions (sweep_v1c, leak_v1c, authors' recipe v1c, v9c), external predictions (photo IDs only), `sri_lanka_roboflow_overlap.csv`, `results_table.csv`. Release CSVs now written with LF endings.
- `scripts/results_table.py` (new): 225 rows of main results read from the result JSONs.
- `scripts/verify_release.py` (new): 40 checks on release/ without images (manifest hashes; splits; no cross-partition hash pair in v1c; copy links inside groups, 12 + 50 − 10 = 52; 1,028 leaked test images; both regroupings; Sri Lankan patient splits when present; external photo/patient counts; overlap counts). All pass; report in `release/VERIFY.md`.
- `docs/release/README.md` and `REPRODUCE.md` updated to the current paper (split v1c primary, current figure and section numbers, new scripts).
- Still to add from the PC: `sri_lanka_splits/` (from data/external/zenodo_leak) via `python scripts/make_release.py --update --no-hashes`.

## 2026-12-12 — sensitivity reporting (teacher's work package 5); limitations and data availability drafted

- Supplement suggestion: S6d rebuilt — primary vs (a) without the 4 v6 patients vs (b) without the 53 PANGIL patients, side by side with 95% intervals for every AUROC and paired difference, both exclusion lists (patient and photo IDs), and an interpretation (0.014 vs ±0.04 intervals; largest changes are increases; (b) removes 16 of 129 cancer photos; significant leakage comparisons 3/6 primary and (b), 4/6 in (a); primary analysis stays all 714 patients).
- Manuscript suggestions: Section 3.5 calls the exclusions secondary analyses and points to S6d; new limitation "No untouched test set or second clinical cohort" (teacher's packages 1–3 as future work: independent cohort, two-specialist labels with adjudication, locked protocol); data-availability statement lists the full release.

## 2026-12-12 — Sri Lankan splits added to the release

- Merged origin/pc-v1c-results (ffc24eb): `release/sri_lanka_splits/` (image and patient splits, seeds 42–44; 3,000 photos, 651 patient groups), the cross-validation predictions held on the PC, and a copy of the v9c predictions.
- MANIFEST checksums now normalise text files to LF (`make_release.py`, `verify_release.py`): the PC's CRLF checkout had made README, REPRODUCE and mod_hashes fail on the Mac. verify_release now also checks the 651 patient groups. All checks pass (patient splits: no group crosses; photo splits: 384–399 of 651 groups cross, as expected).

## 2026-12-12 — packages 4 and 5 accepted; manuscript re-frozen

- Accepted on the user's word: manuscript card (3.5 secondary-analysis wording, new limitation, data availability) and supplement card (S6d rebuilt). Manuscript doc rev 782, supplement rev 176. Abstract 250 words, main text 8,032; supplement 27 tables.
- Re-frozen: `submission/frozen_2026-12-12b/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-12b`. Release verified (all checks pass) at the same commit.
- 02_manuscript.docx sha256 ad121e1e…; 06_supplementary_material.docx sha256 65481883….

## 2026-12-12 — leak dose-response experiment (option 2), script ready

- New `scripts/leak_dose.py`: on split v1c, adds 4 augmented copies of a share f (0, 10, 25, 50, 100%) of the 62 test photographs to training, with two copy types (dihedral: mirror/flip/90/180; distorted: ±20°, shear, zoom), seeds 42–44: 27 DINOv2-base runs, sweep recipe. Scores each run on all, leaked and non-leaked test photos, and fits a slope (points per 10% leaked). Dry run and CPU smoke test pass; the full run is for the PC. Manuscript stays frozen until results are in.

## 2026-12-12 — leak dose-response results (PC run merged)

- 27 of 27 runs finished (PC, TRAIN_WORKERS=1 after a Windows paging-file error with 4 loader workers). Results merged from pc-v1c-results (8a5c9d7).
- New `scripts/leak_dose_figure.py`: within-photo effect against the same seed's no-leak run (the placebo), spill-over on non-leaked photos, figure `results/paper/figures/fig7_leak_dose.{png,pdf,tif}` (Figure 7), `results/paper/leak_dose/effects.{md,json}`.
- Headline: about +3 points per 10% of test photos leaked; 100% leaked turns a 70% model into 98.4% (simple copies) / 95.7% (distorted); leaked photos +27.3 points (22 of 24 runs; 2 at ceiling); other photos −2.1. Logged in MODEL_LOG.
- Manuscript: one suggestion card (sg_zwix8x8mfc) adds a "Leak dose–response" paragraph to 3.4, a statistics bullet to 3.7, new Section 4.9, a paragraph in 5.1, the Figure 7 caption and a figures-table row. Figure 7 added to `submission_package.py`. Not accepted yet; the 2026-12-12b freeze still stands.

## 2026-12-12 — Section 4.9 accepted; manuscript re-frozen (12-12c)

- Accepted on the user's word: sg_zwix8x8mfc (leak dose-response: 3.4 paragraph, 3.7 bullet, Section 4.9, 5.1 paragraph, Figure 7 caption and table row). Manuscript doc rev 794. Abstract 250 words (unchanged), main text 8,605; supplement unchanged (27 tables).
- Re-frozen: `submission/frozen_2026-12-12c/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-12c`. Package now has Figures 1–7.
- 02_manuscript.docx sha256 a032e547…; Figure7.tif sha256 f05d7201….

## 2026-12-12 — copy-detection benchmark (option 3), option-1 candidates, literature re-run (option 4)

- New `scripts/copy_benchmark.py` (ran on the Mac, CPU, 6 min): 501 originals × 17 edits (8,517 planted copies) and 5,036 released images whose source is known from the file name; 6 detectors; thresholds at a 0.5% false-match rate on originals of other copy groups. Results in `results/paper/copy_benchmark/`.
- Headline: on the 4,500 released copies that only the file name links to their photo, the hashes find 0–3%, the DINOv2-small embedding at its threshold 7% (93% if only ranking), embedding top-10 + SIFT/RANSAC 98%. Identical-file checks find 0% of every kind. Flips and 90° turns: invariant hashes and embedding 100%. ±20° rotation, shift, crop and the Keras recipe defeat every hash (0–4%); SIFT 92–100%. SIFT's weak spot is blur (82%). The "matched by hash" released row is circular (selected by hash) and is shown for completeness only.
- `docs/option1_dataset_candidates.md`: Kaggle "Oral Diseases" (12,653 images, 3,076 left after deduplication per QGLH-Net, Sci Rep 2026), Monkeypox Skin Lesion Dataset, Dental OPG X-ray (Mendeley), Kaggle brain-tumour MRI as a positive control. Nothing downloaded.
- `lit_search.py` re-run: 133 records, one new (Array 2026, doi:10.1016/j.array.2026.100894), full text not accessible; abstract does not say whether it uses MOD. QGLH-Net and arXiv 2509.23100 use the Kaggle "Oral Diseases" dataset, not MOD.

## 2026-12-12 — option 1, dataset 1: Kaggle "Oral Diseases" copy audit

- Downloaded on the user's word (kagglehub, version 3, 235 MB) to `data/external/kaggle_oral_diseases/` (git-ignored; Kaggle licence "Unknown", images from unnamed hospitals and websites: images stay local, only counts and file names are released).
- Structure: caries, mouth ulcer and tooth discoloration ship originals (219 / 265 / 183) and Keras-augmented folders (2,382 / 2,541 / 1,834); gingivitis 2,349, calculus 1,296, hypodontia 1,251 in single folders. The six-class set used in published work (11,653 images) includes the augmented folders.
- New `scripts/kaggle_oral_audit.py` (Mac, CPU, 12 min). Augmented images traced to an original: 94% / 85% / 93% (hash alone 0%; median 9–10 copies per original). Copy groups: 1,294 (main: SIFT ≥ 15, dHash ≤ 6) or 2,691 (strict: SIFT ≥ 50, dHash ≤ 4). Random 80/20 split: 96.7% (main) / 84.9% (strict) of test images have a copy in training. Same photograph under two labels: 1,561 verified pairs (1,981 images), mostly calculus/gingivitis (1,177; 1,136 within hash distance 6).
- Results in `results/paper/kaggle_oral/` and `.../strict/`; local eye-check sheet `data/external/kaggle_oral_diseases/cross_class_check.jpg` (24 cross-class pairs from weakest to strongest).
- New `scripts/kaggle_oral_leak.py`: random 70/15/15 split against a copy-group split (audit groups, joined across labels: 1,259 groups), DINOv2-base sweep recipe, seeds 42–44 (6 runs). Dry run: random split leaks 95.5–96.8% of test images, group split 0%; 200–292 test images per split have a copy under another label. `--download` fetches the dataset with kagglehub; paths are resolved per machine (Windows drops the trailing space of "Tooth Discoloration "). CPU smoke test passes; the runs are for the PC.

## 2026-12-12 — Kaggle "Oral Diseases" leak results (PC run merged)

- 6 of 6 runs finished (198d323). Random split 94.1% (macro F1 0.934) against copy-group split 87.4% (0.850): +6.6 points (+4.2 to +10.4 by seed, all positive). Per-class recall falls most where copies are (hypodontia −16.1, tooth discoloration −14.7, calculus −10.7, caries −8.0); mouth ulcer (−1.2) is near ceiling either way. Test images with a copy under another label stay at about 65% in both splits. Logged in MODEL_LOG.
- Within the random split, test images with and without a copy in training score alike (94.1% vs 94.4%), but the second set is only 56–79 images, so this says little.
- Manuscript: one suggestion card (sg_3bfc1svgye) adds the Kaggle dataset to 3.1, new Section 3.8 (methods), Section 4.10 with Table 3, a paragraph in 5.1, checklist item 9, a limitation (and renames "One source dataset" to "No patient identifiers in MOD"), the data-availability sentences and references 31–33. Not accepted yet; the 12-12c freeze stands.
- Release: `release/kaggle_oral_diseases/` (groups.csv, cross_class_pairs.csv; file names only) via `make_release.py`; README row added; verify_release: 0 failed.

## 2026-12-12 — second-dataset card accepted; manuscript re-frozen (12-12d)

- Accepted on the user's word: sg_3bfc1svgye (Kaggle "Oral Diseases": 3.1 paragraph, Section 3.8, Section 4.10 with Table 3, 5.1 paragraph, checklist item 9, limitation, data availability, references 31–33). Manuscript doc rev 812. Abstract 250 words (unchanged; does not yet mention the second dataset), main text 9,402; supplement unchanged.
- Re-frozen: `submission/frozen_2026-12-12d/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-12d`. 02_manuscript.docx sha256 d995bd96….

## 2026-12-12 — abstract and highlights mention the second dataset; re-frozen (12-12e)

- Accepted on the user's word: sg_7ezjqne6cw. Abstract adds the second-dataset audit (Methods) and result (97% of random-split test images with a training copy; 94.1% → 87.4%), with equal cuts elsewhere: 250 words. Highlights: old bullets 2 and 3 merged, new bullet 5 on the second dataset; all ≤ 85 characters. Manuscript doc rev 857; main text 9,402.
- Re-frozen: `submission/frozen_2026-12-12e/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-12e`. 02_manuscript.docx sha256 afa178b8…; 03_highlights.docx sha256 80dca749….

## 2026-12-12 — filling the gaps: supplement S12–S14, pointers, cover letter, results table

- Supplement card sg_34k441gs7q (not accepted): S12 copy-detection benchmark (S12a–d), S13 dose-response, all runs (S13a–b), S14 Kaggle "Oral Diseases" audit and training (S14a–d, incl. per-class recall); header "S1–S14"; S10 notes the 12 December search run (133 records; one new record, Array 2026, doi:10.1016/j.array.2026.100894, unscreened: abstract does not name its dataset, publisher blocked automated full-text access).
- Manuscript card sg_fwpfm5sfae (not accepted): 2.1 mentions the third search run; 4.9 and Table 3 point to S13 and S14; checklist item 2 adds keypoint verification of embedding neighbours (S12); the copy-detection limitation cites the benchmark; cover letter gets a paragraph on the dose-response, the second dataset and the benchmark. (An earlier draft card, sg_gy6r6lnzol, was withdrawn by me because its cover-letter paragraph went in as line breaks.)
- `scripts/results_table.py`: adds 4.9/S13 (74 rows), S12 (323) and 4.10/S14 (12); results_table.csv now 634 rows; release rebuilt, verify_release 0 failed.

## 2026-12-12 — supplement S12–S14 and manuscript pointers accepted; re-frozen (12-12f)

- Accepted on the user's word: sg_fwpfm5sfae (manuscript rev 888) and sg_34k441gs7q (supplement rev 219). Abstract 250 words; main text 9,512; supplement 14 sections, 37 tables; cover letter includes the new paragraph.
- Re-frozen: `submission/frozen_2026-12-12f/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-12f`. sha256: 02_manuscript 5ad3eef2…, 06_supplementary_material 7a3f2af7…, 01_cover_letter 00e0a571….

## 2026-12-12 — external test: added measures and leak-penalty robustness (S6e–S6h)

- `scripts/external_extra.py`, run on the PC (needs the Sri Lankan Imagewise_Data.csv; saved predictions only, no images or GPU): AUPRC, PPV/NPV, calibration, per-category results and the leak comparisons within each category, patient bootstrap (2,000). Output results/paper/external/extra/ (from pc-v1c-results 7021690).
- Findings: PPV 9.4–14.2%, NPV 97.7–98.8% at 4.3% prevalence; all models overestimate p(cancer) (mean 19–29%); cancer vs OPMD hardest (AUROC 0.73–0.83). Penalty of the release-folder model vs group split v1 consistent in every category and view (−0.033 to −0.071, ≥ 97% of resamples); vs the same files regrouped consistent on crops only (whole photos: only vs healthy); random-split model lower on whole photos in every category, not on crops.
- Cards (not accepted): supplement sg_a7buqlqzt7 (S6e–S6h), manuscript sg_gv7fjwyivg (3.5 measures + statement of what was fixed before scoring and that the plan was not pre-registered; 4.7 paragraph "Where the leak penalty sits").
- results_table.py: S6e–S6h rows; release rebuilt, verify 0 failed.

## 2026-12-12 — external S6e–S6h accepted; re-frozen (12-12g)

- Accepted on the user's word: sg_gv7fjwyivg (manuscript rev 893) and sg_a7buqlqzt7 (supplement rev 252). Abstract 250 words; main text 9,788; supplement 14 sections, 44 tables.
- Re-frozen: `submission/frozen_2026-12-12g/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-12g`. sha256: 02_manuscript c23e7fb1…, 06_supplementary_material b72f9e4d….

## 2026-12-12 — specialist review: sampling script, protocol and pre-specified analysis plan

- `scripts/specialist_sample.py`: all 129 oral-cancer photographs + 150 each of healthy, benign and OPMD (one per patient where possible), seed 2026; neutral review IDs (file-name prefixes reveal the category), separate random order per reviewer; key and sheets in git-ignored data/specialist_review/; optional renamed copies of the photos (--copy-images); counts only to results/paper/specialist_review/sample_summary.md. Checked on stand-in categories (579 photos), real run on the PC.
- `docs/specialist_review/PROTOCOL.md` (design, blinding, data access, weighted analysis plan fixed before any label exists) and `REVIEWER_INSTRUCTIONS.md`. Tag `specialist-review-protocol-v1` marks the plan's date.
- Specialist review, browser tool (2026-12-13): `scripts/specialist_tool_template.html` + `specialist_sample.py --make-tool` build data/specialist_review/reviewer_<A|B>/ (open_me.html, renamed photos, READ_ME_FIRST.txt) and a zip per reviewer. Offline, one photo per screen, keyboard shortcuts, autosave in the browser (falls back to download/restore if storage is blocked), CSV export/restore. Tested with dummy photos in a browser: navigation, required answers, resume after reload, CSV round-trip with commas, quotes and line breaks. PROTOCOL and REVIEWER_INSTRUCTIONS updated.
- Specialist review, protocol version 2 (2026-12-13, before any label): 150 photographs (50 cancer, 34 healthy, 33 benign, 33 OPMD; one per patient), three reviewers label all (majority-vote reference, Fleiss' kappa); diagnosis chosen from a category-specific pick-list ("Other" opens a text box); OPMD written out. Tool re-tested in a browser (pick-list, category switch, Other text, export). Tag `specialist-review-protocol-v2`. The 579-photo draw of 12 December is superseded; redraw on the PC.

## 2026-12-13 — section-by-section rewrite (framing B) accepted; re-frozen (12-13)

- Joint rewrite with the outside reviewer, section by section, every number re-checked against results/paper/: Introduction (five questions), Methods (3.1–3.8 restructured: copy-detection benchmark, split status and test-set exposure, class configurations), Results (copy-detection paragraph in 4.1; "honest" removed; 37 McNemar tests, unadjusted intervals vs Holm p, 427 vs 439 CV photographs, Kaggle 80/20 vs 70/15/15, patient-level and external wording made non-causal; calibration and per-class recall details moved to S5c/S5d), Discussion (5.2 renamed; new paragraph on patient-level leakage and transfer; checklist items 1, 2, 6, 9 reworded; limitations shortened, "free of selection" corrected).
- New title: "Augmentation-copy leakage inflates oral disease classification benchmarks: evidence from two public datasets" (manuscript, supplement, cover letter). Abstract (250 words), Conclusion and highlights rewritten to follow the five questions; the second dataset is called "the Oral Diseases dataset" throughout; "Draft status" section deleted.
- Cross-section consistency check: submission/rewrite/consistency_check.md (local).
- Re-frozen: `submission/frozen_2026-12-13/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-13`. Abstract 250 words; main text 11,350; supplement 14 sections, 44 tables. sha256: 02_manuscript e1b4b5b5…, 06_supplementary_material b7f285f7…, 01_cover_letter 5876e121….

## 2026-12-13 — supplement S1–S14 checked, CV copy sensitivity, captions, citations; re-frozen (12-13b)

- Supplement checked section by section against results/paper/ (S1–S14); 14 cards accepted on the user's word, then a further card after an outside review of the complete supplement (S1: smallest Holm p is 0.078 for the 7-class pair, 0.774 among the 36 six-class pairs; S6f: external calibration not comparable with S5c; S12: two threshold sets explained; S14: 80/20 audit vs 70/15/15 comparison). Supplement rev 528; 14 sections, 45 tables.
- `scripts/cv_copy_sensitivity.py` (run on the PC, pc-v1c-results aeb3698): the repeated CV folds used split v1 groups; 143 test predictions (47.7 per repeat) had a verified copy in training. Without them DINOv2-base 72.0% / F1 0.721 (all: 74.4% / 0.742); significant pairs 6 → 3, ranking unchanged. New S8c; main text 4.5, 5.2 and Limitations updated.
- Main text: S7 near-copy disclosure in 3.7 (1, 4 and 1 near-identical photographs crossed the patient splits); cover letter corrected (patient-split gap 8.6 points, AUROC 0.79 vs 0.85, hedged wording); captions of Figures 4, 5 and 7.
- Figures redrawn, numbers unchanged: Figure 2 "visually inspected" (was "checked by eye"), Figure 3 "leakage-controlled" (was "leakage-free"), Figure 6 legend "leakage-controlled split" / "leaky split" (scripts/figures_v1c.py, scripts/paper_figures.py).
- References: nine method citations added (Lowe, Fischler & Bolles, Zauner, Pakdaman Naeini, Brier, Guo, Wilson, Efron & Tibshirani, Geifman & El-Yaniv; DOIs checked on Crossref where they exist), dHash reference now cited, and all 42 renumbered in order of first citation (62 citations re-mapped and checked against the previous export; supplement S8 cross-reference updated to [38]). Manuscript rev 1662.
- Re-frozen: `submission/frozen_2026-12-13b/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-13b`. sha256: 02_manuscript cabe3b15…, 06_supplementary_material a4960c69…, 01_cover_letter 99681c88….

## 2026-12-13 — new title; re-frozen (12-13c)

- Title changed after a check of how leakage-audit papers in CBM and comparable journals are titled (Rangaiah et al. 2026, Del Pup et al. 2025, Cassidy et al. 2022): "Image-copy leakage inflates oral disease classification accuracy: an audit of two public datasets" (was "Augmentation-copy leakage inflates oral disease classification benchmarks: evidence from two public datasets"). Accepted on the user's word in the manuscript heading, cover letter (manuscript rev 1675) and supplement title (rev 535).
- Re-frozen: `submission/frozen_2026-12-13c/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-13c`. sha256: 02_manuscript 7da35029…, 06_supplementary_material f06717d8…, 01_cover_letter c0d5c346….

## 2026-12-13 — CBM guide check, declarations, Figure 1 credit; re-frozen (12-13d)

- Checked the package against CBM's Guide for Authors (copy supplied by the user): figures as separate files with captions in the manuscript, abstract ≤ 250 words, 1–7 keywords, 3–5 highlights ≤ 85 characters, Word single-column, ≥ 300 dpi photographs, Full Length Article with no word limit — all met.
- Accepted on the user's word (manuscript rev 1688–1700): ethics statement (approval not required; published de-identified datasets; Zenodo access request); AI declaration under CBM's required heading; Figure 1 caption credits "Photographs from the MOD dataset [2]"; reference-list note corrected to the renumbered references (11, 24, 6).
- Figure 1 keeps the MOD photographs: the user reports their legal team cleared it (not identifiable). Figure 1 stays out of the repository as before.
- Re-frozen: `submission/frozen_2026-12-13d/` (local) with SHA256SUMS.txt; tag `manuscript-freeze-2026-12-13d`. sha256: 02_manuscript 85f4fabe…, 06_supplementary_material 4b6bbb39…, 01_cover_letter c45199c6….

## 2026-12-13 — CBM compliance fixes, Sri Lankan demographics, S6i subgroups (not yet frozen)

- Full re-check against CBM's Guide for Authors. Accepted on the user's word: ethics statement privacy sentence; sex-and-age limitation; citations of Supplementary S1, S2 and the CLAIM checklist (S11); [software]/[dataset]/preprint labels on refs 11, 15, 16, 32; funding and competing-interests sentences (CBM wording); Data availability citation fixed from a stale "[31]" to [15].
- Sri Lankan cohort demographics from Patientwise_Data.csv (run on the PC; aggregates only): 714 patients, 420 male / 294 female; median age 51 (IQR 35–63, range 3–95). Added to Section 3.1; CLAIM item 36 now Partly, item 44 Reported (S11 summary 38/2/4).
- New `scripts/external_subgroups.py` and Supplementary S6i: cancer-vs-rest AUROC by sex and age band, descriptive only (2,000 patient resamples; cells need ≥ 10 cancer patients; 1 cancer patient under 40). Released-folder model below our group split in every subgroup (−0.024 to −0.083); all models lower at age ≥ 60. One sentence in Section 4.7; limitation reworded.
- Not yet re-frozen: waiting for author details, CRediT, repository URL.

## 2026-12-21 — Specialist review: files A and B are one reviewer

- The same specialist completed packages A and B. File A is that reviewer's label set; file B is used only for intra-rater agreement. Recorded in `docs/specialist_review/PROTOCOL.md`, Section 7, before any comparison with the key, the dataset's labels or the models.
- 40 photographs in package B probably did not display (cause not confirmed).
- Only one further specialist is available, so the plan is amended before their labels exist: two independent readers (files A and C), agreement from the independent answers, disagreements settled by a joint discussion blinded to the dataset's labels and the models. This replaces the three-reviewer majority (`PROTOCOL.md`, Section 7).

## 2026-12-21 — Main text shortened, supplement numbering corrected (not frozen)

- Accepted on the user's word: 20 cuts of repeated text (Sections 2.1, 2.2, 3.3–3.5, 3.8, 4.1, 4.3, 4.5, 4.7, 4.8, 5.1, 5.2, 5.4); main text 12,516 → 11,605 words including tables. No result, table, figure or reference removed. The settings of the dataset authors' recipe moved from Section 3.5 to Supplementary Table S4b.
- Supplement: 14 out-of-date reference numbers (S10, S11) and 2 table numbers (S11, S14) corrected. The supplement PDF of 2026-12-14 still has the old numbers.
- Number check: 869 checked, 26 not matched automatically.
- New `scripts/figures_inline_docx.py`: review copy of the manuscript with the figures in the text.
- Rebuilt CBM_package, the upload zip and `submission/for_review_2026-12-21/` (all local). Not re-frozen: waiting for author details, CRediT, repository URL.

## 2026-12-21 — SMART-OM patient-level leakage: plan and script (no data downloaded, no result)

- `docs/smart_om_plan.md`: analysis plan written before any result. SMART-OM (2,469 photos, 331 subjects, Figshare 31341790) as a third dataset for patient-level leakage; not a cancer test (20 cancer images). The authors' public code splits by image without using the patient ID.
- `scripts/smart_om_leak.py`: part A overlap count (no training); part B 5-fold cross-validation by photo and by patient on the same photos, 3 repeats, 30 models, paired patient bootstrap of the AUROC gap. Tested on made-up images only.
- Open: the dataset licence field is empty; authors to be asked.

## 2026-12-22 — SMART-OM: plan amended after the file check, before any training

- First part A run on the PC: all 2,469 files present; 68 names off the published pattern, including all 20 cancer photographs (no patient ID); 27 photographs filed under two categories; numbers 6 to 21 used at both locations.
- `docs/smart_om_plan.md`, Section 7: cancer photographs left out of part B, separate keys for counting and for splitting, duplicate files kept once under the more serious category. `scripts/smart_om_leak.py` changed to match; the look-alike pairs get a local page (`near_pairs.html`).

## 2026-12-22 — SMART-OM results (part B finished)

- Look-alike pairs: all 47 checked by eye on the PC (`review_pairs.html`); none was the same photograph, so no groups were joined. Answers kept on the PC (`data/external/smart_om_work/pair_answers.csv`).
- Part A: all 2,469 files read; counts match the paper. Repeating the authors' 80:20 split by image, 99.6% of test photos (range 97.9–100) share a patient with training; about 9 test photos (1–17) have a byte-identical copy in training filed under another category.
- Part B (30 models, about 6 h on the PC): AUROC 0.917 by photo vs 0.913 by patient, gap +0.004 (95% interval −0.008 to +0.015); per repeat −0.025, −0.002, +0.038. Under the plan (Section 6) this is "no inflation detected". Results in `results/paper/smart_om/` on branch `pc-v1c-results` (commit 50c27a0).
- Manuscript and supplement (accepted on the user's word, 10 suggestions): new Section 3.9 and reference [43] (SMART-OM, Sci Data 2026;13:676); SMART-OM paragraph in Section 4.8 (heading now "…Sri Lankan and SMART-OM photographs"); one clause each in the Abstract, Introduction, contribution 4, Discussion, Conclusion and Data availability; new Limitations item; new Supplementary Section S15 (tables S15a–c). Abstract 264 → 288 words; main text about 12,200 words.
- Rebuilt CBM_package, upload zip and `submission/for_review_2026-12-22/` (manuscript 62 pages, supplement 34). Checks: 43 references cited in order; all section and supplement references resolve; every SMART-OM number matches `results/paper/smart_om/` (the number checker cannot trace them because those files are on branch `pc-v1c-results`). Not re-frozen.

## 2026-12-23 — Abstract under 250 words (not frozen)

- Accepted on the user's word, 5 suggestions: abstract 274 → 245 words (as the Word builder counts). Removed the sentence on the final model's 72.6% (still reported in Section 4.4) and shortened four phrases. No other text changed.
- Rebuilt CBM_package, the upload zip and `submission/for_review_2026-12-23/`. Number check: 906 checked, 39 untraced (the 13 SMART-OM numbers, verified by hand against `results/paper/smart_om/`, and the 26 known before).

## 2026-12-23 — References checked, highlights and cover letter updated (not frozen)

- Accepted on the user's word, 6 suggestions: removed the "Still to add if used" note; cited Flannery et al. 2026 (CBM 206:111603) as new reference [44] in Section 4.8 and the cover letter; removed the unconfirmed page numbers from Geifman [39]; replaced the hash highlight with one on patient-level leakage across two datasets; added the SMART-OM result to the cover letter.
- Checked against their sources: Guo [42] and Zauner [28] correct as written; Yadav [11] still "submitted" (to IEEE JBHI, per their repository).
- Rebuilt the package, upload zip and the manuscript PDF in `submission/for_review_2026-12-23/`. 44 references, all cited in order; abstract 245 words.

## 2026-12-23 — Specialist review: file C received

- Specialist 2's labels arrived on a copy of package A (same IDs, package A's order). Recorded as file C in `docs/specialist_review/PROTOCOL.md` Section 7 before any comparison with the key, the dataset's labels or model predictions; still to record there: whether specialist 2 worked alone, and the labelling dates.
- Planned agreement, files A vs C (8 "Cannot assess" left out, n = 142): four categories 71/142, Cohen's kappa 0.31 (95% CI 0.20–0.42); cancer vs not cancer 112/142, kappa 0.51 (0.36–0.64). Every photograph specialist 2 called cancer, specialist 1 did too; specialist 1 called 30 more cancer.
- 79 disagreements prepared for the joint discussion (local, git-ignored: `data/specialist_review/open_discussion.html`, `discussion_list.csv`). `key_PRIVATE.csv` stays closed until the discussion is recorded.

## 2026-12-24 — Manuscript shortened to about 9,000 words (not frozen)

- Based on the journal length study (`submission/length_assessment_2026-12-23.md`, local): main text cut from 11,827 to 9,055 words (builder count; abstract 245), in four rounds of suggestion cards (the last trimmed the Section 5.3 checklist from nine items to eight), each accepted on the user's word. No result, analysis, figure or reference removed; 7 figures and 44 references unchanged.
- Main text reports split v1c only; split v1 results point to the supplement. Table 4 (development models v1–v9) moved to Supplementary Table S1a, so the Oral Diseases table is now Table 4. Section 4.6 is now "Cancer versus everything else on MOD", with selective prediction in one sentence (Figure 5 kept). Limitations cut from 864 to about 490 words.
- Supplement: new S16 (software and hardware, moved from Section 3.5), new Table S1a, intro now says S1–S16.
- Rebuilt the package, upload zip and review PDFs in `submission/for_review_2026-12-24/` (manuscript with figures 54 pages double-spaced, supplement 35). Number check: 680 numbers, 37 untraced, all carried over unchanged from earlier versions.

## 2026-12-25 — Specialist review recorded and added to the paper (not frozen)

- Joint discussion of the 79 disagreements (files A vs C) held on 24 December 2026 by video call with both specialists; recorded in `docs/specialist_review/PROTOCOL.md` Section 7 before the key was opened, including the earlier AI-generated proposal, the coordinator's statement that the specialists did not see it, and file hashes. Specialist 1's original comments are used where the returned file had reworded them.
- `scripts/specialist_analysis.py` implements Section 6 as amended; run on the PC. Results (aggregate only): `results/paper/specialist_review/specialist_results.md` and `.json`.
- Results: independent agreement 71/142 (kappa 0.31, 95% CI 0.21–0.42), cancer vs not cancer 112/142 (0.51, 0.37–0.64); reference standard 135 photographs (10 "No agreement" and 5 "Cannot assess" excluded); reference vs dataset category 67/135 (kappa 0.33), cancer 110/135. Weighted cancer AUROC against the specialist reference 0.85–0.94 for all six models (v9 whole 0.921), against 0.82–0.90 versus the dataset's labels on the same photographs. Leakage comparisons descriptive: only v9 vs released folders keeps a clear direction (+0.070, 0.007 to 0.142).
- Manuscript: new "Specialist review" paragraph (Section 3.7), "Against specialist labels" paragraph (Section 4.7), two Limitations updates. Supplement: new Section S17 (S17a–S17e, deviations from the protocol). Main text 9,389 words (abstract 245); number check 723 numbers, 37 untraced, all carried over unchanged.
- Rebuilt the package, upload zip and review PDFs in `submission/for_review_2026-12-25/` (manuscript with figures 55 pages, supplement 37).
- Still to record: whether specialist 2 labelled alone, and the labelling date(s); written confirmation of the discussion result from both specialists.

## 2026-12-25 — Equations, CBM layout preview, placeholders, public-history clean-up (not frozen)

- Accepted on the user's word: five numbered equations (dHash distance, copy groups, accuracy gap, gain from leakage, weighted AUROC), written in characters that Times New Roman has. Fixed the `\~` unescape in `scripts/manuscript_docx.py`.
- New `scripts/cbm_preview.py`: the manuscript in the journal's two-column layout (elsarticle 5p, via tectonic), for checking only, not for submission (17 pages). Angle-bracket links (reference 41) fixed in both builders.
- Placeholders filled: repository link in Data availability, suggested reviewers' institutions, "Opposed reviewers: none". Reference 11 (Yadav) checked: still unpublished, kept as a code citation.
- README and release documents rewritten to match the paper; SMART-OM aggregate results added to `mouth-pipeline` (9fb4564). `release/MANIFEST.json` points to the rewritten commit 70337f6; `verify_release` reports 0 failures.
- `results/paper/leak/audit_examples.png` (MOD photographs) removed from the public history of `mouth-pipeline`, `pc-v1c-results`, `live-demo-browser` and 14 tags, then force-pushed; `main` untouched, file trees otherwise unchanged. GitHub still serves the old commit by direct link until its cache is cleared on request. A pre-purge backup stays local only.

## 2026-12-26 — Authors and declarations; review response; paired patient-leakage test (not frozen)

- Title page, CRediT statement and cover letter signature built from a local, git-ignored author file (12 authors; lowercase superscript affiliation letters as the journal asks; corresponding author's e-mail only). Author order changed twice on the user's word; affiliation letters follow first appearance. No names or e-mail addresses are committed.
- Accepted on the user's word: CRediT statement; the AI declaration, ethics statement and cover letter without their "[confirm]" markers.
- Response to an external review (professor): eight text cards accepted. Abstract and highlight no longer imply a linear dose response ("from 69.9% with none leaked to 98.4% with all"); Section 4.9 and the Discussion say the slopes summarise four levels; Section 3.3 states where the copy-detection ground truth comes from and that file names were never given to the visual methods; the specialist review is called an exploratory subset; Section 5.2 names cross-validation as the less exposed estimate.
- New `scripts/zenodo_leak_paired.py` (+ `scripts/run_paired.ps1`): Sri Lankan test patients and photographs fixed; training without vs with the same patients' other photographs, size- and category-matched; paired bootstrap over test patients. Run on the PC (6 DINOv2-base runs, seeds 42–44): accuracy gain −0.9, −3.3, +3.7 points (mean −0.2, each 95% interval includes zero); balanced accuracy mean +0.9; cancer AUROC mean −0.050 on 2–11 cancer photographs per seed. Results in `results/paper/zenodo_leak_paired/` (image names and scores only; a40d99e).
- The earlier 8.6-point random-vs-patient gap is now reported as unpaired: most of it reflects the different test sets. Accepted on the user's word, nine cards: Abstract, highlight, Sections 3.7 and 4.8, a Discussion paragraph separating image-copy from patient-level leakage, Conclusion, cover letter (two places), new Supplementary Table S7b. `scripts/number_check.py` now traces Section 4.8 to the paired and SMART-OM results.
- PC moved to the cleaned history on a new branch `pc-local` (tracks `pc-v1c-results`); four uncommitted PC files backed up locally before the reset.
- Rebuilt the package, upload zip and `submission/for_review_2026-12-26/`: abstract 249 words, main text 10,095; manuscript 52 pages (58 with figures), supplement 38, CBM layout 17. Number check: 747 numbers, 26 untraced.

## 2026-12-26 (evening) — Third review: paired statistics, split-v1c external test and cross-validation, framing

- New `scripts/paired_reanalysis.py` (Mac, saved predictions only, 10,000 resamples): MOD leak gaps with both test sets scored on one draw of photograph groups (gaps +36.9 to +47.9 points, paired intervals almost the same as the independent ones; 58 of 455 groups are in both sets); the eight external AUROC comparisons over the 651 merged patient groups with null-centred bootstrap and permutation p. Same comparisons significant after Holm as before; the random-split comparison on whole photographs is now clearly not significant (Holm 0.11 / 0.08). Output `results/paper/stats/paired_reanalysis.*`.
- Protocol `docs/v1c_external_protocol.md` committed (f5e5066) before any split-v1c model was trained. PC runner `scripts/run_v1c_checks.ps1`, with a `-Share` option that caps training at 0.55 of GPU memory next to another project's job (7dc67d8); output streamed with `Out-Host` so failed steps are caught (the earlier `run_paired.ps1` captured output; its run was checked and is unaffected).
- PC run (pc-v1c-results 606a707): `honest_v1c_6cls` and `rel_v1c_6cls` (DINOv2-base, seed 42; MOD test 69.4% and 71.4%); v9c and both models on the 2,986 Sri Lankan photographs; DINOv2-base cross-validation with v1c groups (macro F1 0.715, accuracy 71.5%; v1 groups 0.742 / 74.4%; copied test photographs removed 0.721 / 72.0%).
- New `scripts/paired_external_v1c.py`: the protocol's eight comparisons. v9c AUROC 0.855 (crop 0.857), the same as v9 (−0.001); v9c beats the released-folder model (+0.067, +0.089). All six leakage differences favour the copy-grouped model; significant on crops only (−0.069 and −0.064), not on whole photographs (−0.042, −0.045; Holm 0.29).
- Deviation, logged in the protocol: the permutation test first swapped raw probabilities between models with different scales, giving p-values several times the bootstrap ones; it now swaps within-model ranks (Venkatraman and Begg 1996), also in `paired_reanalysis.py`. Estimates, intervals and bootstrap p unchanged; first-run values recorded in the protocol.
- Accepted on the user's word: seven framing and clinical-wording cards (introduction and 5.1 state the general lesson; conclusion in three parts; abstract "No model here is clinically validated"; 4.7 and 5.4 say the Sri Lankan test measures transfer, not diagnostic accuracy, and the specialist review is not a reference standard; cover letter), then 12 result cards (3.7, 3.8, 4.7 "Split v1c" paragraph, 5.1, 5.2, 5.4, Conclusion) and new Supplementary Section S18 (S18a–d).
- `scripts/number_check.py` traces the new result folders. Rebuilt package, upload zip and `submission/for_review_2026-12-26/`: abstract 249 words, main text 10,851; manuscript 54 pages (59 with figures), supplement 41, CBM layout 18. Number check: 804 numbers, 23 untraced.

## 2026-12-27 — submission freeze

- Paper submitted. `release/MANIFEST.json` rebuilt at the submission commit dfde189 (`make_release.py --update --no-hashes`): same 248 files and 82 prediction models; only the recorded commit changed. `verify_release.py`: 46 pass, 0 fail.
