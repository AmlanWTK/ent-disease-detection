# Paper outline: leakage audit and honest benchmark for the MOD dataset

Draft 1, 2026-12-07; updated 2026-12-08 with the authors' own augmented release. All numbers come from files in `results/paper/` (leak experiment, statistics) and
`results/models/` (v1–v9); the source of each table and figure is listed below. Authors and affiliations are
left out of the repo on purpose.

## Working title (pick one)

1. *99% Is a Split Artifact: A Leakage Audit and Honest Benchmark for the Mouth and Oral Diseases (MOD) Dataset*
2. *How Much of the Reported Accuracy on MOD Is Leakage? Same Model, Four Splits*
3. *Augmented Copies Across Splits Inflate Oral Disease Classification on MOD by 30 Points*

## The claim in one sentence

On the dataset authors' own augmented release, every test image comes from a photo that also has images in training;
the same model scores 99.6% on the release's folders and 70.6% when the same files are regrouped by photo; once leakage is removed, the honest 74-photo test set cannot statistically separate models that differ by
less than about 10 points.

## Contributions

1. **Audit of MOD as distributed.** 26% of the shipped test images (14 of 54) are copies of training images (4
   identical files, 10 flipped/rotated/near copies), concentrated in four classes; 13% of validation images (7 of 55)
   too; 3 copy pairs carry different labels.
2. **The augmented release itself.** All 1028 released test images belong to one of 452 original photos that also
   have images in the released Training/Validation folders (traced by Keras file name + flip/rotation hash). Same
   model: 99.6% on the release's folders vs 70.6% (7 classes) / 73.3% (6 classes) on the same files regrouped by
   photo.
3. **Controlled experiment.** One model and one recipe on four splits (leakage-free group split, shipped folders,
   augmented MOD split by group, augmented MOD split at random as in the published papers), with 7 and 6 classes. The
   random split reproduces the published 97.9–99.9%; the group split of the very same images gives 69.6%.
4. **Honest benchmark.** A leakage-free group split (released as a CSV with image hashes, no images), cross-validation
   on 427 photos, and a fixed 74-photo test set; best result 79.7–81.1% accuracy, macro F1 0.81–0.82 (CV macro F1
   0.825).
5. **Statistics that match the data size.** Intervals that resample photos (not augmented images), McNemar tests with
   Holm correction (0 of 37 model pairs differ significantly), and abstention: with a threshold chosen without test
   images, the model answers 42% of test photos at 100% accuracy.
6. **A checklist** for anyone evaluating on MOD (or any dataset shipped with augmented copies).

## Abstract (draft, ~250 words)

The Mouth and Oral Diseases (MOD) dataset is a public benchmark of 517 clinical photographs in seven classes,
distributed as about 5,000 augmented images, on which recent studies report 97.9–99.9% accuracy. We audit MOD and
measure how much of this performance survives when copies of a photo are kept out of the test set. Using a
flip- and rotation-invariant perceptual hash, we find that 26% of the test images shipped with the dataset are
identical or near-identical copies of training images, and that three copy pairs carry conflicting labels. In the
dataset authors' own augmented release (5,143 images), all 1,028 test images derive from photos that also appear in
its training or validation folders. One model (DINOv2-base, fixed recipe) scores 99.6% on the release's own split,
reproducing the published results, but 70.6% (95% CI 61–80) when the same files are regrouped so that all copies of a
photo fall on one side, a 29-point gap; a controlled re-augmentation gives the same picture (99.9% vs 69.6%). On the shipped folders the model scores 83–85%, but
100% on the leaked test images and 78–80% on the rest. On a leakage-free group split, our best model reaches 79.7%
accuracy (macro F1 0.81; cross-validated macro F1 0.83). With only 74 independent test photos, none of the 37
pairwise model comparisons is significant after correction, so claimed improvements of a few points on MOD cannot be
verified. Selective prediction helps: with a confidence threshold set on out-of-fold predictions, the model answers
42% of test photos with no errors. We release the group split, hashes and code, and propose a checklist for
leakage-free evaluation on augmented medical image datasets.

## Sections

### 1. Introduction (~1 page)
- Oral disease screening from photos; MOD is the main public multi-class benchmark and is still used in 2025–2026
  papers.
- Reported results are near-perfect (table in §2), far above what clinicians or comparable datasets suggest.
- MOD ships augmented copies already split into folders; a random split of an augmented set puts copies of one photo
  on both sides.
- What we do (the five contributions) and the headline numbers.

### 2. Related work (~1 page)
- **Published MOD results:** Rashid et al. 2024 (99.51%), Yadav et al. 2025 LWENet (97.86%), Asif et al. 2025
  OralTransNet (99.03%), Meta-SAM 2025 (99.7% headline, 91.15% on a held-out test), Sulochana & Sumathi 2026
  SV-OnionNet (99.94%). Table: model, reported accuracy, split as described. Source: `docs/mod_literature.md`.
  **To do:** confirm each split from the full texts.
- **Leakage in medical imaging:** augmentation before splitting, patient-level vs image-level splits, duplicates in
  public datasets (general literature; add 3–5 well-known references).
- **Leakage in oral imaging:** Mutawa et al. 2026 (*Computers*, other oral dataset, pHash audit), SN Computer Science
  2026 (oral cancer histopathology), Yadav/Pramanick/Swetapadma (matched-arm study, no MOD). Position: the problem is
  known in general; MOD has not been audited, and no study has run the same model on the published and the honest
  split of the same data.

### 3. Dataset and audit (~1 page)
- MOD: 7 classes (CaS, CoS, Gum, MC, OC, OLP, OT), 517 files in Training/Validation/Testing folders; the augmented
  release (~5,143 images).
- **Copy detection:** difference hash (dHash) on the central 80% of the image, made invariant to flips and 90°
  rotations (minimum over the 8 orientations), Hamming distance ≤ 6, plus MD5 for identical files; union-find into
  groups. Show the threshold choice (visual check of pairs near the threshold) and the limitation (heavier edits,
  crops of the same lesion may be missed).
- 15 identical duplicates removed → 501 photos (number of groups: from `split_v1`); the group split v1: train 351 / val 76 / test 74,
  stratified by class, every group on one side.
- **Audit results:** per-class leak table (CaS 50%, CoS 50%, MC 44%, OC 33%, others 0%), 3 cross-label pairs
  (MC/OC ×2, OLP/OT) → motivates the 6-class variant with MC+OC merged. Source: `results/paper/leak/audit.txt`.

### 4. Experimental setup (~1 page)
- **Four protocols:** (a) group split v1; (b) shipped folders; (c) augmented MOD (each photo + 9 flipped / rotated /
  sheared / zoomed copies, 5,010 images) split by group; (d) the same augmented images split at random, stratified
  70/15/15, as published.
- **Model and recipe, identical across protocols:** DINOv2-base (self-supervised pretraining on LVD-142M), 224 px,
  lr 3e-4 with backbone lr ×0.1, up to 30 epochs, early stopping on validation macro F1, one network. 7 and 6 classes.
- **Honest benchmark models** (v1–v9): MobileNetV3 → DINOv2-small → DINOv2-base, ensembles of 5–10 cross-validation
  models, flip TTA; selection by 5-fold group cross-validation on the 427 train+val photos, test set fixed across
  versions. Optional cancer boost (cancer probability weight tuned on out-of-fold predictions).
- **Statistics:** bootstrap (2,000 resamples) over photo groups for accuracy and macro F1; Wilson intervals for
  per-class recall; ECE and Brier score; exact McNemar with Holm correction and paired bootstrap ΔF1 for models on the
  same test photos; abstention threshold chosen on out-of-fold predictions for 90% / 95% target accuracy, then applied
  once to test.

### 5. Results (~2–3 pages)
- **5.0 The released augmented MOD (Table 2, first rows; the core result).** 526 Keras name stems (median 10 copies),
  512 of them spread over more than one folder; 1028/1028 test images leaked (hash alone: 21). Its folders 99.6%
  (98.9–100.0) vs regrouped by photo 70.6% (61–80) / 73.3% (64–82) for 7 / 6 classes. Name grouping checked against
  the hash: 22 of 25 stems agree (the 3 exceptions are single, label-conflicting matches).
- **5.1 Same model, four splits (controlled, our own augmentation).** Random 99.9% (99.6–100.0) vs group 69.6% (60–79) on the
  same images: +30.3 points. Shipped 83.3% / 85.2% vs ours 74.3% (7 / 6 classes): +9.0 / +10.9. The random split's
  752 test images come from 393 photos, each also present in training.
- **5.2 Where the shipped-folder gain comes from (Table 3).** Leaked test images 14/14 correct (100%); the rest 77.5%
  (7 classes) / 80.0% (6 classes), close to the honest 74.3%.
- **5.3 Augmentation does not help an honest test.** Augmented group split 69.6% vs plain group split 74.3% (not
  significant; different test sets of the same 74 photos).
- **5.4 Honest benchmark (Table 4).** v1 62.2% → v9 79.7% (macro F1 0.809, CV 0.825); v7 81.1% / 0.818. Per-class
  recall of v9 with Wilson intervals (cold sores 100%, canker sores 83%, lichen planus 79%, thrush 78%, cancer 75%,
  gingivostomatitis 67%). 7 vs 6 classes: same accuracy (74.3%).
- **5.5 What 74 test photos can and cannot show.** 95% CI width ~±10 points; 0 of 37 pairwise comparisons significant
  after Holm (smallest raw p 0.021, v3 vs v9). Consequence: model choice must rest on cross-validation, and published
  gains of 0.5–2 points on MOD are not testable even without leakage.
- **5.6 Selective prediction (Figure 3, Table 5).** Coverage curve of v9; threshold 0.76 (from out-of-fold) → 42% of
  test photos answered, 31/31 correct; threshold 0.52 → 68% answered at 92%. Calibration: ECE 0.06–0.17.

### 6. Discussion (~1 page)
- Why random splits of augmented sets fail: the model recognises the photo, not the disease.
- **Checklist** for MOD and similar datasets: (1) split originals before augmenting; (2) hash for flipped/rotated
  copies, not only identical files; (3) report the number of independent test photos; (4) resample photos for
  intervals; (5) test differences between models (McNemar / paired bootstrap); (6) use cross-validation for
  selection; (7) release the split.
- Clinical meaning: ~80% on 6 classes from clinic photos; abstention makes it usable as a triage aid ("not sure, see a
  dentist").
- **Limitations:** one dataset; 74 test photos; hash threshold can miss heavily edited copies or merge different
  lesions of one patient (no patient IDs in MOD, so photos of one patient may still cross splits); published splits
  partly inferred from text; the honest test set was seen across our nine versions (selection on CV limits but does
  not remove this); no external or prospective validation.

### 7. Conclusion (~1 paragraph)
The near-perfect MOD results measure memorisation of augmented copies; honest performance is about 75–80%. Release of
the split and code.

## Tables and figures

| # | What | Source |
|---|---|---|
| Table 1 | Published MOD results and their splits | `docs/mod_literature.md` (confirm with full texts) |
| Table 2 | Same model on six splits (incl. the released augmented MOD) × 7/6 classes, with photo counts and intervals | `results/paper/leak/leak_table.md`, `leak.json` |
| Table 3 | Shipped test: leaked vs rest | `leak_table.md` (columns "Accuracy on those / on the rest") |
| Table 4 | Honest benchmark v1–v9: accuracy, macro F1 (CI), CV F1 | `results/paper/stats/stats.md` §1, `docs/VERSION_CHANGES.md` |
| Table 5 | Abstention thresholds chosen on out-of-fold predictions | `stats.md` §3 |
| Suppl. | All 37 McNemar comparisons; per-class recall; audit list of leaked files | `stats.md` §2, `audit.txt` |
| Figure 1 | Leaked test/training pairs side by side | `results/paper/leak/audit_examples.png` |
| Figure 2 | (a) six splits, accuracy with photo-level intervals; (b) shipped test: leaked vs rest | `results/paper/figures/fig2_splits.png/.pdf` (`scripts/paper_figures.py`) |
| Figure 3 | Coverage vs accuracy curve | `results/paper/stats/coverage.png` |
| Figure 4 | Pipeline: hashing → groups → split → evaluation, with the audit and the published protocol | `results/paper/figures/fig4_pipeline.png/.pdf` |

## Where to submit (in order)

1. *Scientific Reports* (LWENet was published there; reviewers know MOD) or *Computers in Biology and Medicine*.
2. *Diagnostics* / *Bioengineering* (MDPI, faster) or *PLOS ONE* (judges soundness, not novelty: fits a replication
   and audit study well).
3. Short version for a workshop on reproducibility / data quality in medical imaging (e.g. at MICCAI) if a quick
   venue is needed first.

## Still to do before writing the full draft

1. Full texts of Rashid 2024, OralTransNet, Meta-SAM, SV-OnionNet (MIST library): confirm each split for Table 1.
2. ~~Figures 2 and 4~~ done (`python scripts/paper_figures.py`, `--classes 6` for the 6-class version).
3. A short hash-threshold check: number of copy pairs at distance 4 / 6 / 8, with example pairs (supplement).
4. Decide whether to run a second seed of the four-split experiment (shows the 30-point gap is not a seed effect;
   ~2 h on the remote PC).
4b. Architecture × seed sweep coded (`arch_sweep.py`, figure 5); waiting for the run.
5. ~~Released augmented MOD~~ done 2026-12-08 (`released_mod.py`, MODEL_LOG `paper_leak_released`). Still: a
   supplementary sheet of name-stem groups and the 3 disagreeing stems, checked by eye.
6. Release package: `split_v1/split.csv` + hashes + code (no images, research-only licence).
