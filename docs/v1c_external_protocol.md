# External test and cross-validation with split v1c: protocol (fixed before any result)

Written 2026-12-26, in response to the third review, before any model below was trained or scored. Committed to git
before the PC run, so the plan can be checked against its date. Any change after the first result is recorded in
Section 6 with its reason.

## 1. Question

The external test (paper Section 4.7) used models trained on split v1, where 12 of the 74 test photographs still had
an edited copy in training or validation. Does the picture hold when the copy-grouped models use split v1c, in which
those copies are grouped together? And do cross-validation estimates change when the folds use the v1c copy groups?

## 2. Models (no others, no choice among seeds)

| Name | What | Training |
|---|---|---|
| `mouth_mod_v9c_dinov2_base_x10` | final model v9c, as trained for the paper | none: the existing model is scored as it is |
| `honest_v1c_6cls` | DINOv2-base on group split v1c | new: seed 42 |
| `rel_v1c_6cls` | DINOv2-base on the released augmented files regrouped by split v1c | new: seed 42 |

The two new models use the recipe of the 6-class leak-experiment models already in the paper (`honest_6cls`,
`rel_v1_6cls`): `src/mouth/train_classifier.py --arch dinov2_base --epochs 30 --lr 3e-4 --backbone-lr-mult 0.1
--merge MC,OC=cancer --seed 42`, 224 px, early stopping on validation macro F1, no test-time augmentation. Split files:
`data/mouth/leak_experiment/honest_v1c.csv` and `rel_v1c.csv`, the files the split-v1c sweep used. The released-folder
model (`rel_shipped_6cls`) and the random-split model (`aug_random_6cls`) do not depend on v1 or v1c and are reused as
they are.

## 3. External evaluation (unchanged from the paper)

`scripts/external_eval.py`, unchanged: the same 2,986 Sri Lankan photographs (the 14 within dHash 6 of a MOD photograph
removed), the same label mapping, whole photographs and lesion crops, the same measures and decision rules. No Sri Lankan
outcome is used for any choice. Output: `results/paper/external/zenodo_v1c/`.

## 4. Comparisons

Cancer-versus-rest AUROC, paired on the same photographs, bootstrap over the 651 merged patient groups
(`release/sri_lanka_splits`), 10,000 resamples; null-centred bootstrap p and permutation p (scores swapped for all
photographs of a random half of the patient groups); Holm over the 8 primary comparisons
(`scripts/paired_reanalysis.py`).

Primary, for whole photographs and for crops:

1. `rel_shipped_6cls` vs `rel_v1c_6cls` (same released files: own folders vs regrouped by v1c)
2. `rel_shipped_6cls` vs `honest_v1c_6cls`
3. `aug_random_6cls` vs `honest_v1c_6cls`
4. `mouth_mod_v9c_dinov2_base_x10` vs `rel_shipped_6cls`

Secondary, descriptive only (interval, no test): v9c vs v9; `honest_v1c_6cls` vs `honest_6cls`; `rel_v1c_6cls` vs
`rel_v1_6cls`; and each new model's AUROC, sensitivity and specificity as `external_eval.py` reports them.

## 5. Cross-validation with v1c groups

`scripts/cv_benchmark.py --split data/mouth/mod/split_v1c/split.csv --archs dinov2_base --repeats 3`: DINOv2-base
only, 5 folds x 3 repeats (15 runs), folds stratified by class at the v1c group level, same recipe and 6 classes as the
benchmark in Supplementary Section S8. Reported: mean and SD of fold macro F1 and accuracy, set beside the S8
DINOv2-base values (v1 groups), descriptively. Output: `results/paper/cv_benchmark_v1c/`.

## 6. Reporting and changes

All results are reported whatever their direction, including a worse external result for v9c or the v1c models. A
model that fails to train is reported as failed, not replaced.

Changes after the first result:

1. 2026-12-26, after the first run of `scripts/paired_external_v1c.py`: the permutation test swapped the two models'
   raw cancer probabilities between them. The two models' probability scales differ, so the swapped scores were not
   exchangeable under the null, and the permutation p-values were several times larger than the bootstrap ones (for
   example 0.054 against 0.0005). The test now swaps each model's within-model ranks (Venkatraman and Begg 1996),
   which AUROC depends on alone; the observed differences, the bootstrap intervals and the bootstrap p-values are
   unchanged, and the same correction was applied to `scripts/paired_reanalysis.py`. The first version was not saved; its
   raw-score permutation p-values (Holm) for the 8 primary comparisons, in table order, were 0.92, 0.92, 1.00,
   0.005 (whole) and 0.33, 0.62, 1.00, 0.0008 (crop). No model, comparison or measure was changed.
