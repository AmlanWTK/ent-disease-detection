# SMART-OM patient-level leakage: analysis plan

Written 2026-12-21, before the dataset was downloaded and before any result existed. Changes after this date go in
the last section, dated, with the reason.

## 1. Question

Does splitting by photograph, instead of by patient, inflate reported performance on a third, independent oral
dataset? This is patient-level leakage (different photographs of one person in training and test), not image-copy
leakage. The Sri Lankan experiment asked the same with three seeds and different test sets for the two splits.

This is **not** an external test of the MOD models: SMART-OM has 20 oral cancer images, too few for that.

## 2. Dataset

SMART-OM (Sci Data 2026;13:676, doi 10.1038/s41597-026-06954-5; Figshare 10.6084/m9.figshare.31341790, version 1):
2,469 smartphone photographs of 331 subjects in India, up to eight mouth regions each. Published counts: 2,145
normal, 179 variation from normal, 125 OPMD, 20 oral cancer. The file name starts with the anonymized patient ID.

Known before the analysis, from the paper and the authors' public code
(github.com/Anwesh2000/SMART_OM_Dataset_Technical_Validation, "Data Analysis and Split.ipynb", read 2026-12-21):

- The 80:20 split is `train_test_split` on images, stratified by category and mouth region. Patient ID is not used.
- Best published results: 90.89% accuracy, AUC 0.91 (normal vs abnormal); 89.07% accuracy (four categories).
- Always answering "normal" gives 86.9% accuracy (2,145 / 2,469), so accuracy is not a primary measure here.
- The code lists the images in file-system order, which is not published, so the authors' exact test set cannot be
  rebuilt. We repeat their procedure, and never claim to have their split.

Licence: the Figshare licence field is empty (checked 2026-12-21). Until the authors confirm terms, only counts and
statistics are published. Images are never uploaded, shared or shown.

## 3. Checks before training

1. Number of images per category and number of patients, compared with the published counts. Differences are reported.
2. The patient key is the ID part of the file name, or ID + location if only that gives 331 subjects. If neither gives
   331, stop and settle the key here before training.
3. Byte-identical files under two IDs: the IDs are joined. Near-identical photographs under two IDs (dHash distance
   of 6 or less, same orientation) are looked at; only confirmed same-photo pairs are joined. Standard views of
   different healthy mouths can look alike, so the hash alone does not join anyone.

## 4. Part A: overlap count (no training)

The authors' procedure (80:20, by image, stratified by category and region) is repeated with 1,000 random seeds.
Reported as median and range, in the test part:

- photographs whose patient also has a photograph in training;
- abnormal photographs whose patient also has an **abnormal** photograph in training.

## 5. Part B: effect on performance

- **Task:** normal vs abnormal (variation from normal, OPMD and cancer together), the authors' first task. The
  four-category task is not trained: a test fold would hold about four cancer images.
- **Design:** 5-fold cross-validation, once with folds made by photograph and once by patient, so **both splits score
  every photograph** and the comparison is paired. Three repeats (seeds 42, 43, 44): 30 models.
- **Folds:** by photograph: stratified by category and region. By patient: stratified by the patient's most serious
  category. Validation is one eighth of the non-test part, made the same way as the test fold (about 70/10/20).
- **Recipe (fixed, same as the MOD and Sri Lankan runs):** DINOv2-base, AdamW, lr 3e-4 head / 3e-5 body, class-weighted
  loss, up to 30 epochs, early stop on validation macro F1, 224 px, no test-time augmentation. No tuning on SMART-OM.
  Photographs are first reduced to 512 px on the short side, only for speed.

**Primary measure:** AUROC, computed within each fold, averaged over folds and repeats. Gap = by photograph minus by
patient.

**Interval:** 2,000 bootstrap resamples of patients, with the same resample used for both splits and all repeats. It
covers the choice of patients, not retraining, so the gap of each repeat is also shown.

**Secondary (descriptive):** balanced accuracy, macro F1, accuracy, sensitivity for abnormal, at the model's own
decision.

**Exploratory:** sensitivity on abnormal photographs, separately for those with and without another abnormal
photograph of the same patient in training under the by-photograph split, compared with the by-patient models on the
same photographs.

## 6. How the result will be read

| Result | Statement in the paper |
|---|---|
| 95% interval of the AUROC gap above 0 | The by-photograph split inflated AUROC on a third dataset, by the gap found |
| Interval includes 0 | No inflation was detected, with the interval given; this is not proof of no effect |
| Interval below 0 | Reported as found, as evidence against a general effect |

The result is reported in the paper or supplement **whichever way it comes out**. Most photographs of a person with a
lesion are of other, normal regions, so a smaller effect than in the Sri Lankan data is plausible. The numbers apply to
our recipe and are not a correction of the authors' published results.

All three repeats are run before the primary result is interpreted. Repeats are not added or stopped because of it.

## 7. Changes to this plan

### 2026-12-22: patient ID, cancer photographs and duplicate files

Made after the file names, file hashes and first overlap count (part A) were seen, and **before any model was trained**.
The first count covered 2,401 of the 2,469 files, because 68 names did not follow the published pattern: 99.8% of test
photographs shared a patient with training. Items 1 to 5 replace Section 3 and part of Section 5.

1. **Names.** 48 of the 68 are spelling variants (`SMITA00061_R-DT`, `SMITA00127-R_UL`, `5 - DT`) and are now read.
2. **Cancer photographs are left out of part B and of the patient shares.** None of the 20 carries a patient ID
   (`Ca 2.png`, `6026.jpg`), so they cannot be split by patient. The task becomes normal vs variation from normal or
   OPMD. They still count as files in part A.
3. **Patient key.** Numbers 6 to 21 are used at both locations, and some numbers have a suffix (`SMITA00024-1`).
   - To *count* overlap, a person is number + suffix + location. If that wrongly separates one person, the overlap is
     understated.
   - To *split* by patient, everyone with the same number is kept together. If that wrongly joins two people, the split
     is only stricter.
   Both possible errors work against finding leakage in part A and against leakage in the split by patient, so matching
   331 subjects exactly is no longer a condition. The number found is reported.
4. **Files stored twice.** At least 27 photographs are byte-identical under two categories, 26 of them as normal and as a
   lesion or variation. Part A keeps every file, as the authors' code does, and also counts how often the same file is in
   training and test. Part B keeps each photograph once, under its more serious category.
5. **Look-alike pairs** from two groups are checked by eye on a local page before training. As planned, only confirmed
   same-photo pairs are joined.

Unchanged: the primary measure, folds, repeats, recipe, bootstrap and how the result is read.
