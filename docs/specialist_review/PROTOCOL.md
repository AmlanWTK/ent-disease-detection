# Independent specialist review of the Sri Lankan photographs: protocol and analysis plan

Version 1, written 12 December 2026, before any specialist label exists. Changes after labels arrive are listed at
the end with a date and reason; the analysis below is otherwise fixed.

## 1. Purpose

The external test (manuscript Sections 3.5 and 4.7) uses the dataset's own clinical diagnosis per photograph. This
review asks independent oral medicine specialists to label a sample of the same photographs from the image alone, to
measure how far they agree with the dataset's labels and to re-evaluate the six externally tested models against an
adjudicated reference. Nothing about the models changes: weights, preprocessing, crops and decision rules are those
of the saved predictions (results/paper/external/zenodo/), fixed before any Sri Lankan photograph was scored.

## 2. Sample

Drawn by `scripts/specialist_sample.py` (seed 2026) from the 2,986 evaluated photographs (714 patients):

| Stratum | Photographs |
|---|---|
| Oral cancer (dataset category OCA) | all 129 |
| Healthy | 150, one per patient |
| Benign | 150, one per patient |
| Potentially malignant (OPMD) | 150, one per patient where possible |

Drawn on 12 December 2026: 579 photographs (129 + 150 + 150 + 150; every non-cancer photograph from a different patient); counts in `results/paper/specialist_review/sample_summary.md`.
Non-cancer photographs are under-sampled, so estimates for the whole test set are weighted (Section 6).

## 3. Reviewers and blinding

- Two oral medicine specialists (A and B) label independently. A third specialist (C) labels only the photographs on
  which A and B disagree about the category, without seeing their answers.
- Reviewers do not take part in model development and do not see: the original file names (their prefixes give the
  category away), the dataset's labels, the patients' other photographs, the models' predictions, or each other's
  answers.
- Each reviewer gets the photographs renamed to neutral IDs (SR-0001 ...) in their own random order, inside an
  offline browser tool (`scripts/specialist_sample.py --make-tool`: open_me.html shows one photograph at a time,
  saves answers in the browser and exports `review_answers_<A|B>.csv`; it also records seconds per photograph), or
  as a spreadsheet sheet if they prefer. The key linking IDs to photographs (`key_PRIVATE.csv`) stays with the coordinator until
  every sheet is returned.
- Reviewers label from the whole photograph as it is, with no lesion outline.

## 4. Data access

The dataset (Zenodo record 10664056) is CC BY-NC-ND 4.0 with access on request. Each reviewer should request and be
granted access themselves before receiving the renamed photographs; the photographs are used only for this review,
are not altered, and are deleted afterwards. The repository contains no images, only the script, this protocol and
summary counts. The coordinator checks with the institution whether ethics approval is needed for a retrospective
re-labelling of public, de-identified data, and records the answer here.

## 5. What reviewers record (sheet columns)

| Column | Values |
|---|---|
| category | Healthy / Benign / OPMD / Oral cancer / Cannot assess |
| specific_diagnosis | free text (e.g. leukoplakia, lichen planus, aphthous ulcer, squamous cell carcinoma) |
| confidence_1to5 | 1 = guess ... 5 = certain |
| image_adequate | Yes / No (is the image good enough to judge?) |
| comments | free text |

Category definitions, as in the dataset: **Healthy** = normal mucosa or normal variant; **Benign** = lesion without
recognised malignant potential (e.g. aphthous ulcer, candidiasis, frictional keratosis, fibroma, mucocele);
**OPMD** = oral potentially malignant disorder in the WHO 2020 sense (e.g. leukoplakia, erythroplakia, oral lichen
planus, oral submucous fibrosis, lichenoid lesion); **Oral cancer** = clinically malignant lesion. When a photograph
shows several lesions, label the most severe.

## 6. Analysis plan (fixed now)

**Reference standard.** The adjudicated category: the A–B category when they agree; otherwise C's category.
Photographs called "Cannot assess" by the deciding reviewer(s) are excluded from the model analyses and counted.

**Agreement.**
- Cohen's kappa between A and B, four categories and cancer vs not cancer, with 95% intervals from a bootstrap over
  patients.
- Agreement of the adjudicated category with the dataset's category: percentage, kappa and the cross-table;
  separately for each stratum.

**Model re-evaluation** (all six models, whole photograph and lesion crop, as in Supplementary Table S6):
- Primary: cancer-versus-rest AUROC against the adjudicated reference.
- Secondary: AUPRC, sensitivity, specificity, PPV and NPV at each model's own decision rule; the same measures against
  the dataset's labels on the same photographs, so the two references are compared on identical images.
- Leak comparisons: the paired AUROC differences of Supplementary Table S6c (released folders vs regrouped files;
  released folders vs group split v1; augmented random split vs group split v1; v9 vs released folders), against
  the adjudicated reference.
- Weighting: each non-cancer photograph is weighted by (photographs of its category among the 2,986) / (sampled
  photographs of that category); cancer photographs weight 1. AUROC, AUPRC, specificity, PPV and NPV are computed
  with these weights, so they estimate the full test set. Unweighted values are reported alongside.
- Intervals: 2,000 bootstrap resamples over patients, stratified by sampling stratum. No multiple-comparison
  correction beyond the Holm correction already used for S6c; other comparisons are descriptive.

**Pre-specified sensitivity analyses.** (1) Only photographs that A and B labelled the same way without
adjudication. (2) Only photographs judged adequate by both. (3) Unweighted.

**Reporting.** The manuscript will report agreement, the primary AUROCs and the leak comparisons against the
adjudicated reference next to the existing results, whichever way they turn out; any deviation from this plan is
listed below and in the paper.

## 7. Changes after labels arrive

(none yet)
