# Independent specialist review of the Sri Lankan photographs: protocol and analysis plan

Version 2, 13 December 2026, before any specialist label exists. Version 1 (12 December, tag
`specialist-review-protocol-v1`) planned 579 photographs, two reviewers and a third for disagreements; it was
changed before any photograph was sent, to reduce the reviewers' workload (Section 8). Changes after labels arrive
are listed at the end with a date and reason; the analysis below is otherwise fixed.

## 1. Purpose

The external test (manuscript Sections 3.5 and 4.7) uses the dataset's own clinical diagnosis per photograph. This
review asks three independent oral medicine specialists to label a sample of the same photographs from the image
alone, to measure how far they agree with each other and with the dataset's labels, and to re-estimate the models'
cancer detection against a specialist reference. Nothing about the models changes: weights, preprocessing, crops and
decision rules are those of the saved predictions (results/paper/external/zenodo/), fixed before any Sri Lankan
photograph was scored.

## 2. Sample

Drawn by `scripts/specialist_sample.py` (seed 2026) from the 2,986 evaluated photographs (714 patients), one
photograph per patient, patients drawn at random within each of the dataset's categories:

| Dataset category | Photographs (of all evaluated) |
|---|---|
| Oral cancer (OCA) | 50 (of 129) |
| Healthy | 34 (of 722) |
| Benign | 33 (of 748) |
| Potentially malignant (OPMD) | 33 (of 1,387) |
| **Total** | **150** |

Cancer is over-sampled so that sensitivity can be estimated; estimates for the whole test set are weighted
(Section 6). Counts as drawn: `results/paper/specialist_review/sample_summary.md`.

## 3. Reviewers and blinding

- Three oral medicine specialists (A, B, C) each label all 150 photographs independently.
- Reviewers do not take part in model development and do not see: the original file names (their prefixes give the
  category away), the dataset's labels, the patients' other photographs, the models' predictions, or each other's
  answers. They are not told how the sample was drawn.
- Each reviewer gets the photographs renamed to neutral IDs (SR-0001 ...) in their own random order, inside an
  offline browser tool (`scripts/specialist_sample.py --make-tool`): `open_me.html` shows one photograph at a time,
  every answer is a click (a text box opens only for "Other"), answers are saved in the browser and exported as
  `review_answers_<A|B|C>.csv`, with seconds per photograph. A spreadsheet version is available on request. The key
  linking IDs to photographs (`key_PRIVATE.csv`) stays with the coordinator until all three files are returned.
- Reviewers label from the whole photograph as it is, with no lesion outline.

## 4. Data access

The dataset (Zenodo record 10664056) is CC BY-NC-ND 4.0 with access on request. Before the photographs are shared,
either each reviewer requests access on Zenodo or the dataset authors are informed of the review; the photographs are
used only for this review, are not altered, and are deleted afterwards. The repository contains no images, only the
scripts, this protocol and summary counts. The coordinator checks with the institution whether ethics approval is
needed for a retrospective re-labelling of public, de-identified data, and records the answer here.

## 5. What reviewers record

| Field | Values |
|---|---|
| category | Healthy / Benign / Potentially malignant (OPMD) / Oral cancer / Cannot assess |
| specific_diagnosis | optional, chosen from a list that depends on the category (e.g. OPMD: leukoplakia, erythroplakia, erythroleukoplakia, oral lichen planus, oral lichenoid lesion, oral submucous fibrosis, actinic cheilitis, other); "Other ..." opens a text box |
| confidence_1to5 | 1 = guess, 3 = probable, 5 = certain |
| image_adequate | Yes / No (is the image good enough to judge?) |
| comments | optional free text |

Category definitions, as in the dataset: **Healthy** = normal mucosa or normal variant; **Benign** = lesion without
recognised malignant potential (e.g. aphthous ulcer, candidiasis, frictional keratosis, fibroma, mucocele);
**Potentially malignant (OPMD)** = oral potentially malignant disorder in the WHO 2020 sense, not cancer but with an
increased risk of becoming cancer (e.g. leukoplakia, erythroplakia, oral lichen planus, oral submucous fibrosis,
lichenoid lesion); **Oral cancer** = clinically malignant lesion. When a photograph shows several lesions, label the
most severe. The diagnosis lists are in `scripts/specialist_sample.py` (DIAGNOSES).

## 6. Analysis plan (fixed now)

**Reference standard.** The specialist category is the majority (at least two of three reviewers). Photographs with
no majority (three different answers) or a majority of "Cannot assess" are excluded from the model analyses and
counted. Cancer versus not cancer uses the same rule.

**Agreement.**
- Fleiss' kappa among the three reviewers, and Cohen's kappa for each pair, for the four categories and for cancer vs
  not cancer, with 95% intervals from a bootstrap over photographs.
- Agreement of the specialist majority with the dataset's category: percentage, kappa and the cross-table, for each
  dataset category.
- Per reviewer: share of "Cannot assess" and of images judged inadequate; median confidence.

**Model re-evaluation** (all six models, whole photograph and lesion crop, as in Supplementary Table S6):
- Primary: cancer-versus-rest AUROC against the specialist majority.
- Secondary: AUPRC, sensitivity, specificity, PPV and NPV at each model's own decision rule; and the same measures
  against the dataset's labels on the same 150 photographs, so the two references are compared on identical images.
- Leak comparisons: the paired AUROC differences of Supplementary Table S6c (released folders vs regrouped files;
  released folders vs group split v1; augmented random split vs group split v1; v9 vs released folders), against
  the specialist majority. With 150 photographs these are descriptive: the sample is not designed to detect the
  differences of 0.03–0.07 seen on the full set, only to show whether their direction holds.
- Weighting: each photograph is weighted by (photographs of its dataset category among the 2,986) / (sampled
  photographs of that category). AUROC, AUPRC, sensitivity, specificity, PPV and NPV are computed with these
  weights, so they estimate the full test set; unweighted values are reported alongside.
- Intervals: 2,000 bootstrap resamples of photographs (one per patient), stratified by dataset category.

**Pre-specified sensitivity analyses.** (1) Only photographs on which all three reviewers agree. (2) Only photographs
judged adequate by at least two reviewers. (3) Unweighted.

**Reporting.** The manuscript will report agreement, the primary AUROCs and the direction of the leak comparisons
against the specialist reference next to the existing results, whichever way they turn out; any deviation from this
plan is listed below and in the paper.

## 7. Changes after labels arrive

(none yet)

## 8. Changes before any label (version 1 → 2, 13 December 2026)

- Sample reduced from 579 photographs (all 129 cancer + 150 per other category) to 150 (50 + 34 + 33 + 33), one per
  patient, and three reviewers label all photographs instead of two plus an adjudicator for disagreements. Reason:
  workload for busy clinicians (about an hour each instead of 4–5 hours) and a simpler majority-vote reference.
- Diagnosis is chosen from a list instead of typed. OPMD is written out in the tool.
