# Independent specialist review of the Sri Lankan photographs: protocol and analysis plan

Version 2, 13 December 2026, before any specialist label exists. Version 1 (12 December, tag
`specialist-review-protocol-v1`) planned 579 photographs, two reviewers and a third for disagreements; it was
changed before any photograph was sent, to reduce the reviewers' workload (Section 8). Changes after labels arrive
are listed at the end with a date and reason; the analysis below is otherwise fixed.

**Amended 21 December 2026 (Section 7): two specialists with a joint discussion of disagreements, instead of three
with a majority vote. Where Sections 1, 3 and 6 say three reviewers or majority, Section 7 applies.**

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

**2026-12-21: files A and B were completed by the same specialist.** Written after both files were returned and
compared with each other, and before either was compared with the key, the dataset's labels or any model prediction.

- The coordinator confirmed that one specialist completed both reviewer A's and reviewer B's packages. They are
  therefore one reviewer, not two, and never contribute two votes to the majority or to the agreement between
  reviewers.
- File A is this specialist's label set. Reason: it is complete (150 answered, 2 "Cannot assess"), whereas file B has
  44 "Cannot assess", 40 of them in four consecutive ID blocks (SR-0083–0088, 0094–0098, 0100–0120, 0139–0146). In
  file A all 40 were judged adequate and given a category. The likely cause is that these photographs did not display
  in package B; this has not been confirmed.
- File B is kept unchanged and used only to describe how consistent this specialist is with themself (intra-rater
  agreement), on the 104 photographs given a category in both files: 72 of 104 agree on the four categories
  (Cohen's kappa 0.57, 95% interval 0.43–0.69) and 91 of 104 on cancer vs not cancer (0.72, 0.57–0.85). The order of
  the two readings and the time between them are still to be recorded here.
- sha256 of the files as received: A 1a4e1d67f5f5ac6e0b888f1bcfb78086baf33c15c9c097da39011b328da751e7;
  B fb03efa0cc4a74ebf42e01b1f08aeb74f477c8fd9954e501cca10dcba976ee02.

**2026-12-21: two specialists and a consensus discussion replace the three-reviewer majority.** Written after the
first specialist's files (A, B) were returned and before the second specialist's labels exist; no file had been
compared with the key, the dataset's labels or any model prediction. Reason: only one further specialist is available,
and two reviewers cannot give a two-of-three majority.

- **Reviewers.** Specialist 1 (file A, above) and specialist 2 (package C), who labels all 150 photographs alone,
  without seeing specialist 1's answers. The two do not discuss the photographs until file C is returned.
- **Agreement** is computed from the independent files A and C only, never from labels changed in the discussion:
  Cohen's kappa for the four categories and for cancer vs not cancer, with 95% intervals from a bootstrap over
  photographs. It replaces Fleiss' kappa. "Cannot assess" answers are counted per reviewer and left out of kappa.
- **Consensus discussion.** Every photograph on which the category differs between A and C, including those where only
  one answered "Cannot assess", is discussed by both specialists together. They see the photograph and both original
  answers, but not the dataset's label, the model predictions or how the sample was drawn. They record one agreed
  category, or "No agreement". The independent files are kept unchanged.
- **Reference standard.** The category given by both, or the agreed category after discussion. Photographs with "No
  agreement" or an agreed "Cannot assess" are excluded from the model analyses and counted. Cancer versus not cancer
  is derived from this category. It replaces "specialist majority" throughout Section 6.
- **Sensitivity analyses.** (1) Only photographs given the same category independently; these are likely to be the
  easier ones, so this may favour the models. (2) Only photographs judged adequate by both. (3) Unweighted. (4) Each
  specialist's own labels as the reference.
- The models, sample, weights, model measures, leak comparisons and intervals of Section 6 are unchanged.
- **Key.** `key_PRIVATE.csv` stays closed until file C is returned and the discussion is recorded.
- **Limitations to report.** One pair of specialists, no independent adjudicator, and one specialist may influence the
  other in the discussion.

**2026-12-23: specialist 2's labels returned on a copy of package A.** Written when the file arrived, before it was
compared with the key, the dataset's labels or any model prediction; it was compared only with files A and B, to
identify who completed it.

- The coordinator confirmed that the second specialist completed the file received on 23 December
  (`review_answers_A.xlsx`; spreadsheet created 16:48 and last saved 16:50 UTC on 23 December). It is labelled
  reviewer "A" and lists the photographs in package A's order, not package C's, so it was completed on a copy of
  package A. Photograph IDs are the same in every package, so the file is used as **file C (specialist 2)** without
  change. Its answers differ from specialist 1's (4 categories: 71 of 142 agree), consistent with an independent reader.
- Consequence: both specialists saw the photographs in the same order, so order effects are not balanced between them.
  This is reported as a deviation. It does not affect blinding, because package A contains no answers.
- Still to record here: whether specialist 2 worked alone without seeing specialist 1's answers, and the date(s) of
  labelling.
- The file has one column more than the browser tool's export (`diagnosis_other_text`) and is kept unchanged.
- sha256 of the file as received: 461e88a272c2430c7009a83bd5306442dadffbcae1b6c0540f26ea742767a703.

**2026-12-25: joint discussion recorded.** Written before `key_PRIVATE.csv` was opened.

- **Held** on 24 December 2026 by video call, with both specialists; the coordinator sat with one of them. Source:
  the coordinator.
- **Photographs discussed:** the 79 on which files A and C give different categories, shown with both original
  answers on the discussion page (`open_discussion.html`).
- **Result:** one agreed category for each of the 79:

  | Agreed category | Photographs |
  |---|---|
  | Potentially malignant (OPMD) | 30 |
  | Benign | 29 |
  | No agreement | 10 |
  | Cannot assess | 5 |
  | Oral cancer | 3 |
  | Healthy | 2 |

  The agreed category equals specialist 1's answer for 23 photographs and specialist 2's for 44.
- **Reference standard:** 71 photographs given the same category independently, plus the 79 agreed here. 15 are
  excluded (10 "No agreement", 5 "Cannot assess"), leaving 135.
- **Files:** the result was returned as `discussion_agreed_final.numbers` (sha256 548f400f9cd8256fd8530122431bd1cc017e82ead4e05d6e60dbca8bbb694cdc). The record used for the
  analysis is `discussion_agreed_FINAL_2026-12-24.csv` (sha256 cc5101fe127b1d9da4ddf9e3d7153fc00322a9a192c7180d762d616a0003dd68). It takes the agreed category from that file and
  the original answers from files A and C unchanged. Specialist 1's comments had been reworded in 12 rows of the
  returned file; the originals are used.
- **Earlier AI proposal:** before the discussion, an AI-generated proposal of a consensus category for each of the 79
  photographs had been prepared, marked "AI-proposed only" (`discussion_AI_proposal_2026-12-24.csv`, sha256 0776b8c7dfac070af7763b873ede17e18393bc61d392b6708ff51e6a85afe85a).
  - The agreed categories are identical to it for all 79 photographs.
  - The coordinator states that the specialists did not see the proposal and that the categories are their own.
  - Written confirmation from both specialists is to be kept with the study records.
- **Still to record:** whether specialist 2 labelled alone without seeing specialist 1's answers, and the date(s) of
  labelling.
- **Analysis:** `scripts/specialist_analysis.py`, implementing Section 6 as amended above.

## 8. Changes before any label (version 1 → 2, 13 December 2026)

- Sample reduced from 579 photographs (all 129 cancer + 150 per other category) to 150 (50 + 34 + 33 + 33), one per
  patient, and three reviewers label all photographs instead of two plus an adjudicator for disagreements. Reason:
  workload for busy clinicians (about an hour each instead of 4–5 hours) and a simpler majority-vote reference.
- Diagnosis is chosen from a list instead of typed. OPMD is written out in the tool.
