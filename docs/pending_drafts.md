# Fill-in drafts for the [PENDING] parts (2026-12-09)

These texts were written before the results exist. Rules for using them:

- Copy each `{{blank}}` from the named results file. Do not round differently from the tables.
- Where a draft offers **A** / **B** wording, pick the one the numbers support. If neither fits, rewrite. Never bend a
  number to fit a sentence.
- "Significant" only where a test says so. Otherwise give the interval and let it speak.
- After filling, delete the [PENDING] marker in the manuscript or supplement doc and rebuild the Word files
  (`python scripts/manuscript_docx.py`).

---

## Main text 4.8: patient leakage on the Sri Lankan photographs

Source: `results/paper/zenodo_leak/zenodo_leak_table.md`

> To test whether the effect is specific to MOD's augmented copies, we repeated the comparison on the Sri Lankan
> photographs, which carry patient IDs ({{photos}} photographs of {{patients}} patients, four categories). With the
> same recipe and seed, the photographs were split at random ({{n_train}} / {{n_val}} / {{n_test}}) or by patient.
> In the random split, {{k}} of {{n_test}} test photographs ({{share}}%) had another photograph of the same patient
> in training.
>
> **A (gap clear):** Accuracy was {{acc_image}}% on the random split and {{acc_patient}}% on the patient split, a gap
> of {{gap_mean}} points (range {{gap_min}} to {{gap_max}} over {{n_seeds}} seeds). On the random split, test
> photographs whose patient was in training scored {{acc_in}}%, against {{acc_out}}% for the rest.
>
> **B (gap small or mixed):** The gap was small: {{gap_mean}} points (range {{gap_min}} to {{gap_max}} over
> {{n_seeds}} seeds), within the patient-level intervals. Here, without augmented copies, other photographs of the
> same patient inflated accuracy far less than MOD's copies did.
>
> {{near_copies}} test photographs had a near-identical training photograph (hash distance ≤ 6).

If **B**, also soften the abstract and the conclusion so they do not claim that patient leakage generalises.

**Caveat to add either way.** The two test sets differ in size and mix: seed 43 had 451 photos (20 OCA, 110 Healthy) in
the random split against 669 (11 OCA, 200 Healthy) in the patient split. Splitting whole patients cannot hit the
category quotas exactly. So the accuracy gap is partly a change of test mix. Lead with **balanced accuracy** (mean
recall per class, now in the table; it does not depend on the mix). Macro F1 is not mix-free either: OCA precision
falls when cancers are rarer in the test set. Then add:

> Because whole patients were kept together, the patient-level test sets differ in size and category mix from the
> random ones ({{n_test_patient}} vs {{n_test_image}} photographs; {{oca_patient}} vs {{oca_image}} cancers), so we
> lead with balanced accuracy (mean recall per class), which does not depend on the mix.

## Main text, after 4.6: cancer versus the rest on MOD

Source: `results/paper/stats/cancer_calibration.md`

> On the 74 MOD test photographs, the cancer-versus-rest AUROC of v9 was {{auroc}} ({{lo}}–{{hi}}). At the argmax
> decision, sensitivity was {{sens}}% ({{k_sens}}/{{n_cancer}}) and specificity {{spec}}%. The test set holds
> {{n_cancer}} cancer photographs, so these intervals are wide. Temperature scaling fitted on out-of-fold predictions
> (T = {{T}}) changed ECE from {{ece_before}} to {{ece_after}} without changing any prediction.

## Supplement S3: copy detector check

Source: `results/paper/detector/detector_check.md`

> At the threshold used (≤ 6), the hash found {{r_flip}}% of mirrored and flipped copies, {{r_rot90}}% of 90°/180°/270°
> rotations, {{r_rot20}}% of ±20° rotations, {{r_shear}}% of sheared and {{r_zoom}}% of zoomed copies. Of the edits the
> release did not use, it found {{r_bright}}% (brightness), {{r_jpeg}}% (JPEG) and {{r_half}}% (half size). The
> embedding found {{e_all}}% of all copies. Between different photographs, {{false_hash}} pairs fell within the hash
> threshold and {{false_emb}} within the embedding threshold, {{cross_class}} of them across classes. {{n_close}} of the
> 74 test photographs of split v1 have a training or validation photograph within either threshold. By eye, these are
> {{eye_verdict: e.g. "different lesions photographed in similar views" / "N likely the same lesion"}}.

If the eye check finds the same lesion on both sides, report the count. Then rerun the honest-benchmark numbers without
those test photographs, or say in 5.3 that split v1 may keep a few pairs like this.

## Supplement S5c: cancer and calibration, all models

Source: `results/paper/stats/cancer_calibration.md` (the table can be pasted as is). Lead sentence:

> Cancer-versus-rest AUROC on the 74 test photographs ranged from {{min}} (model {{m_min}}) to {{max}} (model
> {{m_max}}), with intervals overlapping for every model. Temperature scaling lowered ECE for {{k}} of {{n}} models.

## Supplement S6: external test tables

Source: `results/paper/external/zenodo/external_table.md` (paste the tables). Lead sentence:

> With intervals resampling the 714 patients, cancer AUROC ranged from {{min}} to {{max}}. After Holm correction,
> {{k}} of {{n}} paired comparisons were significant; the model trained on the released folders vs our best model:
> {{diff}} ({{lo}} to {{hi}}), p = {{p_holm}}.

## Supplement S7: patient leakage table

Source: `results/paper/zenodo_leak/zenodo_leak_table.md` (paste the table and the gap list as they are).

## Supplement S8 and main text: cross-validation benchmark

Source: `results/paper/cv_benchmark/cv_benchmark.md`

> Over 3 × 5-fold group cross-validation on all 501 photographs (6 classes), mean fold macro F1 ranged from
> {{min}} ({{arch_min}}) to {{max}} ({{arch_max}}). **A:** {{arch_max}} was better than {{k}} of the other five after
> correction (corrected repeated k-fold t-test, Holm). **B:** No pairwise difference was significant after correction.
> The ranking agrees / does not agree with the single 74-photograph test split (Table 2).

Main text, end of 4.4, one sentence: "Repeated cross-validation over all 501 photographs gives the same picture
(Supplementary Table S8): {{one-line summary}}."

## Main text 4.2 and Supplement S9: nearest-neighbour test

Source: `results/paper/nn_test/nn_test.md` (run `python scripts\run_and_push.py --steps nn_test --no-wait` on the PC
after cv_benchmark has pushed). Add one sentence at the end of 4.2, and a line to Methods 3.7.

Methods 3.7, new bullet:

> - **Nearest-neighbour test:** with frozen DINOv2-small embeddings and no training, each test image takes the class of
>   its most similar training image (cosine); intervals resample photographs.

4.2, last sentence. **A** (expected: the lookup nearly matches the fine-tuned model on the released folders):

> A classifier with no training at all, which gives each test image the label of its most similar training image,
> scored {{acc_shipped}} on the released folders, where the nearest training image was a copy of the same photograph
> for {{share_own}} of test images, but {{acc_v1}} on the same files regrouped by photograph (Supplementary Table S9):
> the released split rewards finding the copy, not recognising the disease.

**B** (if the lookup stays well below the fine-tuned model on the released folders):

> A classifier with no training, which gives each test image the label of its most similar training image, scored
> {{acc_shipped}} on the released folders and {{acc_v1}} regrouped by photograph (Supplementary Table S9); the nearest
> training image was a copy of the same photograph for {{share_own}} of released test images, so copies explain part,
> but not all, of the fine-tuned score.

Supplement S9 lead: "Frozen DINOv2-small, 1-nearest neighbour (cosine), no training. Intervals resample photographs.
Fine-tuned DINOv2-base accuracy is the mean of three seeds from the sweep (Section 4.3)." Paste the table as it is.
