# Pre-submission review (2026-12-08)

A critical reviewer's assessment of the planned paper (`docs/paper_outline.md`) and the evidence behind it (`results/paper/`,
`results/models/`). There is no full manuscript yet, so this reviews the claims, design and evidence as the outline
states them. Where something cannot be checked from these files, it says so.

Severity: **Critical** (likely rejection on its own) · **Major** (must fix) · **Moderate** (a reviewer will ask) · **Minor**.
Type: **[E]** new experiment or analysis needed · **[W]** fixable by rewriting or clarifying.

## A. Contribution and novelty

**A1. The "as published" protocol is our simulation, not the published data. Critical [E].**
- *Where:* §4 protocol (d), Table 2, the title, the abstract ("as the published studies did").
- *Problem:* we made our own 9 augmented copies per photo with our own `augment()` and split them at random. The
  published papers used the **released augmented MOD** (~5,143 images, made by the dataset authors). Our audit and
  "shipped" protocol use the 516-file original release, not that augmented release.
- *Why it matters:* a reviewer will say we showed that *a* random split of *an* augmented set leaks, which is known,
  not that the *published* results on *MOD as they used it* are inflated. The paper's specific claim rests on this.
- *Fix:* download the released augmented MOD (Kaggle). Audit its Training/Validation/Testing folders (`--audit-extra`
  already supports this). Train on its own shipped split and on a group split of the same files. This needs no
  permission and is the single most valuable addition.

**A2. The general finding is known; novelty is limited to "the first MOD audit". Major [W].**
- *Where:* §1 and the contributions.
- *Problem:* leakage from augmenting before splitting has already been shown in oral imaging: Mutawa 2026 (pHash
  audit on another oral dataset), SN Comput Sci 2026 (histopathology), and the Yadav et al. matched-arm study. "First
  for MOD" is a dataset-specific contribution, and "no one has audited MOD" rests on our own search.
- *Fix:* state the contribution narrowly and early. Document the search (databases, terms, date, hits) as a short
  PRISMA-style appendix. Make the controlled four-split experiment, plus A1, the centre of the paper.

**A3. The published splits are not verified. Critical [E/W].**
- *Where:* Table 1, §2, title option 1 ("99% is a split artifact").
- *Problem:* for Rashid 2024, OralTransNet, Meta-SAM and SV-OnionNet, the split is inferred from abstracts or not
  known at all. Only LWENet (augmented before CV) is documented. Saying that specific papers' numbers are artifacts
  without reading how they split is a fairness and integrity problem; reviewers or authors will push back.
- *Fix:* get the full texts (MIST library). In Table 1, mark each paper "confirmed / inferred / unknown". Word the
  claims per paper. Until then, avoid accusatory titles.

## B. Methodology

**B1. The copy detector is not validated. Major [E].**
- *Where:* §3 (dHash, distance ≤ 6, central 80%).
- *Problem:* there is no precision or recall for the detector. Missed copies (crops, colour changes, shear and zoom,
  i.e. the very augmentations MOD used) would leave leaks inside our "leakage-free" split. False merges would only cost
  data. The threshold was set by eye.
- *Fix:*
  - Manually label the pairs at distances 0–12 and report precision per distance.
  - Estimate recall by planting known augmented copies and checking how many are found.
  - Rerun the honest results at thresholds 4, 6, 8 and 10.
  - Add a second detector (DINOv2 embedding cosine similarity), and manually check its top pairs that dHash missed.

**B2. Photos of the same patient or lesion can still cross splits. Major [E/W].**
- *Where:* §3, limitations.
- *Problem:* MOD has no patient IDs and is partly web-sourced. Two different shots of one lesion are not hash copies.
  The honest numbers are therefore an upper bound, not "leakage-free".
- *Fix:* run the embedding near-neighbour audit (B1) between our train and test sets, and report how many test photos
  have a very close training neighbour, plus accuracy with and without those. Call the split "copy-free" rather than
  "leakage-free" unless this check passes.

**B3. The pretraining data may contain MOD images. Moderate [W, partly E].**
- *Where:* §4 (DINOv2, LVD-142M).
- *Problem:* MOD is partly web-sourced, and LVD-142M was curated from web images. If MOD photos were in pretraining,
  all honest numbers are slightly optimistic. This cannot be verified directly.
- *Fix:* state it as a limitation. Repeat the key result with an ImageNet-1k-supervised backbone (see C1); if the gap
  holds, contamination does not drive the conclusion.

**B4. Our augmentation does not match the dataset authors'. Moderate [E].**
- *Where:* §4 protocol (c)/(d).
- *Problem:* flips, rotations, shear and zoom with our own parameters. Our hash may find our own copies more easily
  than theirs. A1 fixes this.

**B5. The recipe was tuned on the honest split. Minor [W].**
- *Where:* §4.
- *Problem:* lr 3e-4 and the backbone multiplier were chosen during v5–v7 development on the group split, then
  applied to all protocols. This favours no protocol much, but it should be stated. The leaky protocols would score
  even higher with tuning.

## C. Experimental design

**C1. One architecture and one seed for the core experiment. Critical [E].**
- *Where:* Table 2, Figure 2.
- *Problem:* each cell is one training run of DINOv2-base. Reviewers will ask: (1) whether the gap is the same for
  the architecture the published papers used (InceptionResNetV2, plus a ResNet-50 or EfficientNet and a ViT); (2) how
  much results vary across seeds (on 74 photos, a single run can easily move ±3–5 points).
- *Fix:* 3 seeds × 3–4 architectures × {random, group} on the augmented set (A1 data), plus honest and shipped. The
  strongest version: **reproduce ~99% with InceptionResNetV2 on the random split, then show the drop on the group
  split.** About 1 night on the RTX 3080.

**C2. The "honest benchmark" is a development history, not a benchmark. Major [E].**
- *Where:* §5.4, Table 4 (v1–v9).
- *Problem:* v1–v9 change several things at once (architecture, ensembling, boost, resolution). That is useful for
  us but not a fair baseline set; reviewers expect standard models under one protocol. The same 74 test photos were
  seen at every version, so selecting v9 is mildly test-informed. The ensemble also uses CV models trained on
  train+val, which differs from the single-model protocol in Table 2.
- *Fix:* a clean benchmark of 5–6 standard backbones under one recipe, evaluated by **repeated group cross-validation
  over all 501 photos** (e.g. 5 folds × 3 repeats) with intervals, plus the fixed test set as a secondary result. Move
  v1–v9 to the supplement.

**C3. The 74-photo test set is too small to support many of the paper's statements. Major [E/W].**
- *Where:* §5.4–5.6.
- *Problem:* we say so ourselves (0 of 37 comparisons significant), but the abstract still headlines single-test
  numbers (79.7%, 42% at 100%). Per-class recall rests on 9–20 photos per class (e.g. Gum 67%, 35–88%).
- *Fix:* make repeated group CV over 501 photos the primary result (C2); report the test set as confirmation.

**C4. No clinically framed metric. Moderate [E].**
- *Problem:* the clinically important question is cancer vs not cancer. The paper reports multi-class accuracy;
  cancer recall is 75% (53–89), i.e. about 1 cancer in 4 missed, and is not in the abstract.
- *Fix:* add cancer-vs-rest sensitivity, specificity and AUROC with intervals, with and without the cancer boost.
  Report it honestly even if it is unflattering.

**C5. The augmented copies of the honest split are not analysed per photo. Minor [E].**
- *Problem:* §5.3 compares the augmented group split (740 images from the same 74 photos) with the plain split (74
  photos) as "not significant" without a test. A per-photo majority vote over the 10 copies gives a paired comparison.

## D. Results and statistics

**D1. The leaked-vs-rest difference on the shipped folders is not significant. Major [W].**
- *Where:* §5.2, Figure 2b, abstract ("100% on leaked, 78–80% on the rest").
- *Problem:* 14/14 vs 31/40 gives Fisher's exact one-sided **p = 0.051** (computed now). The Wilson interval for
  14/14 is 78.5–100%. Likewise shipped 83.3% (74–93) vs honest 74.3% (64–84): the intervals overlap, and these are
  different test sets, so the "+9 points" is not shown to be real.
- *Fix:* report the tests and soften the wording ("consistent with"). The strong evidence is the augmented
  random-vs-group gap, plus A1 on the real release. With A1, the shipped augmented release will have far more
  leaked test images, which makes this a well-powered test.

**D2. The intervals for the random split. Minor [W].**
- 99.9% (99.6–100) is from a cluster bootstrap with ≥ 1 error among 752 images. Say that the interval is narrow
  because there is almost no error, not because there is a lot of data.

**D3. "No errors" in abstention needs its interval. Moderate [W].**
- *Where:* abstract, §5.6.
- *Problem:* 31/31 has a Wilson 95% interval of 89–100%. It holds at 42% coverage only. ECE is 0.17 for v9, the
  worst of all models, which sits awkwardly with a confidence-based claim.
- *Fix:* report the interval; show coverage–accuracy from repeated CV (out-of-fold) rather than 74 photos; add a
  reliability diagram; consider temperature scaling on out-of-fold predictions.

**D4. Multiple-comparison framing. Minor [W].**
- Holm over 37 pairs is very conservative. Name the pre-specified comparisons (e.g. v1 vs v9, honest single vs
  ensemble) and test only those as primary; keep all pairs as exploratory.

**D5. No variance from training randomness anywhere. Major [E].** (See C1.) Bootstrap intervals cover sampling of
test photos only, not training seeds. Both kinds of variance should be reported.

## E. Literature

**E1. The general leakage and duplicate literature is thin. Moderate [W].**
- Add the standard references on data leakage in medical ML and reproducibility (e.g. leakage taxonomies; duplicate
  and near-duplicate contamination in benchmark datasets such as CIFAR or ImageNet near-duplicates; patient-level
  splitting in chest X-ray and dermatology), and dermatology / clinical-photo datasets with patient-level splits as
  the best-practice comparison.

**E2. A fair comparison with Meta-SAM. Moderate [W].** Its own held-out test (91.15%) already hints at the problem;
present it as partial prior evidence, not as a target.

**E3. Check whether the SN Comput Sci 2026 paper includes MOD. Major [W].** If it does, our novelty claim changes.
Read the full text before submission.

## F. Claims and conclusions

**F1. Wording.** Major [W]:
- "Leakage-free" → "copy-free / group split" (B2).
- "The published studies did" → per-paper, confirmed only (A3).
- "Clinically useful triage aid" → not evaluated; there is no clinician comparison or prospective data.
- "Honest performance is about 75–80%": this is on MOD's 516 partly web-sourced photos, with no external dataset;
  it says nothing about real clinics or endoscope frames.

**F2. External validity. Major [E, blocked].** There is no external test set. The pending Zenodo / MeMoSA / SMART-OM
requests would allow external testing; until then, state it as the main limitation.

## G. Presentation

- **G1. Minor [W].** Table 2 mixes protocols with different test sets in one column; add a "paired with" note or split
  it into two blocks (augmented: random vs group; original: shipped vs group).
- **G2. Minor [W].** Figure 2a mixes 7-class results with the abstract's 6-class model numbers; use one class setting
  in the main text.
- **G3. Minor [W].** Define "photo", "copy", "group" and "image" once and use them consistently.
- **G4. Minor [W].** v9 numbers appear with and without the boost in different files (79.7% both ways, but macro F1
  0.806 vs 0.809); state which is used everywhere.

## H. Reproducibility

- **H1. Moderate [W/E].** Release the code, the split CSV (path, class, group, md5, dHash), the augmentation
  parameters, seeds, environment (torch 2.11, CUDA), and per-image predictions. Check the MOD licence for whether
  hashes and file names may be published.
- **H2. Minor [W].** The leak experiment's split CSVs store absolute Windows paths (`aug_x9`); release relative paths.

## I. Integrity

- **I1.** No evidence of misconduct in our own pipeline. The risks are A1 and A3 (claims about other people's work
  without verified evidence) and C2 (test reuse). These are the points an editor would act on.

---

## The five issues most likely to cause rejection

1. ~~**A1:** the "as published" result uses our own augmented copies, not the released augmented MOD.~~ Resolved
   2026-12-08: on the release itself, 99.6% (its folders) vs 70.6% (regrouped by photo). Remaining: show the
   Keras-name grouping is right (88% agreement with the hash where checkable; inspect pairs, roadmap item 3).
2. **C1/D5:** one architecture, one seed; the published model (InceptionResNetV2) is not reproduced.
3. **A3:** the published splits are not verified, while the paper says those results are artifacts.
4. **B1/B2:** the copy detector is unvalidated, and photos of the same lesion may still cross splits, so "leakage-free" is not shown.
5. **C2/C3:** the honest benchmark is a development history on a 74-photo test, without standard baselines or repeated CV.

## Revision roadmap (in order)

| # | What | Type | Needs permission? | Cost |
|---|---|---|---|---|
| 1 | Released augmented MOD: audit + its shipped split vs group split (A1, D1). **Done 2026-12-08:** 1028/1028 released test images leaked; 99.6% on its folders vs 70.6% / 73.3% regrouped by photo | E | No (GitHub zip, 48 MB) | download + ~1 h GPU |
| 2 | 3 seeds × InceptionResNetV2 / ResNet-50 / ViT-B / DINOv2 × {random, group} (C1, D5, B3). **Code done 2026-12-08** (`arch_sweep.py`, on the released MOD + our split); waiting for the run | E | No | ~1 night |
| 3 | Copy-detector validation: labelled pairs, planted copies, threshold sweep; embedding audit (B1, B2) | E | No | 1 day (mostly looking at pairs) |
| 4 | Standard-baseline benchmark with repeated group CV over 501 photos (C2, C3) | E | No | ~1 night |
| 5 | Cancer-vs-rest sensitivity / specificity / AUROC; out-of-fold reliability + temperature scaling (C4, D3) | E (cheap) | No | hours, no training |
| 6 | Full texts of the published papers; per-paper Table 1; read SN Comput Sci 2026 (A3, E3) | W | Library | days |
| 7 | Rewrite claims: copy-free, per-paper wording, intervals and tests everywhere (D1, D2, F1) | W | No | 1 day |
| 8 | Documented literature search; more general leakage references (A2, E1) | W | No | 1 day |
| 9 | External test set (F2) | E | **Yes** (Zenodo etc.) | when access arrives |

## Recommendation and score (as the evidence stands today)

- **Recommendation: Major Revision.** The core observation is real and well measured (+30 points on the same
  images), but the paper's specific claims about published MOD results are not yet supported (A1, A3), and the core
  experiment rests on single runs of one architecture.
- **Score: 5/10.**
  - For: an important, practical problem on a dataset that is still used; a clear controlled experiment; good
    statistical hygiene for a paper of this type (photo-level intervals, paired tests, abstention chosen without test).
  - Against: the critical gaps above, limited novelty in method, and a small, single-source dataset with no external test.
  - After roadmap items 1–7, a realistic score is 7–7.5/10.
- **Competitiveness:**
  - Now: not competitive for *Scientific Reports* or *Computers in Biology and Medicine*; risky even for *PLOS ONE*.
  - After items 1–7: competitive for *PLOS ONE*, *Scientific Reports* or *Diagnostics*, where replication / audit
    papers with sound methods are accepted.
  - *CIBM*-level venues would likely also want item 9 (an external dataset) or a broader audit of several oral datasets.
