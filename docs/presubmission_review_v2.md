# Pre-submission review, round 2 (2026-12-09)

Mock review of manuscript draft v0.2 (rev 41 of the manuscript doc) as a *Computers in Biology and Medicine* reviewer
would read it. Round 1 is `docs/presubmission_review.md` (2026-12-08, score 5/10).

## Verdict

- **Recommendation as it stands: Major Revision.** The open [PENDING] items and the "confirm" cells in Table 1 alone
  would stop it at the editor's desk.
- **Score: 6.5/10** (round 1: 5/10). Expected **7.5/10** once the PC results are in and items 1-6 below are fixed.
- **What changed since round 1:**
  - The study now audits the authors' own augmented release (every test image leaked).
  - The gap holds over 4 networks x 3 seeds: 27.6-43.6 points, all 12 positive, sign test p = 0.0005.
  - It has an external test on 2,986 independent photographs and a second-dataset replication (running).
  - The claims are scoped to the splits that were checked.
  - Round-1 rejection risks A1, C1/D5 and F2 are resolved; A3 and B1/B2 are in progress; C2/C3 depend on the CV
    benchmark.

## What a reviewer will praise

1. A controlled design: the same files and the same recipe, with only the split changed. It is replicated over
   architectures and seeds, and every pair shows the gap.
2. Statistics that count photographs or patients, not augmented images. Paired tests with Holm correction. An honest
   statement that 74 test photographs cannot rank close models.
3. Released split, hashes, predictions and code, plus a checklist other dataset users can apply.
4. External evidence that a 99.6% model does not transfer better than models trained without leakage.

## Major issues (must fix before submission)

| # | Issue | Where | Fix | Who |
|---|---|---|---|---|
| 1 | Results still [PENDING]: external intervals with the 714 patients and the paired AUROC test, Sri Lankan patient leakage (4.8, S7), detector check (S3), cancer on MOD (4.6, S5c), photo-level sweep tests (4.3), CV benchmark (S8) | 4.3, 4.6-4.8, 5.4, Suppl. | PC runs (`run_and_push.py`) | PC |
| 2 | Table 1 has five "confirm" cells and one "[confirm the split]" in the text. A reviewer who has read one of those papers will check it. | 2.1 | Full texts of Rashid 2024, Asif 2025, Meta-SAM, Sulochana 2026, CFI-Net 2024 and NFR-EDL | Authors (library) |
| 3 | Limited novelty: augmentation-before-split leakage is known [6-8, 13-15], and Kalyani et al. 2026 [27] (found in the OpenAlex search) already used a duplicate-grouped MOD split and got 57.9-62.5%. The contribution is the audit of the published splits and the controlled same-file comparison. | 1, 2.3 | Already framed as an audit. The second-dataset replication (4.8) and the checklist carry the general point; keep Section 2.3's "what is new" sentence once 4.8 is in. | Text, after 4.8 |
| 4 | Test-set reuse in the benchmark: v1-v9 were all scored on the same 74 photographs, so Table 2 is a development history. | 4.4, 5.4 | The CV benchmark over all 501 photographs (S8) becomes the main model comparison; Table 2 becomes secondary. | PC + text |
| 5 | The external claim must match its test. Section 4.7 said leaky models "transferred worse" while its intervals overlap; the highlights say "no better". | 4.7 | Wording fixed in this round ("no better; point estimates lower"). Final wording waits for the paired test. | Done / PC |
| 6 | The abstract is about 330 words; CBM's limit is probably 250. | Abstract | A 250-word version has been suggested in the doc; check the current Guide for Authors. | Authors |

## Minor issues

1. "Simulated endoscope vignetting and barrel distortion for the intended device" (3.4) is unexplained: there is no
   device anywhere else in the paper. **Fixed:** one clause explains it and notes it was the same in every run.
2. "Such numbers are far above what comparable clinical tasks reach" (1) has no citation. **Fixed:** the claim is
   removed; the 99.7% vs 91.2% contrast makes the point.
3. "Ten copies of one photograph were sorted into the three folders independently" (5.1) is an inference.
   **Fixed:** "appear to have been sorted ... independently".
4. "Honest benchmark" may read as loaded to a reviewer. Consider "leakage-controlled benchmark" in the title and text.
   This is the authors' choice; not changed.
5. The Kaggle-folder result (83.3-85.2%) is called "close to" NFR-EDL's 84.00% [19]. That is speculative until the
   NFR-EDL split is known. Keep the "[confirm]" until then, or drop the comparison.
6. Reference 8 ("Submitted. code") is incomplete: it needs full author names and a preprint link, or it goes.
7. Selective prediction (4.6) is a side result. Keep it short; the external test (4.7) shows the threshold does not
   carry over, which is the more important finding.
8. Calibration: v9's ECE is 0.171. Report temperature scaling (S5c), or do not present the probabilities as
   calibrated.
9. Figure 1 shows MOD photographs. Check MOD's terms before publishing them, or ask the dataset authors.
10. Ethics statement: confirm whether the institution needs a waiver for public de-identified data.

## Questions a reviewer is likely to ask (prepare answers)

- **Why merge MC and OC?** Copy pairs cross these two labels (Section 4.1), and the two are clinically the same
  disease; the 7-class results are reported too.
- **Could the regrouped release still leak through patients?** Yes. MOD has no patient IDs (limitation 1), and the
  Sri Lankan replication (4.8) measures what patient leakage adds where IDs exist.
- **Is the hash threshold of 6 arbitrary?** S3 shows the split at thresholds 0-16 and the share of planted copies
  found.
- **Why DINOv2 as the main model?** It was the best by cross-validation (Table 2, S8). The sweep shows the gap does
  not depend on the network.
- **Are the published papers wrong?** The paper does not claim that for splits it could not check (Table 1 says which).
  For the authors' own release, every test image provably has a training sibling.
