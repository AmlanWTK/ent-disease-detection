# Option 1: other public image datasets to audit for augmentation leakage (candidates, 2026-12-12)

Goal: run the MOD pipeline (identical files, flip/rotation-invariant hash, embedding + SIFT verification, regroup,
retrain one model on the leaky and the regrouped split) on other public medical image datasets that are distributed
with augmented copies or near-duplicates. Nothing is downloaded until the user approves; each licence must allow
research use, and no images are redistributed.

| # | Dataset | Why it is a candidate | Evidence so far | Prior audit? | To check before use |
|---|---|---|---|---|---|
| 1 | Kaggle "Oral Diseases" (salmansajid05/oral-diseases), ~12,653 intraoral images, 6 classes (calculus, caries, gingivitis, ulcer, tooth discoloration, hypodontia) | Same domain as MOD; widely used; very high duplication | QGLH-Net (Sci Rep 2026, doi:10.1038/s41598-026-74534-z) kept only 3,076 images after quality filtering and deduplication; an arXiv benchmark (2509.23100) reports 79-81% on a plain 80/20 split of all images | Deduplicated by QGLH-Net for its own use, but no published measurement of the inflation | Kaggle licence; whether duplicates are augmented copies; folder structure |
| 2 | Monkeypox Skin Lesion Dataset (MSLD), original + "Augmented Images" folder (3,192 images) | Ships an augmented folder; papers split it 70/20/10 at random | arXiv 2207.03342 (dataset paper); later papers train on the augmented folder | Data quality criticised (web-scraped images), leakage not measured | Licence; how many originals behind the augmented folder |
| 3 | Dental OPG X-ray dataset (Mendeley Data, doi:10.17632/c4hhrkxytw) | Augmented images released already split 80/10/10 | Mendeley description | None found | Licence (Mendeley usually CC BY 4.0); whether the split was made after augmentation |
| 4 | Kaggle Brain Tumor MRI (Nickparvar composite) | Positive control: leakage already documented | Near-duplicate audits report 24-36% of test images with a training near-duplicate (Springer 2026, doi:10.1186/s44495-026-00016-z) | Yes | Licence; use only to check our detector against a published audit |
| 5 | Kaggle oral cancer histopathology with aug_ files | Augmented files marked aug_ in training | Nogueira and Gomes 2026 (already cited, ref 7) | Yes | Skip unless needed as a second positive control |

Order suggested: 1 (same domain, strongest), 2 and 3 (pre-augmented releases, no audit yet), 4 as a positive control.
