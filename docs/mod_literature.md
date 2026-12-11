# Published results on the MOD dataset (checked 2026-11-30)

Goal: see whether a paper on "MOD results are inflated by leakage; here are honest numbers" is possible.

**MOD:** Mouth and Oral Diseases (Kaggle), from Rashid et al. 2024. It has 517 original photos in 7 classes. The authors
augmented them (flips, rotations, shear) to about 5,143–5,170 images, and the Kaggle download ships those copies in
Training / Validation / Testing folders. Our grouping (`make_group_split.py --invariant`) folds the copies back into about
500 groups.

## Papers that report accuracy on MOD

| Paper | Model | Reported on MOD | How they split (as far as the paper says) | Leak risk |
|---|---|---|---|---|
| Rashid et al. 2024, *Multimedia Tools and Applications* 83:33903 (the MOD paper), [doi](https://doi.org/10.1007/s11042-023-16776-x) | InceptionResNetV2 | **99.51%** accuracy | Split the ~5,143 augmented images (about 3,087 train / 1,028 val / test). The augmented copies appear to be split, not the 517 originals. Full text not reachable here; **confirm in the PDF.** | **High** |
| Yadav et al. 2025, *Sci Rep* 15:6391, [PMC11845714](https://pmc.ncbi.nlm.nih.gov/articles/PMC11845714/) | LWENet (lightweight + axial transformer) | **97.86%** accuracy (folds 94.4–98.9%) | 5-fold CV on the **5,170 augmented** images ("5170 images were kept for training and validation"). Nothing says copies of one photo were kept in the same fold. No separate test set. The averages in Table 2 do not match the per-fold numbers. | **High** (augmented before CV) |
| Asif et al. 2025, *Eng Appl Artif Intell* 159:111609, [link](https://www.sciencedirect.com/science/article/abs/pii/S0952197625016112) | OralTransNet (MobileNet + transformer) | **99.03%** accuracy | Uses MOD as "5,143 images, 7 classes", i.e. the augmented set. Split not visible (paywall). | **High** (likely) |
| Sulochana & Sumathi 2026, *Acta Polytechnica* 66(1):98, [link](https://www.ojs.cvut.cz/ojs/index.php/ap/article/view/10652) | SV-OnionNet | **99.94%** accuracy | Not stated in the abstract. | Unknown, likely high |
| Meta-SAM 2025, *Biomed Signal Process Control*, [link](https://www.sciencedirect.com/science/article/abs/pii/S174680942500970X) | Meta-SAM | **99.7%** headline; **91.15%** acc / 91.20% F1 on a held-out test | Paywalled. The gap between the two numbers is itself a sign of leakage in the headline figure. **Confirm in the full text.** | **High** (headline) |
| Asif S et al. 2024, *IEEE J Biomed Health Inform* 28(9):5573, [doi](https://doi.org/10.1109/JBHI.2024.3411658) | CFI-Net (Choquet fuzzy-integral ensemble of DenseNet169 / MobileNetV1 / DenseNet201) | **99.61%** on "a mouth and oral disease dataset" | Not in the abstract; same first author as OralTransNet. Found 2026-12-09. **Confirm dataset and split in the full text.** | Unknown, likely high |
| Asif S et al. 2025, *Artif Intell Rev* 58(11):353, [doi](https://doi.org/10.1007/s10462-025-11345-0) | SFI-ensemble (Sugeno fuzzy integral of DenseNet121 / MobileNetV1 / DenseNet169 / ResNet101V2) | **99.70%** | Not in the abstract. Same group as CFI-Net and OralTransNet. Found 2026-12-09 (OpenAlex). **Confirm.** | Unknown, likely high |
| Acharya P, Acharya S 2025, ICAIIHI (IEEE), [doi](https://doi.org/10.1109/ICAIIHI67124.2025.11403213) | VGG16 / VGG19 / ResNet50 | **88.13%** (VGG16) | Kaggle 3,086 / 1,027 / 1,028 = the released augmented folders. Lower despite the leaky split (plain VGG). Found 2026-12-09 (OpenAlex). | High |
| **Kalyani D et al. 2026, ICICKE (IEEE), [doi](https://doi.org/10.1109/ICICKE70053.2026.11796079)** | YOLOv8 + ConvNeXt-V2 + coordinate attention + ArcFace | **57.9%** (EfficientNet-B0 baseline 62.5%) | **Grouped near-duplicate photos, split before augmentation, 3 seeds, 72-photo test sets.** States that near-perfect MOD results "have not been checked against duplicate photographs across splits". **Closest prior work on MOD itself; cited as [27]. It does not audit the published splits.** | Low |
| GitHub ITDSIU20094/Classification-of-MOD (not peer reviewed), [link](https://github.com/ITDSIU20094/Classification-of-MOD) | InceptionResNetV2 | 96.89% test (996/1,028), macro F1 0.97 | Shipped Training/Validation/Testing folders of the augmented set (60/20/20). | **High** |

**Ours (leakage-free, near-duplicate groups, same 74 test photos every version):** v7 DINOv2-base, 5-model ensemble:
**81.1%** accuracy, macro F1 0.818 (95% interval 0.71–0.91); cross-validation on 427 photos: macro F1 0.800. These are 6
classes (MC + OC merged). For the paper we also need the 7-class number (v1 baseline was 62.2% with MobileNetV3).

## Papers that look relevant but are not MOD

- George et al. 2025, arXiv 2509.23100, "Benchmarking ViT, DeiT, BEiT, ConvNeXt, Swin": the **salmansajid05 "Oral
  Diseases"** Kaggle set (teeth: caries, calculus, gingivitis, ...), 80/20 random split, 81% val. Different dataset.
- PMC12458719 (ViT-CNN ensemble, 6 oral mucosal classes): own collection of 442 images, 8:2 split, no test set. Not MOD.
- Subramanian et al. 2025, *Sci Rep* (UlcerNet, PMC12344009): Roboflow ulcer set; mentions MOD only in related work.

## Prior work on leakage (we must cite these, and they limit what is "new")

- **Mutawa et al. 2026, *Computers* 15(11):830**, "Leakage-Aware and Reproducible Evaluation ... Multi-Class Oral Disease
  Image Classification", [link](https://www.mdpi.com/2073-431X/15/11/830). The closest prior work: a pHash duplicate audit and a
  duplicate-aware split, but on the **salmansajid05 Oral Diseases** set (3 classes, 667 photos), **not MOD**.
- **SN Computer Science 2026**, "Data Leakage Concerns in Training and Evaluation Protocols for Oral Cancer Image
  Classification", [doi](https://doi.org/10.1007/s42979-026-05141-y). Augmentation-before-split leakage in oral cancer
  (histopathology). Dataset list not reachable here; check whether MOD is included.
- Yadav, Pramanick & Swetapadma, "Data Leakage in Oral Cancer Image Classification: a pre-specified matched-arm study"
  (submitted to IEEE JBHI), [code](https://github.com/Prajwal-Pratap-Yadav/oral-cancer-data-leakage). Histopathology and lip/tongue
  photos, **no MOD**.

## Verdict: is the paper possible?

**Yes, with a narrower claim than "leakage is a problem":**

1. **The gap is real.** At least 5 published MOD papers report 97.9–99.9%, and the ones whose method we could read
   evaluate on augmented copies. Our honest number is about 80%. A 20-point gap on a dataset that is still being used
   (papers in 2025 and 2026) is worth publishing.
2. **No one has audited MOD yet** (as far as this search found). The leakage papers above use other oral datasets. That
   makes "MOD-specific audit + honest benchmark" new. "Leakage exists in oral imaging" alone is **not** new, so cite them.
3. **What we must add before writing:**
   - Measure the leak directly: count how many Testing-folder images have a flipped/rotated copy in Training (our
     duplicate finder can do this).
   - Run the **same model** with the shipped folders / a random split vs our group split. That table is the core of the
     paper; a search summary of the SN Computer Science 2026 paper puts the inflation at up to +18 points (mean +14) on oral histopathology; confirm in the full text.
   - 7-class results (as in all published MOD papers), not only our 6-class merge.
   - Get the full text of Rashid 2024, OralTransNet, Meta-SAM and SV-OnionNet to confirm how each one split (several
     are paywalled, so use a university login).

## Measured (2026-12-07, `results/paper/leak/`)

- 14 of 54 test photos in the shipped Kaggle folders (26%) have a copy in Training/Validation.
- Same DINOv2-base recipe: augmented MOD split at random 99.9% accuracy (matches the published 97.9–99.9%), the same
  images split by group 69.6%; shipped folders 83–85%, our group split 74.3%. Of the "what we must add" list above,
  the leak count, the same-model table and the 7-class results are done; the full texts are still needed.
- The authors' own augmented release (2026-12-08): all 1028 of its test images come from photos that also have
  images in its Training/Validation folders; the same model scores 99.6% on its folders and 70.6% (7 classes) /
  73.3% (6 classes) when the same files are regrouped by photo. The published number is reproduced and explained on
  the data the papers used.
- Statistics (`results/paper/stats/`): on the 74 honest test photos no two models differ significantly (McNemar, Holm),
  so model ranking rests on CV; v9 with an out-of-fold confidence threshold answers 42% of test photos at 100%.

Search notes: Google Scholar, Europe PMC ("MOD dataset" AND oral/mouth), Crossref, publisher pages. Paywalled pages
could not be read; their entries are marked "confirm".

## Documented search (2026-12-09, for the manuscript's section 2.1)

Europe PMC REST API (indexes PubMed and open-access full text), publication years 2023-2026:

- A: `("Mouth and Oral Diseases" OR "MOD dataset") AND (oral OR mouth) AND (classification OR "deep learning" OR CNN)`: 12 records
- B: `(kaggle) AND ("canker sores" OR "cold sores") AND ("oral lichen planus" OR "oral thrush") AND (classification OR "deep learning")`: 3 records

14 distinct records. Included (accuracy reported on MOD): Yadav 2025 (already known) and CFI-Net 2024 (new). Excluded:
MOD cited in related work only (aphthous-ulcer Sci Rep 2025; DeiT-CoAtNet Sci Rep 2026; transformer review BMC MIDM 2026),
histopathology (CBA-TransNet Front AI 2026; SSDA_AOA Oral Dis 2026), other data or topic (the rest). A Crossref
bibliographic query returned nothing relevant beyond these. Scopus and Web of Science still to search (library access).

### OpenAlex search (2026-12-09)

OpenAlex API, 2023-2026, four queries: `"mouth and oral diseases"` (108), `"MOD dataset" oral` (24),
`"canker sores" "cold sores" "oral thrush" classification` (14), `"oral lichen planus" "gingivostomatitis" deep learning`
(17): 131 distinct records, which include all 14 Europe PMC records. New MOD accuracy studies: SFI-ensemble (Asif 2025),
Acharya 2025, Kalyani 2026. Excluded: a transformer-ensemble segmentation paper on MOD (ECCE 2025, 10.1109/ecce64574.2025.11012921:
segmentation only); "Canker and cold sore classification using Xception" (J Mach Learn Deep Learn 2025: its own two-class
"MD" dataset). Semantic Scholar's public API returned HTTP 429 (shared rate limit) for two of three queries; its third
query added nothing new. Records: 8 studies from the searches plus Meta-SAM and NFR-EDL from other routes = 10.

## Full-text checks (2026-12-09)

Open-access copies found through OpenAlex; the other Table 1 papers (OralTransNet, Meta-SAM, NFR-EDL, CFI-Net,
Kalyani 2026) are closed access and still need library copies.

- **Rashid et al. 2024 (MTAP, dataset paper):** section 3.4 "Dataset splitting": a 60:20:20 split of 5,143 images;
  Table 4 is titled "MOD dataset splitting after applying data augmentation techniques". Matches the released folders
  (3,087 / 1,028 / 1,028). Augmentation before splitting: confirmed, high leak risk.
- **Sulochana & Sumathi 2026 (Acta Polytechnica, SV-OnionNet):** section 2.6: 517 photos expanded by rotation,
  cropping and flipping to 5,170 images "for training and validation", then five-fold cross-validation on the dataset.
  Augmentation before cross-validation: high leak risk.
- **Asif et al. 2025 (AI Review, SFI-ensemble):** section 3.1 describes 517 photos and an 80/20 train/test split, but
  the results report a test set of 1,028 images, the size of the released test folder (20% of 517 would be ~103).
  Most likely the released folders: high leak risk (likely).

## Reproducible search and screening (2026-12-10)

`scripts/lit_search.py` re-runs the six Europe PMC and OpenAlex queries above and writes `results/paper/literature/`
(`search_log.md`, `records.csv`, with every record; screening decisions are in the hand-edited `decisions.csv`).
Re-run: 132 distinct records (one more than on 9 December: Kalyani 2026, already in Table 1). Included 9: Rashid,
Yadav, OralTransNet, Sulochana, Meta-SAM, CFI-Net, SFI-ensemble, Acharya, Kalyani. With NFR-EDL from other routes = 10.
Excluded 123: off-topic 85, other oral/dental dataset 18, histopathology 9, reviews 6, MOD cited only 2, segmentation
only 1, no abstract and nothing suggesting MOD 2 (BSPC 2024 feature-fusion oral cancer; LNNS 2026 fusion-based oral
lesions). The BMJ Open 2025 ViT-CNN paper was checked in full text: it uses a different Kaggle oral-cancer set.
Written up as Supplement S10; manuscript 2.1 updated to 132 records and 9 + 1 studies.

## Full text: Nogueira and Gomes 2026, SN Comput Sci 7:530 (read 2026-12-10, open access)

Ref [7] in the manuscript. **No MOD**: binary Normal vs OSCC on histopathology (Rahman et al. database, 1,224 images of
230 patients, used via its Kaggle copy, which adds "aug_" images, as MOD's release does). Two planted leaks, 11 models
(DenseNet121/169/201, EfficientNet-B0-B3, B0-B3 + Transformer block), Keras, one run each:
- Scenario 1, z-score normalisation fitted on all images before the split: mean +1.8 points (mixed: some models -3 to -4,
  two about +10).
- Scenario 2, originals and their augmented copies pooled, then split at random: mean 95.2% vs 80.9%, **+14.3 points**,
  up to about +18 (DenseNet121, EfficientNet-B2); MCC above 0.88 for every model; best AUC 0.995 vs 0.891.
  Scenario 2 vs 1: +12.5 points, paired 95% CI 0.095-0.155 (their only interval).
- The leakage-free numbers are taken from their earlier paper, not re-run; the test sets differ between conditions
  (58+58 images leak-free/Scenario 1, 498+498 in Scenario 2). No seeds, no per-image intervals, no external test; no
  patient IDs in the Kaggle copy (they call Scenario 2 "sample-related"). Code "available if requested".
Our manuscript wording ("measured augmentation-before-split leakage in oral cancer histopathology") is accurate.
How we differ: real published splits audited (not planted), same files under both splits, photo-level intervals,
3 seeds x 4 networks, repeated CV, external test and a patient-level replication. Our gap (about 30 points) is about
twice theirs (14.3).

## Full-text checks (2026-12-10)

- Asif et al. 2025, OralTransNet [3]: data section uses MOD as released, 3087 train / 1028 validation / 1028 test
  augmented images (the released folders). Leak risk: High.
- AL-Rahaawi 2026, Meta-SAM [5]: results snippet: "split into three parts: 60 % for training, 20 % for validation, and
  20 % for testing" on MOD (the released proportions); unit of splitting not stated. 99.7% vs CNN 96.2%.
- Razmjouei et al. 2025, NFR-EDL [19] (CBM, doi 10.1016/j.compbiomed.2025.110279): 84.00% on MOD; Kaggle results by
  5-fold CV. Full text (2026-12-10): Table 1 splits the 516 original MOD images 80/20 by image, stratified
  (train 416 originals, augmented to 1,200; test 100 = 15/15/12/18/10/18/12), augmentation only within training
  folds; 84.00% = 84 of 100. Says images of one patient were grouped, but MOD has no patient IDs and copies among
  the originals (15 identical files, 30 edited-copy groups) are not mentioned. The one MOD study that split before
  augmenting. Leak risk: Low to moderate (residual copies only). Manuscript Section 2.1 updated.
- Asif et al. 2024, CFI-Net [24] (IEEE JBHI 28(9)): Mpox paper; MOD is a secondary generalizability test, described as
  517 photographs (78/79/61/90/54/93/62 per class); split for MOD not reported ("consistent experimental settings";
  for Mpox the training images were augmented and then split). 99.61%. Leak risk: Unknown.
- Asif et al. 2025, SFI-ensemble [25] (Artif. Intell. Rev. 58:353): describes 517 photographs and an 80-20 split, but
  the confusion matrices report "The test set comprised 1028 images", the size of the released test folder.
