# Data release: leakage audit of the MOD dataset

This folder accompanies the paper "Image-copy leakage inflates oral disease classification accuracy: an audit of two
public datasets". It contains **no images**: only file names, hashes and model outputs, so that anyone with their own
copy of the datasets can rebuild every split and check every number.

## Files

| File | What it is |
|---|---|
| `mod_split_v1c.csv` | **The paper's primary split.** Split v1 with every verified copy group kept in one partition: same 501 photographs and columns as `mod_split_v1.csv`, `group` = merged copy group (433 groups), `split` train 366 / val 73 / test 62. |
| `mod_split_v1.csv` | The 501 distinct original photographs of MOD as shipped on Kaggle (folders Training / Validation / Testing, 516 files minus 15 identical copies). Columns: `path` (relative to the Kaggle folder), `class` (7 MOD classes), `group` (photo group from MD5 and the invariant hash: 469 groups), `split` (train 351 / val 76 / test 74). Every group lies on one side. Kept for the analyses reported on split v1. |
| `mod_copy_links.csv` | The 63 verified copy links that turn split v1 into split v1c (52 distinct photo pairs: 12 from the eye check, 50 from keypoint matching, 10 found both ways). One row per link: both photographs, how it was found (`eye check` or `keypoints`), its score, the eye verdict, both photographs' class, v1 partition and v1 group, and the shared v1c group and partition. |
| `mod_split_v1c_moves.csv` | The 18 photographs whose partition changed from split v1 to split v1c (`from`, `to`). |
| `mod_hashes.csv` | For each of the 501 photographs: MD5 and the difference hash (dHash, 64 bit, hex) of the central 80% in all eight orientations (4 rotations x mirror). Two images are treated as copies when the minimum Hamming distance over orientations is <= 6. |
| `released_mod_to_photo.csv` | Every image of the authors' augmented release (5,143 images) with its folder split, Keras name stem, release photo group, matched original photograph, match method (`md5`, `hash`, `embedding`, `name`, `unmatched`), hash distance, embedding cosine, and its side when the release is regrouped by split v1 (`rel_v1_split`) and by split v1c (`rel_v1c_split`, the primary comparison). |
| `predictions/*.csv` | Per-image test predictions of every model in the paper: `path` (or `name`), `true`, `pred` and one probability column per class. Names: `mouth_mod_v1`...`v9`, `mouth_mod_v9c` (leakage-controlled benchmark), `paper_leak_*` (leak experiment, split v1), `leak_v1c_*` (our augmentation on split v1c), `sweep_*` and `sweep_v1c_*` (network x seed sweep on split v1 and v1c), `authors_recipe_v1c_*` (the dataset authors' recipe on split v1c), `cv_*` (cross-validation benchmark; `cv_v1c_*` with split-v1c groups), `leak_v1c_honest_v1c_6cls` and `leak_v1c_rel_v1c_6cls` (6-class split-v1c checks, Supplementary S18), `external_<model>_<view>` (Sri Lankan photographs, identified by photo ID only; `*_v1c_*` and `mouth_mod_v9c_*` are the split-v1c models). |
| `sri_lanka_roboflow_overlap.csv` | The 71 Sri Lankan photographs (53 patients) found re-uploaded in the Roboflow PANGIL collection, with the number of verified copies and whether a copy was among v6's training rows (7 photographs, 4 patients). Photo IDs only. These are the exclusion lists of the sensitivity analysis (Supplementary Table S6d). |
| `kaggle_oral_diseases/groups.csv`, `cross_class_pairs.csv` | Copy audit of the Kaggle "Oral Diseases" dataset (version 3; Section 3.8): every image of the six-class set (11,653) with its copy group and traced original, and the 1,561 verified pairs of the same photograph under two labels, with SIFT inliers. File names only; the images are on Kaggle (licence listed as unknown) and are not redistributed. |
| `sri_lanka_splits/*.csv` | The Sri Lankan splits of the patient-leak experiment (Section 4.8): `photo`, `class`, `patient_group` (patient IDs joined when two patients share a near-identical photograph), `split`, for the split by photograph and by patient at each seed. |
| `results_table.csv` | The paper's main results in one machine-readable table, read from the result files (one row per number: section, analysis, condition, model, seed, view, metric, value, 95% interval, n, source file). |
| `VERIFY.md` | The output of `scripts/verify_release.py` on this release (see below). |
| `REPRODUCE.md` | Every number in the paper, the script that computes it and the results file it is written to. |
| `MANIFEST.json` | SHA-256 and size of each file, and the git commit the release was built from. |

## Checking the release

`python scripts/verify_release.py --release release --out release/VERIFY.md` needs no images. It checks every file
against MANIFEST.json; that each split lists the 501 photographs once with every group inside one partition; that no
two photographs in different partitions of split v1c are within the copy threshold of the invariant hash; that every
copy link lies inside one v1c group and partition and the links reduce to 52 distinct pairs; that every test image of
the authors' release has a training sibling and that both regrouped versions keep each photograph on one side; that no
patient group crosses partitions in the Sri Lankan patient-level splits; and that the counts stated in the paper
(501, 469, 433, 366/73/62, 63 links, 52 pairs, 1,028 leaked test images, 2,986 photographs of 714 patients, 71 / 53
overlapping photographs / patients, 7 / 4 in v6) match the files. It exits with an error if any check fails.

## Using the split

1. Download MOD from Kaggle and the augmented release from its authors (see the paper, Section 3.1). The images keep
   their own licences; this release does not change them.
2. Use `mod_split_v1c.csv`. Train on `split == "train"`, select on `split == "val"`, and report on `split == "test"` once. Augment after
   splitting.
3. Report intervals that resample photo groups (or the 62 test photographs), not images.

To check a new dataset for copies of MOD photographs, hash it with `scripts/make_group_split.py --invariant --crop 0.8`
and compare against `mod_hashes.csv`.

## Licences

- Code and these tables: MIT (see `LICENSE` in the repository root).
- MOD images: their authors' terms (Kaggle). Sri Lankan photographs: Zenodo record 10664056, CC BY-NC-ND 4.0, access on
  request; cite Piyarathne et al., Oral Oncology 2024;156:106946. No image from either dataset is included here.
