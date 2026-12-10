# Data release: leakage audit of the MOD dataset

This folder accompanies the paper "Leakage inflates oral disease classification on the MOD dataset: an audit and an
honest benchmark". It contains **no images**: only file names, hashes and model outputs, so that anyone with their own
copy of the datasets can rebuild every split and check every number.

## Files

| File | What it is |
|---|---|
| `mod_split_v1.csv` | The 501 distinct original photographs of MOD as shipped on Kaggle (folders Training / Validation / Testing, 516 files minus 15 identical copies). Columns: `path` (relative to the Kaggle folder), `class` (7 MOD classes), `group` (photo group: copies of one photograph share a group), `split` (train 351 / val 76 / test 74). Every group lies on one side. |
| `mod_hashes.csv` | For each of those photographs: MD5 and the difference hash (dHash, 64 bit, hex) of the central 80% in all eight orientations (4 rotations x mirror). Two images are treated as copies when the minimum Hamming distance over orientations is <= 6. |
| `released_mod_to_photo.csv` | Every image of the authors' augmented release (5,143 images) with its folder split, Keras name stem, matched original photograph, match method (`md5`, `hash`, `embedding`, `name`, `unmatched`), hash distance, embedding cosine, and its side in the regrouped split used in the paper (`rel_v1_split`). |
| `predictions/*.csv` | Per-image test predictions of every model in the paper: `path`, `true`, `pred` and one probability column per class. Names: `mouth_mod_v1`...`v9` (honest benchmark), `paper_leak_*` (Section 4.2), `sweep_*` (Section 4.3), `cv_*` (cross-validation benchmark). |
| `REPRODUCE.md` | Every number in the paper, the script that computes it and the results file it is written to. |
| `MANIFEST.json` | SHA-256 and size of each file, and the git commit the release was built from. |

## Using the split

1. Download MOD from Kaggle and the augmented release from its authors (see the paper, Section 3.1). The images keep
   their own licences; this release does not change them.
2. Train on `split == "train"`, select on `split == "val"`, and report on `split == "test"` once. Augment after
   splitting.
3. Report intervals that resample photo groups (or the 74 test photographs), not images.

To check a new dataset for copies of MOD photographs, hash it with `scripts/make_group_split.py --invariant --crop 0.8`
and compare against `mod_hashes.csv`.

## Licences

- Code and these tables: MIT (see `LICENSE` in the repository root).
- MOD images: their authors' terms (Kaggle). Sri Lankan photographs: Zenodo record 10664056, CC BY-NC-ND 4.0, access on
  request; cite Piyarathne et al., Oral Oncology 2024;156:106946. No image from either dataset is included here.
