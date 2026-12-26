# Reproducing the paper

All commands run from the repository root. GPU steps were run on one NVIDIA RTX 3080 (10 GB). `run_mouth.bat` /
`run_mouth.sh` run the whole pipeline; `scripts/run_and_push.py --steps ...` runs single steps. Steps marked *no
images* need only the files in this release and the result files in the repository.

Split v1c is the paper's primary split; analyses also reported on split v1 are listed where they were not repeated.

| Paper | Number(s) | Script | Results file |
|---|---|---|---|
| 3.1, 3.4 | 501 photographs, 469 groups, split v1 351 / 76 / 74 | `scripts/make_group_split.py data/mouth/mod --out data/mouth/mod/split_v1 --invariant --crop 0.8` | `release/mod_split_v1.csv` |
| 3.2, S3e | Residual copies among the originals: 50 keypoint-verified pairs, cut-off 15 inliers | `scripts/residual_copies.py` | `results/paper/detector/residual_copies.md`, `.csv` |
| 3.3, 4.1, S12 | Copy-detection benchmark: exact-file, hash, embedding and keypoint methods on 17 kinds of edit and the release's own copies (embedding + keypoints finds 98%) | `scripts/copy_benchmark.py` | `results/paper/copy_benchmark/copy_benchmark.md`, `.json`, `scores.csv.gz` |
| 3.4, S3g, Fig. 2 | 63 copy links = 52 distinct pairs (12 eye, 50 keypoints, 10 both); 469 -> 433 groups; split v1c 366 / 73 / 62; 18 photographs moved | `scripts/make_split_v1c.py`, then `scripts/copy_links_table.py` (*no images*) | `release/mod_split_v1c.csv`, `mod_copy_links.csv`, `mod_split_v1c_moves.csv`; `results/paper/split_v1c/copy_links.md` |
| 4.1, Fig. 1 | 1,028 / 1,028 released test images have a training sibling; 14 of 54 Kaggle test images are copies | `scripts/released_mod.py` (called by `leak_experiment.py`) | `release/released_mod_to_photo.csv`; `results/paper/leak/released_audit.txt`, `audit.txt` |
| 4.2, Fig. 3 | Released folders 99.6% vs regrouped 61.5% (one seed); our augmentation 99.9% vs 70.2% on split v1c | `scripts/leak_experiment.py`, `scripts/leak_aug_v1c.py` | `results/paper/leak/leak_table.md`; `results/paper/leak_v1c/` |
| 4.2, S9 | Nearest-neighbour lookup | `scripts/nn_test.py --splits rel_shipped,rel_v1c,honest_v1c --sweep results/paper/sweep_v1c/sweep.json --out results/paper/nn_test_v1c` | `results/paper/nn_test_v1c/` |
| 4.3, Fig. 4 | 4 networks x 3 seeds on split v1c: gap 33.9-48.6 points; DINOv2-base 99.6% vs 62.8% (mean of 3 seeds) | `scripts/arch_sweep.py --protocols rel_shipped,rel_v1c,honest_v1c --results results/paper/sweep_v1c` | `results/paper/sweep_v1c/sweep_table.md`, `sweep.json` |
| 4.3 | Gap intervals and network comparisons | `scripts/sweep_stats.py --sweep-dir results/paper/sweep_v1c --regroup rel_v1c --honest honest_v1c` | `results/paper/sweep_v1c/sweep_stats.md` |
| 4.3, S4b | Dataset authors' recipe: 98.0% vs 55.5% | `scripts/rashid_repro.py --protocols rel_shipped,rel_v1c,honest_v1c` | `results/paper/rashid_repro_v1c/rashid_table.md` |
| 4.4, S5 | v1-v9 (split v1), v9c 72.6% (61-84), macro F1 0.699, CV macro F1 0.801 | `src/mouth/train_classifier.py` (commands in `docs/MODEL_LOG.md`), `scripts/paper_stats.py` | `results/models/*/`, `results/paper/v9c/`, `results/paper/stats/stats.md` |
| 4.5, S1 | 0 of 37 McNemar tests significant | `scripts/paper_stats.py` | `results/paper/stats/stats.md` |
| 4.6, Fig. 5 | Selective prediction (v9c: 14 / 62 at 100%, 36 / 62 at 88.9%), ECE | `scripts/paper_stats.py` | `results/paper/v9c/stats.md`, `results/paper/stats/stats.md` |
| 4.6 | Cancer AUROC on MOD; temperature scaling | `scripts/mod_cancer_stats.py` | `results/paper/stats/cancer_calibration.md`, `results/paper/v9c/cancer_calibration.md` |
| S8 | Repeated group cross-validation of six networks | `scripts/cv_benchmark.py` | `results/paper/cv_benchmark/cv_benchmark.md` |
| 4.7, Fig. 6, S6a-c | External AUROC (v9 0.856, released folders 0.787, ...); 8 paired comparisons, Holm | `scripts/external_eval.py --mod data/mouth/mod --split data/mouth/mod/split_v1/split.csv` | `results/paper/external/zenodo/external_table.md`, `external.json`; `release/predictions/external_*` |
| 4.7, 5.2, S18 | Split-v1c checks fixed in advance (`docs/v1c_external_protocol.md`): v1c models on the Sri Lankan photographs (v9c AUROC 0.855), MOD test results, cross-validation with v1c groups (macro F1 0.715) | `scripts/run_v1c_checks.ps1` (training PC) | `results/paper/external/zenodo_v1c/`, `results/paper/leak_v1c_6cls/`, `results/paper/cv_benchmark_v1c/`; `release/predictions/external_*v1c*`, `leak_v1c_*_6cls`, `cv_v1c_*` |
| 3.8, 4.3, 4.7, S18 | Paired resampling of the leak gaps and of the external comparisons (photo groups, null-centred bootstrap and rank permutation, Holm) | `scripts/paired_reanalysis.py`, `scripts/paired_external_v1c.py` (*no images*) | `results/paper/stats/paired_reanalysis.md`, `paired_external_v1c.md`, `.json` |
| 3.7 | v6 training sources vs the Sri Lankan photographs: 139 verified copies, 71 photographs of 53 patients, 15 v6 rows from 7 photographs of 4 patients | `scripts/v6_external_overlap.py`, `scripts/v6_training_sl_photos.py` | `results/paper/external/v6_overlap/overlap.md`, `v6_training_photos.json`; `release/sri_lanka_roboflow_overlap.csv` |
| 3.7, S6d | External results without the 4 and the 53 overlapping patients | `scripts/external_exclusion.py` (*no images*) | `results/paper/external/v6_overlap/exclusion.md`, `.json` |
| 4.8, S7 | Patient leakage on the Sri Lankan photographs: random split +8.6 points accuracy (3.8-14.5 by seed), +10.3 balanced accuracy | `scripts/zenodo_leak.py` | `results/paper/zenodo_leak/zenodo_leak_table.md`; `release/sri_lanka_splits/` |
| 4.8, 3.9, S15 | SMART-OM, split by photo vs by patient: AUROC gap +0.004 (-0.008 to 0.015) | `scripts/smart_om_leak.py` (plan fixed beforehand in `docs/smart_om_plan.md`) | `results/paper/smart_om/smart_om_audit.md`, `smart_om_leak.md`, `.json` |
| 4.9, Fig. 7, S13 | Leak dose-response: about 3 points per 10% of test photographs leaked; gain confined to the leaked photographs | `scripts/leak_dose.py`, then `scripts/leak_dose_figure.py` (*no images*) | `results/paper/leak_dose/leak_dose.md`, `effects.md`; `results/paper/figures/fig7_leak_dose.*` |
| 4.10, Table 4, S14 | Kaggle "Oral Diseases": copy groups, 1,561 cross-label pairs, about 97% of randomly split test images with a copy in training, 94.1% vs 87.4% | `scripts/kaggle_oral_audit.py`, then `scripts/kaggle_oral_leak.py` | `results/paper/kaggle_oral/audit.md`, `leak/leak.md`; `release/kaggle_oral_diseases/` |
| 3.7, 4.7, S17 | Specialist review of 150 Sri Lankan photographs: agreement (kappa), reference standard, models against specialist labels | `scripts/specialist_sample.py`, `scripts/specialist_analysis.py` (needs the private answer key, kept off the repository) | `results/paper/specialist_review/specialist_results.md`, `.json` |
| Figures | Figures 2-6, graphical abstract | `scripts/figures_v1c.py`, `scripts/paper_figures.py` | `results/paper/figures/` |
| All | Machine-readable table of the main results | `scripts/results_table.py` (*no images*) | `release/results_table.csv` |
| All | Release checks (splits, copy groups, patients, counts) | `scripts/verify_release.py` (*no images*) | `release/VERIFY.md` |
| All | Every number in the manuscript traced to a result file | `scripts/number_check.py` | `results/paper/number_check.md` |

Random seeds: 42, 43, 44 (sweep, authors' recipe and Sri Lankan runs); 42 + repeat (cross-validation); bootstrap seed
0 (2,000 resamples for paired tests, 1,000 for single intervals). Small differences (about 1 point) between GPU types
and library versions are expected; the seed-to-seed spread in Section 4.3 shows the size of this noise.
