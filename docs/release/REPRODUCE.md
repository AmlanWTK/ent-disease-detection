# Reproducing the paper

All commands run from the repository root. GPU steps were run on one NVIDIA RTX 3080 (10 GB). `run_mouth.bat` /
`run_mouth.sh` run the whole pipeline; `scripts/run_and_push.py --steps ...` runs single steps.

| Paper | Number(s) | Script | Results file |
|---|---|---|---|
| 3.1, 3.3 | 501 photographs, split 351 / 76 / 74 | `scripts/make_group_split.py data/mouth/mod --out data/mouth/mod/split_v1 --invariant --crop 0.8` | `data/mouth/mod/split_v1/split_summary.txt` (also `release/mod_split_v1.csv`) |
| 4.1 | 1,028 / 1,028 released test images leaked; 526 stems; 452 photographs | `scripts/released_mod.py` (called by `leak_experiment.py`) | `results/paper/leak/released_audit.txt`, `released_match.csv` |
| 4.1 | Kaggle folders: 14 of 54 test images are copies | `scripts/leak_experiment.py` | `results/paper/leak/audit.txt`, Figure 1 `audit_examples.png` (local only) |
| 4.2, Fig. 2 | 99.6% vs 70.6%; 99.9% vs 69.6%; Kaggle folders 83.3% / 85.2% | `scripts/leak_experiment.py` | `results/paper/leak/leak_table.md`, `leak.json` |
| 4.3, Fig. 5 | 36 runs; gap 27.6-43.6 points, mean 35.2 | `scripts/arch_sweep.py` | `results/paper/sweep/sweep_table.md`, `sweep.json` |
| 4.3 | Gap 95% CIs, sign test p = 0.0005, network comparisons | `scripts/sweep_stats.py` | `results/paper/sweep/sweep_stats.md` |
| 4.4, Table 2 | v1-v9 accuracy, macro F1, intervals, per-class recall | `src/mouth/train_classifier.py` (commands in `docs/MODEL_LOG.md`), `scripts/paper_stats.py` | `results/models/*/`, `results/paper/stats/stats.md` |
| 4.5, Suppl. S1 | 0 of 37 McNemar tests significant | `scripts/paper_stats.py` | `results/paper/stats/stats.md` |
| 4.6, Fig. 3 | Selective prediction, ECE | `scripts/paper_stats.py` | `results/paper/stats/stats.md`, `coverage.png` |
| 4.6 | Cancer AUROC on MOD; temperature scaling | `scripts/mod_cancer_stats.py` | `results/paper/stats/cancer_calibration.md` |
| 4.7, Fig. 6 | External AUROC 0.856 vs 0.787; paired tests | `scripts/external_eval.py --mod data/mouth/mod --split data/mouth/mod/split_v1/split.csv` | `results/paper/external/zenodo/external_table.md`, `external.json` |
| 4.8 | Patient leakage on the Sri Lankan photographs | `scripts/zenodo_leak.py` | `results/paper/zenodo_leak/zenodo_leak_table.md` |
| Suppl. S3 | Copy detector: planted copies, thresholds | `scripts/detector_check.py` | `results/paper/detector/detector_check.md` |
| Suppl. | Repeated group cross-validation of standard networks | `scripts/cv_benchmark.py` | `results/paper/cv_benchmark/cv_benchmark.md` |
| Figures | Figures 2, 4, 5, 6 | `scripts/paper_figures.py` | `results/paper/figures/` |

Random seeds: 42, 43, 44 (sweep and Sri Lankan runs); 42 + repeat (cross-validation); bootstrap seed 0. Small
differences (about 1 point) between GPU types and library versions are expected; the seed-to-seed spread in Section 4.3
shows the size of this noise.
