# Statistics audit (professor review, issue 5), 2026-12-10

Every statistical routine the paper uses was read line by line and, where possible, checked numerically against
SciPy 1.13 (Mac venv).

## Routines checked

| Routine | Where | Check | Result |
|---|---|---|---|
| Two-sided t p-value (incomplete beta) and t quantile | `cv_benchmark.py` | vs `scipy.stats.t` at t = 0.5, 1.0, 2.1, 3.7; df = 1, 2, 14 | Identical to 6 decimals |
| Corrected repeated k-fold t-test (Nadeau and Bengio; Bouckaert and Frank) | `cv_benchmark.py` | Formula; test/train ratio | Correct: se = sqrt((1/J + n_test/n_train) var(d)), J = 15, df = 14; ratio = 1 fold / 3 training folds = 0.33 (one fold is validation), as stated |
| Exact McNemar | `paper_stats.py` | vs `scipy.stats.binomtest` | Identical |
| Holm step-down | `paper_stats.py`, `sweep_stats.py`, `cv_benchmark.py`, `external_eval.py` | By hand on [0.01, 0.04, 0.03, 0.2] | Correct, monotone |
| AUROC (Mann-Whitney, average ranks for ties) | `external_eval.py` | vs `scipy.stats.mannwhitneyu` with ties | Identical |
| Cluster bootstrap | `paper_stats.py`, `sweep_stats.py`, `sensitivity_clean.py` | Code | Draws whole photograph groups with replacement; copies of one photograph count as one unit |
| Patient bootstrap | `external_eval.py`, `zenodo_leak.py` | Code | Draws whole patients; paired AUROC differences score both models on the same resample |
| Model comparisons on the honest split | `paper_stats.py` | Test-set size | All 37 McNemar comparisons are on the 74 test photographs (one image each), so pairs are photographs |

No implementation error was found.

## Problems in how results are used or described

1. **The 12 network-seed runs are not 12 independent observations (important).** Section 4.3 gives a pooled
   95% CI over the 12 gaps (32.3-38.0) and a sign test (p = 0.0005). The runs share one test set and one training
   set, and the three seeds of a network differ only in training randomness, so this interval and p-value overstate
   the evidence. Fix: report the 12 gaps descriptively (range, all positive), keep the per-network intervals over
   seeds labelled as training variability only, and base inference on the photograph-level bootstrap (per network,
   models held fixed). Drop the sign test.

2. **The honest test set was seen during model development (important).** Models v1-v9 were trained one after
   another with their test accuracy recorded each time (docs/MODEL_LOG.md), and the live-demo pick
   (`model_results.py --pick`) chose by test macro F1. Several verdicts cite the test result ("not better on test").
   So v9 was chosen among nine versions whose results on the same 74 photographs were visible, its 79.7% may be
   optimistic (v7 scored 81.1% on the same photographs), and checklist item 6
   ("touch the test set once") is not what we did. Split v1c's 62 test photographs are a subset of the same photos.
   Not affected: the leak gap and the sweep (one fixed recipe, chosen before those runs) and the external test.
   Fix: say this in Methods and Limitations, report v9's cross-validation result as the selection-free estimate
   beside the test result, and present v1c's result as a re-evaluation of a recipe fixed before the v1c split
   existed (still on photographs seen before).

3. **What the intervals cover (minor, wording).** Bootstrap intervals hold the trained models fixed: they reflect
   test-sampling uncertainty, not training randomness. Seed intervals reflect training randomness only. Say so
   once in 3.7.

4. **Gap interval (minor).** The bootstrap for the gap resamples the released-folder and regrouped test sets
   independently, although both are drawn from the same photographs. This ignores their correlation; state it.

5. **Bootstrap p-values (minor).** Two-sided p = 2 x the smaller tail of the bootstrap distribution of the
   difference. A common approximation; name it in 3.7.

6. **Resample counts (minor).** External intervals use 1,000 patient resamples; the paired AUROC tests and all MOD
   intervals 2,000. 3.7 says 1,000 for the external set; add that the paired tests use 2,000.

7. **Photo vs patient split on the Sri Lankan set (fine as written).** The two splits have different test sets, so
   the 10-point difference is a comparison of two evaluations, reported per seed (1-17). No pooled test is claimed.

## Copy-detection cut-off (threshold sensitivity)

`scripts/threshold_sensitivity.py` -> `results/paper/detector/threshold_sensitivity.md`. Any keypoint cut-off from 8
to 30 inliers links exactly the same 12 of 74 split v1 test photographs, and none of split v1c's 62. Below 8 (the
maximum seen between photographs of different classes) the links are mostly not copies (37 of 74 at 4 inliers; 50
of 74 if every embedding candidate counted). The grouping, and therefore split v1c, does not depend on the chosen
cut-off within the plausible range.
