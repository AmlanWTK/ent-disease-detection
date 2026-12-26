# Repeated group cross-validation over the 501 MOD photographs

5-fold, class-stratified by photo group, 3 repeats; 6 classes (MC + OC merged). Test = one fold, validation = the next, training = the other three. Same recipe as the paper.

| Network | Folds | Macro F1, fold mean (SD) | Accuracy, fold mean | Pooled out-of-fold macro F1 per repeat | Pooled accuracy per repeat |
|---|---|---|---|---|---|
| dinov2_base | 15/15 | 0.715 (0.042) | 71.5% | 0.730, 0.714, 0.712 | 72.3%, 70.7%, 71.5% |

## Pairwise differences in fold macro F1 (corrected repeated k-fold t-test, test/train ratio 0.33; Holm over 0 pairs)

| A | B | A - B (95% CI) | p | p (Holm) |
|---|---|---|---|---|
