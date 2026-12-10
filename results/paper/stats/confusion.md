# Failure analysis on the 74 test photographs (group split v1)

Final model v9: 59 of 74 correct; 15 errors, 12 of them involve the cancer class (true or predicted).

## Confusion matrix, v9 (rows true, columns predicted)

| True \ predicted | CaS | CoS | Gum | OLP | OT | cancer | Photos |
|---|---|---|---|---|---|---|---|
| CaS | 10 | 0 | 0 | 0 | 1 | 1 | 12 |
| CoS | 0 | 10 | 0 | 0 | 0 | 0 | 10 |
| Gum | 1 | 0 | 6 | 0 | 1 | 1 | 9 |
| OLP | 0 | 0 | 0 | 11 | 0 | 3 | 14 |
| OT | 0 | 0 | 0 | 0 | 7 | 2 | 9 |
| cancer | 0 | 0 | 1 | 3 | 1 | 15 | 20 |

## v9 errors by pair

| True | Predicted | Photos |
|---|---|---|
| cancer | OLP | 3 |
| OLP | cancer | 3 |
| OT | cancer | 2 |
| CaS | cancer | 1 |
| CaS | OT | 1 |
| Gum | OT | 1 |
| Gum | CaS | 1 |
| Gum | cancer | 1 |
| cancer | Gum | 1 |
| cancer | OT | 1 |

## Pooled over the eight 6-class models v2-v9 (8 files)

145 errors in all; lichen planus and cancer confused either way: 38 (26%). Photographs wrong in all 8 models: 7 of 74; wrong in at least 6: 13.

| True | Predicted | Errors |
|---|---|---|
| cancer | OLP | 21 |
| OLP | cancer | 17 |
| OT | cancer | 14 |
| cancer | Gum | 9 |
| Gum | CaS | 7 |
| OLP | OT | 7 |
| OT | OLP | 7 |
| CaS | OT | 6 |
