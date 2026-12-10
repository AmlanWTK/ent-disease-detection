"""
confusion_table.py - Failure analysis of the honest benchmark (CLAIM 2024 item 39).

Reads the released test predictions (release/predictions/mouth_mod_v*.csv: path, true, pred, ...) on the 74 test
photographs of group split v1 and writes results/paper/stats/confusion.md: the confusion matrix of the final model (v9),
its errors by pair, the pooled error pairs of the eight 6-class models v2-v9, and how many photographs every model gets
wrong.

Usage:  python scripts/confusion_table.py [--pred release/predictions] [--out results/paper/stats/confusion.md]
"""

import argparse
import collections
import csv
import glob
import os

CLASSES = ["CaS", "CoS", "Gum", "OLP", "OT", "cancer"]
FINAL = "mouth_mod_v9_dinov2_base_x10.csv"


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--pred", default=os.path.join("release", "predictions"))
    ap.add_argument("--out", default=os.path.join("results", "paper", "stats", "confusion.md"))
    args = ap.parse_args()

    rows = load(os.path.join(args.pred, FINAL))
    m = collections.Counter((r["true"], r["pred"]) for r in rows)
    errs = collections.Counter({k: v for k, v in m.items() if k[0] != k[1]})
    n_err = sum(errs.values())
    with_cancer = sum(v for (t, p), v in errs.items() if "cancer" in (t, p))

    files = sorted(f for v in range(2, 10) for f in glob.glob(os.path.join(args.pred, f"mouth_mod_v{v}_*.csv")))
    pool, wrong = collections.Counter(), collections.Counter()
    for f in files:
        for r in load(f):
            if r["true"] != r["pred"]:
                pool[(r["true"], r["pred"])] += 1
                wrong[r["path"]] += 1
    n_pool = sum(pool.values())
    olp_ca = pool[("OLP", "cancer")] + pool[("cancer", "OLP")]

    L = ["# Failure analysis on the 74 test photographs (group split v1)", "",
         f"Final model v9: {len(rows) - n_err} of {len(rows)} correct; {n_err} errors, {with_cancer} of them involve the "
         f"cancer class (true or predicted).", "", "## Confusion matrix, v9 (rows true, columns predicted)", "",
         "| True \\ predicted | " + " | ".join(CLASSES) + " | Photos |", "|---" * (len(CLASSES) + 2) + "|"]
    for t in CLASSES:
        L.append(f"| {t} | " + " | ".join(str(m[(t, p)]) for p in CLASSES) + f" | {sum(m[(t, p)] for p in CLASSES)} |")
    L += ["", "## v9 errors by pair", "", "| True | Predicted | Photos |", "|---|---|---|"]
    L += [f"| {t} | {p} | {v} |" for (t, p), v in errs.most_common()]
    L += ["", f"## Pooled over the eight 6-class models v2-v9 ({len(files)} files)", "",
          f"{n_pool} errors in all; lichen planus and cancer confused either way: {olp_ca} ({olp_ca / n_pool:.0%}). "
          f"Photographs wrong in all {len(files)} models: {sum(1 for v in wrong.values() if v == len(files))} of "
          f"{len(rows)}; wrong in at least 6: {sum(1 for v in wrong.values() if v >= 6)}.", "",
          "| True | Predicted | Errors |", "|---|---|---|"]
    L += [f"| {t} | {p} | {v} |" for (t, p), v in pool.most_common(8)]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"[confusion] v9 {n_err} errors ({with_cancer} with cancer); pooled {n_pool}, OLP<->cancer {olp_ca} -> {args.out}")


if __name__ == "__main__":
    main()
