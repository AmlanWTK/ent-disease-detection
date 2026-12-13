"""
cv_copy_sensitivity.py - How much do residual copies inflate the repeated cross-validation of cv_benchmark.py?

cv_benchmark.py deals the 469 photo groups of split v1 into folds. Split v1 predates the residual-copy search
(residual_copies.py), so the 30 verified copy groups of split v1c can be divided between folds, and some test
photographs of a fold have a verified copy in that fold's training set. This script needs no training: it rebuilds
the folds exactly as cv_benchmark.py did, marks every test photograph whose split v1c group also has a photograph
in that fold's training set ("copied"), and recomputes from the saved predictions:

  - per network: fold macro F1 and accuracy, all test photographs vs clean ones only (copied removed);
  - accuracy on the copied photographs themselves;
  - pooled out-of-fold macro F1 and accuracy per repeat, all vs clean;
  - the 15 pairwise differences in fold macro F1 on clean photographs (corrected repeated k-fold t-test, same
    test-to-training ratio as cv_benchmark.py, Holm over the pairs), next to the original ones.

A secondary column also removes test photographs whose copy is only in the validation fold (used for early stopping).

Needs: results/paper/cv_benchmark/runs/<arch>_r<rep>_f<k>/test_predictions.csv (kept by cv_benchmark.py),
data/mouth/mod/split_v1/split.csv, release/mod_split_v1c.csv. No images are read.

Usage (repo root):
    python scripts/cv_copy_sensitivity.py
Writes results/paper/cv_benchmark/copy_sensitivity.md and copy_sensitivity.json.
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import cv_benchmark as cvb  # noqa: E402  (make_folds, statistics; same code as the benchmark)


def norm(p):
    """Last three path parts (Testing/CaS/_400.jpg), so absolute and relative paths match."""
    parts = p.replace("\\", "/").split("/")
    return "/".join(parts[-3:])


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fold_sides(rows, fold_of, k_test, k=cvb.K):
    k_val = (k_test + 1) % k
    return {norm(r["path"]): ("test" if fold_of[r["group"]] == k_test else
                              "val" if fold_of[r["group"]] == k_val else "train") for r in rows}


def metrics(pr, classes):
    if not pr:
        return None, None
    y, q = [t for _, t, _ in pr], [x for _, _, x in pr]
    return cvb.macro_f1(y, q, classes), float(np.mean([a == b for a, b in zip(y, q)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join("results", "paper", "cv_benchmark", "runs"))
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--v1c", default=os.path.join("release", "mod_split_v1c.csv"))
    ap.add_argument("--archs", default=",".join(cvb.ARCHS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=os.path.join("results", "paper", "cv_benchmark"))
    args = ap.parse_args()

    rows = read_csv(args.split)
    v1c = {norm(r["path"]): r["group"] for r in read_csv(args.v1c)}
    missing = [r["path"] for r in rows if norm(r["path"]) not in v1c]
    if missing:
        sys.exit(f"{len(missing)} photographs of split v1 are not in {args.v1c}, e.g. {missing[:3]}")
    n = len(rows)
    ratio = (n / cvb.K) / (n * (cvb.K - 2) / cvb.K)
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]

    # which test photographs of each fold have a verified copy in training (or in validation)
    copied, copied_val, fold_test = {}, {}, {}
    for rep in range(args.repeats):
        fold_of = cvb.make_folds(rows, rep)
        for k in range(cvb.K):
            side = fold_sides(rows, fold_of, k)
            sides_of_group = defaultdict(set)
            for p, s in side.items():
                sides_of_group[v1c[p]].add(s)
            test = {p for p, s in side.items() if s == "test"}
            fold_test[(rep, k)] = test
            copied[(rep, k)] = {p for p in test if "train" in sides_of_group[v1c[p]]}
            copied_val[(rep, k)] = {p for p in test if sides_of_group[v1c[p]] & {"train", "val"}}

    classes = sorted({cvb.MERGE.get(r["class"], r["class"]) for r in rows})
    res, f1_all, f1_clean, f1_clean_v = {}, {}, {}, {}
    problems = []
    for a in archs:
        fa, fc, fcv, aa, ac, acv, acop = [], [], [], [], [], [], []
        pooled = []
        for rep in range(args.repeats):
            P_all, P_clean, P_clean_v = [], [], []
            for k in range(cvb.K):
                path = os.path.join(args.runs, f"{a}_r{rep}_f{k}", "test_predictions.csv")
                if not os.path.exists(path):
                    problems.append(f"missing {path}")
                    for lst in (fa, fc, fcv, aa, ac, acv):
                        lst.append(None)
                    continue
                pr = [(norm(p), t, q) for p, t, q in cvb.read_preds(path)]
                got = {p for p, _, _ in pr}
                if got != fold_test[(rep, k)]:
                    problems.append(f"{a}_r{rep}_f{k}: predicted photographs differ from the rebuilt fold "
                                    f"({len(got ^ fold_test[(rep, k)])} differ); fold reconstruction failed")
                cp, cpv = copied[(rep, k)], copied_val[(rep, k)]
                clean = [x for x in pr if x[0] not in cp]
                clean_v = [x for x in pr if x[0] not in cpv]
                cop = [x for x in pr if x[0] in cp]
                for lst, part in ((fa, pr), (fc, clean), (fcv, clean_v)):
                    lst.append(metrics(part, classes)[0])
                aa.append(metrics(pr, classes)[1])
                ac.append(metrics(clean, classes)[1])
                acv.append(metrics(clean_v, classes)[1])
                acop += [t == q for _, t, q in cop]
                P_all += pr
                P_clean += clean
                P_clean_v += clean_v
            if len(P_all) == n:
                pooled.append({"all": dict(zip(("macro_f1", "accuracy"), metrics(P_all, classes))),
                               "clean": dict(zip(("macro_f1", "accuracy"), metrics(P_clean, classes))),
                               "clean_no_val_copy": dict(zip(("macro_f1", "accuracy"), metrics(P_clean_v, classes))),
                               "n_clean": len(P_clean), "n_clean_no_val_copy": len(P_clean_v)})
        ok = [i for i, x in enumerate(fa) if x is not None]
        if not ok:
            continue
        mean = lambda xs: float(np.mean([xs[i] for i in ok]))
        sd = lambda xs: float(np.std([xs[i] for i in ok], ddof=1)) if len(ok) > 1 else 0.0
        res[a] = {"folds": len(ok),
                  "fold_macro_f1_all": mean(fa), "fold_macro_f1_all_sd": sd(fa),
                  "fold_macro_f1_clean": mean(fc), "fold_macro_f1_clean_sd": sd(fc),
                  "fold_macro_f1_clean_no_val_copy": mean(fcv),
                  "fold_accuracy_all": mean(aa), "fold_accuracy_clean": mean(ac),
                  "fold_accuracy_clean_no_val_copy": mean(acv),
                  "copied_test_photographs": len(acop),
                  "accuracy_on_copied": float(np.mean(acop)) if acop else None,
                  "pooled": pooled}
        f1_all[a], f1_clean[a], f1_clean_v[a] = fa, fc, fcv

    pairs = []
    names = [a for a in archs if a in res]
    for a, b in combinations(names, 2):
        row = {"a": a, "b": b}
        for key, F in (("all", f1_all), ("clean", f1_clean), ("clean_no_val_copy", f1_clean_v)):
            d = [x - y for x, y in zip(F[a], F[b]) if x is not None and y is not None]
            m, p, ci = cvb.corrected_t(d, ratio)
            row[key] = {"diff": m, "ci95": ci, "p": p}
        pairs.append(row)
    for key in ("all", "clean", "clean_no_val_copy"):
        for pr, ph in zip(pairs, cvb.holm([x[key]["p"] for x in pairs])):
            pr[key]["p_holm"] = ph

    n_cop = [len(copied[x]) for x in sorted(copied)]
    n_copv = [len(copied_val[x]) for x in sorted(copied_val)]
    L = ["# Repeated cross-validation without test photographs that have a verified copy in training", "",
         f"Folds rebuilt exactly as in cv_benchmark.py (groups of split v1, {args.repeats} repeats x {cvb.K} folds). "
         f"A test photograph is 'copied' if its split v1c group (verified copy links) also has a photograph in that "
         f"fold's training set: {min(n_cop)}-{max(n_cop)} per fold, {sum(n_cop)} test predictions in all "
         f"({sum(n_cop) / args.repeats:.1f} of {n} photographs per repeat). Counting copies in the validation fold "
         f"as well: {min(n_copv)}-{max(n_copv)} per fold, {sum(n_copv)} in all. "
         f"Clean = copied photographs removed; the model and its predictions are unchanged.", ""]
    if problems:
        L += ["**Problems:** " + "; ".join(problems[:10]) + (" ..." if len(problems) > 10 else ""), ""]
    L += ["| Network | Folds | Macro F1, fold mean: all (SD) | clean (SD) | change | clean, also without validation "
          "copies | Accuracy, fold mean: all | clean | change | Accuracy on the copied photographs |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a in names:
        r = res[a]
        acc_cop = "-" if r["accuracy_on_copied"] is None else f"{100 * r['accuracy_on_copied']:.1f}%"
        L.append(f"| {a} | {r['folds']}/{args.repeats * cvb.K} | {r['fold_macro_f1_all']:.3f} "
                 f"({r['fold_macro_f1_all_sd']:.3f}) | {r['fold_macro_f1_clean']:.3f} ({r['fold_macro_f1_clean_sd']:.3f}) "
                 f"| {r['fold_macro_f1_clean'] - r['fold_macro_f1_all']:+.3f} | {r['fold_macro_f1_clean_no_val_copy']:.3f} "
                 f"| {100 * r['fold_accuracy_all']:.1f}% | {100 * r['fold_accuracy_clean']:.1f}% "
                 f"| {100 * (r['fold_accuracy_clean'] - r['fold_accuracy_all']):+.1f} "
                 f"| {acc_cop} "
                 f"(n={r['copied_test_photographs']}) |")
    L += ["", "Pooled out-of-fold results per repeat (all / clean):", ""]
    for a in names:
        L.append(f"- {a}: macro F1 " + ", ".join(f"{p['all']['macro_f1']:.3f} / {p['clean']['macro_f1']:.3f}"
                                                for p in res[a]["pooled"])
                 + "; accuracy " + ", ".join(f"{100 * p['all']['accuracy']:.1f}% / {100 * p['clean']['accuracy']:.1f}%"
                                              for p in res[a]["pooled"]))
    L += ["", f"## Pairwise differences in fold macro F1 (corrected repeated k-fold t-test, test/train ratio {ratio:.2f}; "
          f"Holm over {len(pairs)} pairs)", "",
          "| A | B | All: A - B (95% CI), p (Holm) | Clean: A - B (95% CI), p (Holm) | Clean, also without validation "
          "copies: p (Holm) |", "|---|---|---|---|---|"]
    fmt = lambda x: (f"{x['diff']:+.3f} ({x['ci95'][0]:+.3f} to {x['ci95'][1]:+.3f}), {cvb.fp(x['p_holm'])}")
    for pr in sorted(pairs, key=lambda x: x["all"]["p"]):
        L.append(f"| {pr['a']} | {pr['b']} | {fmt(pr['all'])} | {fmt(pr['clean'])} | "
                 f"{cvb.fp(pr['clean_no_val_copy']['p_holm'])} |")
    sig = lambda key: sum(pr[key]["p_holm"] < 0.05 for pr in pairs)
    flips = [f"{pr['a']} vs {pr['b']}" for pr in pairs
             if (pr["all"]["p_holm"] < 0.05) != (pr["clean"]["p_holm"] < 0.05)]
    order = lambda key: [a for a in sorted(names, key=lambda a: -res[a][key])]
    L += ["", f"Pairs significant after Holm: all {sig('all')}, clean {sig('clean')}, "
              f"clean without validation copies {sig('clean_no_val_copy')}. "
              f"Pairs that change side of 0.05 (all vs clean): {', '.join(flips) if flips else 'none'}.",
          f"Ranking by fold macro F1, all: {', '.join(order('fold_macro_f1_all'))}; "
          f"clean: {', '.join(order('fold_macro_f1_clean'))}."]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "copy_sensitivity.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.out, "copy_sensitivity.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"copied_per_fold": n_cop, "copied_or_val_per_fold": n_copv, "networks": res, "pairs": pairs,
                   "test_train_ratio": ratio, "problems": problems}, f, indent=1)
    print("\n".join(L))
    print(f"\nSaved {args.out}/copy_sensitivity.md and copy_sensitivity.json")
    if problems:
        print(f"\nWARNING: {len(problems)} problems (see the top of the table).")


if __name__ == "__main__":
    main()
