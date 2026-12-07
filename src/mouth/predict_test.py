"""
predict_test.py - Write the per-image predictions of an already trained disease model, so that
scripts/paper_stats.py can compare models image by image (models trained before 2026-12-07 did not save them).

For best.pt it writes, next to it:
    test_predictions.csv  every TEST image: path, true class, predicted class, pred_boost (with the model's
                          cancer boost, if it has cancer_boost.json), probability of every class
    oof_predictions.csv   ensembles only: every train+val image predicted by the member(s) that did NOT train
                          on it (427 images; used to choose an abstention threshold without touching test)

The predictions are made exactly as in training/testing (same transform, same flip TTA setting, all members).
Nothing is retrained. Existing files are kept unless --force.

Usage (repo root):
    python src\\mouth\\predict_test.py --model models\\mouth_mod_v7_dinov2_base\\best.pt
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import eval_transform, pick_device  # noqa: E402
from train_classifier import CsvImages, fold_seed, group_folds, oof_average, parse_merges, predict, read_split  # noqa: E402
from tune_cancer import load_members  # noqa: E402


def write(path, rows_paths, y_names, p, classes, boost):
    ci = classes.index(boost["class"]) if boost and boost.get("class") in classes else None
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred", "pred_boost"] + [f"p_{c}" for c in classes])
        for rp, t, pp in zip(rows_paths, y_names, p):
            q = pp.copy()
            if ci is not None:
                q[ci] *= boost["weight"]
            w.writerow([rp, t, classes[int(pp.argmax())], classes[int(q.argmax())]] + [round(float(v), 5) for v in pp])


def main():
    ap = argparse.ArgumentParser(description="Per-image test (and out-of-fold) predictions of a trained model")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", help="dataset folder (default: the one used for training)")
    ap.add_argument("--split", help="split.csv (default: the one used for training)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-oof", action="store_true", help="Skip the out-of-fold predictions")
    ap.add_argument("--force", action="store_true", help="Overwrite existing prediction files")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.model))
    test_csv, oof_csv = os.path.join(out_dir, "test_predictions.csv"), os.path.join(out_dir, "oof_predictions.csv")
    device = pick_device(args.device)
    ck = torch.load(args.model, map_location=device)
    ta = ck.get("args", {})
    classes = ck["classes"]
    c2i = {c: i for i, c in enumerate(classes)}
    root, split = args.data or ta.get("data"), args.split or ta.get("split")
    if not root or not split:
        sys.exit("give --data and --split (not stored in this checkpoint)")
    root = os.path.abspath(root)
    by = read_split(split, root)
    merges = ck.get("merges") or parse_merges(ta.get("merge"))
    for rows in by.values():
        for r in rows:
            r["class"] = merges.get(r["class"], r["class"])
    boost = None
    bp = os.path.join(out_dir, "cancer_boost.json")
    if os.path.exists(bp):
        with open(bp) as f:
            boost = json.load(f)
    members = load_members(ck, device)
    tta, k, n_rep, seed = bool(ta.get("tta")), ta.get("folds", 0) or 0, ta.get("repeats") or 1, ta.get("seed", 42)
    tf = eval_transform(ck["img"])
    dl = lambda rows: DataLoader(CsvImages(root, rows, c2i, tf), batch_size=args.bs, num_workers=args.workers)  # noqa: E731
    name = os.path.basename(out_dir)

    stale = False   # written by train_classifier.py before the cancer boost existed: add the boosted column
    if boost and os.path.exists(test_csv):
        with open(test_csv, encoding="utf-8") as f:
            stale = "pred_boost" not in f.readline()
    if args.force or stale or not os.path.exists(test_csv):
        p, _ = predict(members, dl(by["test"]), device, tta)
        write(test_csv, [r["path"] for r in by["test"]], [r["class"] for r in by["test"]], p, classes, boost)
        acc = float(np.mean([classes[int(i)] == r["class"] for i, r in zip(p.argmax(1), by["test"])]))
        print(f"{name}: test predictions for {len(p)} images (accuracy {acc:.3f}) -> {test_csv}")
    else:
        print(f"{name}: {test_csv} exists, kept (--force to redo)")

    if len(members) > 1 and not args.no_oof and (args.force or not os.path.exists(oof_csv)):
        if len(members) != k * n_rep:
            print(f"  out-of-fold skipped: {len(members)} members, expected folds {k} x repeats {n_rep}")
            return
        parts = []
        for rp in range(n_rep):   # the same folds as in training
            folds = group_folds(by["train"] + by["val"], k, fold_seed(seed, rp))
            for j in range(k):
                parts.append((folds[j], predict([members[rp * k + j]], dl(folds[j]), device, tta)[0]))
        order, p_oof, y_oof = oof_average(parts)
        write(oof_csv, order, y_oof, p_oof, classes, boost)
        print(f"  out-of-fold predictions for {len(order)} train+val images -> {oof_csv}")


if __name__ == "__main__":
    main()
