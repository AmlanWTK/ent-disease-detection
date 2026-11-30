"""
tune_cancer.py - Make a trained disease model catch more cancer, without retraining.

The model's "cancer" probability is multiplied by a weight w (>= 1) before picking the
top class. A bigger w means more cancers are caught (recall up) but more non-cancer
photos are called cancer (precision down). For a screening device a missed cancer is
worse than a false alarm, so we accept some false alarms.

How w is chosen (never on the test images):
  - ensemble (--folds K): on the out-of-fold predictions of train+val (427 images). Each
    member predicts the fold it did NOT train on, so this is honest and large. With --repeats R
    each image is averaged over the R members that did not train on it.
  - one model: on the val split (76 images).
  w = the smallest weight whose cancer recall on that set reaches --target-recall, as long
  as macro F1 drops by at most --max-f1-drop. If the target cannot be reached within that
  limit, the largest allowed weight is used.
The test images are only used to REPORT the effect (before vs after), so the numbers stay
comparable with every other model.

Usage (repo root):
    python src\\mouth\\tune_cancer.py --model models\\mouth_mod_v4_ensemble\\best.pt

Outputs next to best.pt:
    cancer_boost.json         the weight; live_demo.py applies it automatically
    cancer_boost_report.txt   before/after on the tuning set and on test
It also adds "cancer_boost" to metrics.json (shown in docs/model_results.md).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import build_model, eval_transform, pick_device  # noqa: E402
from train_classifier import (CsvImages, confusion, fold_seed, group_folds, macro_f1, oof_average,  # noqa: E402
                              parse_merges, predict, read_split)  # noqa: E402

WEIGHTS = [round(float(w), 3) for w in np.geomspace(1, 30, 41)]


def apply_boost(p, ci, w):
    q = p.copy()
    q[:, ci] *= w
    return q.argmax(1)


def stats(y, pred, ci, n_cls):
    cm = confusion(y, pred, n_cls)
    f1m, prec, rec, _ = macro_f1(cm)
    return {"accuracy": round(float(np.trace(cm) / max(cm.sum(), 1)), 4), "macro_f1": round(f1m, 4),
            "cancer_recall": round(float(rec[ci]), 4), "cancer_precision": round(float(prec[ci]), 4),
            "cancer_caught": int(cm[ci, ci]), "cancer_total": int(cm[ci].sum()),
            "false_cancer": int(cm[:, ci].sum() - cm[ci, ci])}, cm


def choose(y, p, ci, n_cls, target, max_drop):
    base = stats(y, p.argmax(1), ci, n_cls)[0]
    allowed = [w for w in WEIGHTS if stats(y, apply_boost(p, ci, w), ci, n_cls)[0]["macro_f1"] >= base["macro_f1"] - max_drop]
    for w in allowed:
        if stats(y, apply_boost(p, ci, w), ci, n_cls)[0]["cancer_recall"] >= target:
            return w, "reached target"
    return max(allowed), "target not reachable within the macro-F1 limit; largest allowed weight"


def load_members(ck, device):
    nets = []
    for sd in ck["members"] if "members" in ck else [ck["model"]]:
        m = build_model(ck["arch"], len(ck["classes"]), pretrained=False)
        m.load_state_dict(sd)
        nets.append(m.to(device).eval())
    return nets


def fmt(name, s):
    return (f"  {name:<22}{s['cancer_recall']:>8.3f} ({s['cancer_caught']}/{s['cancer_total']}){s['cancer_precision']:>11.3f}"
            f"{s['false_cancer']:>8}{s['accuracy']:>10.3f}{s['macro_f1']:>10.3f}")


def main():
    ap = argparse.ArgumentParser(description="Tune a cancer weight so the model misses fewer cancers")
    ap.add_argument("--model", required=True, help="best.pt from train_classifier.py")
    ap.add_argument("--data", help="dataset folder (default: the one used for training)")
    ap.add_argument("--split", help="split.csv (default: the one used for training)")
    ap.add_argument("--cls", default="cancer", help="class to boost")
    ap.add_argument("--target-recall", type=float, default=0.80)
    ap.add_argument("--max-f1-drop", type=float, default=0.03, help="Allowed macro-F1 loss on the tuning set")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    ck = torch.load(args.model, map_location=device)
    ta = ck.get("args", {})
    classes = ck["classes"]
    if args.cls not in classes:
        sys.exit(f"class {args.cls!r} not in model classes {classes}")
    ci, n_cls, c2i = classes.index(args.cls), len(classes), {c: i for i, c in enumerate(classes)}
    root = args.data or ta.get("data")
    split = args.split or ta.get("split")
    if not root or not split:
        sys.exit("give --data and --split (not stored in this checkpoint)")
    by = read_split(split, root)
    # older checkpoints (v1, v2) have no "merges" key, only the --merge option in "args"
    merges = ck.get("merges") or parse_merges(ta.get("merge"))
    for rows in by.values():
        for r in rows:
            r["class"] = merges.get(r["class"], r["class"])
    unknown = sorted({r["class"] for rows in by.values() for r in rows} - set(classes))
    if unknown:
        sys.exit(f"classes {unknown} in split.csv are not model classes {classes}; was the model trained with --merge?")
    tta, img, seed, k = bool(ta.get("tta")), ck["img"], ta.get("seed", 42), ta.get("folds", 0)
    n_rep = ta.get("repeats") or 1
    members = load_members(ck, device)
    tf = eval_transform(img)
    dl = lambda rows: DataLoader(CsvImages(root, rows, c2i, tf), batch_size=args.bs, num_workers=args.workers)  # noqa: E731

    # ---- tuning set (never test)
    if len(members) > 1:
        if len(members) != k * n_rep:
            sys.exit(f"checkpoint has {len(members)} members, expected folds {k} x repeats {n_rep}")
        parts = []
        for rp in range(n_rep):   # same folds as in training
            folds = group_folds(by["train"] + by["val"], k, fold_seed(seed, rp))
            for j in range(k):
                parts.append((folds[j], predict([members[rp * k + j]], dl(folds[j]), device, tta)[0]))
        _, p_tune, y_names = oof_average(parts)
        y_tune = np.array([c2i[c] for c in y_names])
        tuned_on = (f"out-of-fold predictions on train+val ({len(y_tune)} images"
                    + (f", each averaged over {n_rep} members)" if n_rep > 1 else ")"))
    else:
        p_tune, y_tune = predict(members, dl(by["val"]), device, tta)
        tuned_on = f"val split ({len(y_tune)} images)"
    print(f"tuning on {tuned_on}")
    w, why = choose(y_tune, p_tune, ci, n_cls, args.target_recall, args.max_f1_drop)

    tune_before = stats(y_tune, p_tune.argmax(1), ci, n_cls)[0]
    tune_after = stats(y_tune, apply_boost(p_tune, ci, w), ci, n_cls)[0]
    p_test, y_test = predict(members, dl(by["test"]), device, tta)
    test_before = stats(y_test, p_test.argmax(1), ci, n_cls)[0]
    test_after, cm = stats(y_test, apply_boost(p_test, ci, w), ci, n_cls)

    head = f"  {'':<22}{'cancer recall':>17}{'precision':>11}{'false':>8}{'accuracy':>10}{'macro F1':>10}"
    lines = [f"CANCER BOOST - {os.path.basename(os.path.dirname(os.path.abspath(args.model)))}", "=" * 50,
             f"weight on '{args.cls}' probability: {w}   ({why})",
             f"chosen on {tuned_on}: target recall {args.target_recall}, max macro-F1 drop {args.max_f1_drop}", "",
             "Tuning set:", head, fmt("before (weight 1)", tune_before), fmt(f"after (weight {w})", tune_after), "",
             f"TEST ({len(y_test)} images, not used for choosing):", head,
             fmt("before (weight 1)", test_before), fmt(f"after (weight {w})", test_after), "",
             "'false' = non-cancer photos called cancer.", "",
             "Recall vs weight on the tuning set (pick another with --target-recall):",
             f"  {'weight':>8}{'recall':>9}{'precision':>11}{'macro F1':>10}"]
    for ww in WEIGHTS[::4]:
        s = stats(y_tune, apply_boost(p_tune, ci, ww), ci, n_cls)[0]
        lines.append(f"  {ww:>8}{s['cancer_recall']:>9.3f}{s['cancer_precision']:>11.3f}{s['macro_f1']:>10.3f}")
    lines += ["", "test confusion matrix after boost (rows = true, cols = predicted):", "  " + " ".join(classes)]
    lines += [f"  {c:<10} {' '.join(str(v) for v in cm[i])}" for i, c in enumerate(classes)]
    lines += ["", "live_demo.py applies this weight automatically (cancer_boost.json)."]
    report = "\n".join(lines)
    print(report)

    out_dir = os.path.dirname(os.path.abspath(args.model))
    with open(os.path.join(out_dir, "cancer_boost_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    boost = {"class": args.cls, "weight": w, "tuned_on": tuned_on, "target_recall": args.target_recall,
             "max_f1_drop": args.max_f1_drop, "tune_before": tune_before, "tune_after": tune_after,
             "test_before": test_before, "test_after": test_after}
    with open(os.path.join(out_dir, "cancer_boost.json"), "w") as f:
        json.dump(boost, f, indent=2)
    mp = os.path.join(out_dir, "metrics.json")
    if os.path.exists(mp):
        with open(mp) as f:
            m = json.load(f)
        m["cancer_boost"] = boost
        with open(mp, "w") as f:
            json.dump(m, f, indent=2)
    print(f"\nSaved {os.path.join(out_dir, 'cancer_boost.json')}")


if __name__ == "__main__":
    main()
