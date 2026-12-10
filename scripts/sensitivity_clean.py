"""
sensitivity_clean.py - Every honest result recomputed without the test photographs that have a copy in training or
validation (residual copies found after the split was built; see scripts/residual_copies.py).

Copies = union of (a) the authors' eye check of the 24 closest pairs (results/paper/detector/eye_check.csv, rows
marked A), (b) the SIFT-verified pairs (residual_copies.csv, copy == True; all 40 not in (a) were also marked A by
eye in residual_eye_check.csv). The pairs are joined into copy groups (union-find over the 501 original photos).

  split v1 (74 test photos)   a test photo is "copied" if its copy group contains a training or validation photo.
  regrouped release (rel_v1)  a test image is "copied" if its source photo's copy group contains the source photo of
                              any training image (needs data/mouth/leak_experiment/rel_v1.csv: local data).

For every prediction file in release/predictions on these test sets: accuracy and macro F1 on all test items and on
the clean ones, with 95% bootstrap intervals over photographs (2,000 resamples; for rel_v1 the images of one
source photo are resampled together). Writes results/paper/detector/sensitivity.md and sensitivity.json.

Usage:  python scripts/sensitivity_clean.py
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np


def norm(p):
    return p.replace("\\", "/")


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def scores(y, p, g, boot=2000, seed=0):
    """accuracy, macro F1 and photo-level bootstrap intervals; y, p class names; g photo id per item."""
    cls = sorted(set(y) | set(p))
    c2i = {c: i for i, c in enumerate(cls)}
    y, p = np.array([c2i[v] for v in y]), np.array([c2i[v] for v in p])
    ids = {}
    gi = np.array([ids.setdefault(v, len(ids)) for v in g])
    members = [np.flatnonzero(gi == k) for k in range(len(ids))]
    n = len(cls)

    def f1(yy, pp):
        cm = np.bincount(yy * n + pp, minlength=n * n).reshape(n, n)
        tp = np.diag(cm).astype(float)
        present = cm.sum(1) > 0
        pr, rc = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
        return float((2 * pr * rc / np.maximum(pr + rc, 1e-9))[present].mean())

    rng = np.random.default_rng(seed)
    a, f = [], []
    for _ in range(boot):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        a.append(float((y[i] == p[i]).mean()))
        f.append(f1(y[i], p[i]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"n": int(len(y)), "photos": len(ids), "acc": float((y == p).mean()), "acc_ci": q(a),
            "f1": f1(y, p), "f1_ci": q(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--rel-v1", default=os.path.join("data", "mouth", "leak_experiment", "rel_v1.csv"))
    ap.add_argument("--det", default=os.path.join("results", "paper", "detector"))
    ap.add_argument("--pred", default=os.path.join("release", "predictions"))
    args = ap.parse_args()

    uf = UF()
    pairs = 0
    for r in csv.DictReader(open(os.path.join(args.det, "eye_check.csv"), newline="", encoding="utf-8")):
        if r["eye"] == "A":
            uf.union(norm(r["test_photo"]), norm(r["train_or_val_photo"]))
            pairs += 1
    for r in csv.DictReader(open(os.path.join(args.det, "residual_copies.csv"), newline="", encoding="utf-8")):
        if r["copy"] == "True":
            uf.union(norm(r["a"]), norm(r["b"]))
            pairs += 1

    rows = list(csv.DictReader(open(args.split, newline="", encoding="utf-8")))
    side = {norm(r["path"]): r["split"] for r in rows}
    comp = defaultdict(set)
    for p in side:
        comp[uf.find(p)].add(p)
    copied_v1 = {p for p, s in side.items() if s == "test"
                 and any(side.get(q) in ("train", "val") for q in comp[uf.find(p)] if q != p)}
    n_groups = sum(1 for c in comp.values() if len(c) > 1)
    out = {"copy_pairs_used": pairs, "copy_groups": n_groups,
           "photos_in_copy_groups": sum(len(c) for c in comp.values() if len(c) > 1),
           "split_v1_copied_test": sorted(copied_v1), "split_v1": {}, "rel_v1": {}}

    L = ["# Sensitivity analysis: test photographs with a copy in training or validation removed", "",
         f"Copy groups among the 501 photographs: {n_groups} ({out['photos_in_copy_groups']} photos), from the eye "
         f"check and the SIFT-verified pairs. Group split v1: {len(copied_v1)} of "
         f"{sum(1 for s in side.values() if s == 'test')} test photographs have a copy in training or validation.",
         "", "## Group split v1", "",
         "| Predictions | Accuracy, all 74 (95% CI) | Accuracy, clean (95% CI) | Change | Macro F1, all | Macro F1, clean |",
         "|---|---|---|---|---|---|"]
    pct = lambda s: f"{100 * s['acc']:.1f}% ({100 * s['acc_ci'][0]:.0f}-{100 * s['acc_ci'][1]:.0f})"  # noqa: E731
    for fp in sorted(glob.glob(os.path.join(args.pred, "*.csv"))):
        pr = list(csv.DictReader(open(fp, newline="", encoding="utf-8")))
        if not pr or norm(pr[0]["path"]) not in side or len(pr) != 74:
            continue
        name = os.path.basename(fp)[:-4]
        al = scores([r["true"] for r in pr], [r["pred"] for r in pr], [norm(r["path"]) for r in pr])
        cl_rows = [r for r in pr if norm(r["path"]) not in copied_v1]
        cl = scores([r["true"] for r in cl_rows], [r["pred"] for r in cl_rows], [norm(r["path"]) for r in cl_rows])
        out["split_v1"][name] = {"all": al, "clean": cl}
        L.append(f"| {name} | {pct(al)} | {pct(cl)} (n={cl['n']}) | {100 * (cl['acc'] - al['acc']):+.1f} | "
                 f"{al['f1']:.3f} | {cl['f1']:.3f} |")

    if os.path.exists(args.rel_v1):
        rr = list(csv.DictReader(open(args.rel_v1, newline="", encoding="utf-8")))
        base = defaultdict(list)
        for r in rr:
            base[os.path.basename(norm(r["path"]))].append(r)
        train_comps = {uf.find(norm(r["source"])) for r in rr if r["split"] == "train"}
        test = [r for r in rr if r["split"] == "test"]
        copied_rel = {os.path.basename(norm(r["path"])) for r in test
                      if uf.find(norm(r["source"])) in train_comps}
        src_of = {os.path.basename(norm(r["path"])): norm(r["source"]) for r in test}
        out["rel_v1_copied_test_images"] = len(copied_rel)
        out["rel_v1_copied_test_photos"] = len({src_of[b] for b in copied_rel})
        L += ["", "## Released augmented MOD regrouped by photograph (rel_v1)", "",
              f"{len(copied_rel)} of {len(test)} test images ({out['rel_v1_copied_test_photos']} source photographs of "
              f"{len(set(src_of.values()))}) have a copy of their photograph among the training images. Intervals "
              "resample source photographs.", "",
              "| Predictions | Accuracy, all (95% CI) | Accuracy, clean (95% CI) | Change | Macro F1, all | Macro F1, clean |",
              "|---|---|---|---|---|---|"]
        for fp in sorted(glob.glob(os.path.join(args.pred, "*rel_v1*.csv"))):
            pr = list(csv.DictReader(open(fp, newline="", encoding="utf-8")))
            keep = [r for r in pr if os.path.basename(norm(r["path"])) in src_of]
            if len(keep) != len(pr):
                continue
            g = [src_of[os.path.basename(norm(r["path"]))] for r in pr]
            al = scores([r["true"] for r in pr], [r["pred"] for r in pr], g)
            cr = [(r, gg) for r, gg in zip(pr, g) if os.path.basename(norm(r["path"])) not in copied_rel]
            cl = scores([r["true"] for r, _ in cr], [r["pred"] for r, _ in cr], [gg for _, gg in cr])
            name = os.path.basename(fp)[:-4]
            out["rel_v1"][name] = {"all": al, "clean": cl}
            L.append(f"| {name} | {pct(al)} | {pct(cl)} (n={cl['n']}) | {100 * (cl['acc'] - al['acc']):+.1f} | "
                     f"{al['f1']:.3f} | {cl['f1']:.3f} |")

    L += ["", "Copied test photographs of split v1:", ""] + [f"- {p}" for p in sorted(copied_v1)]
    with open(os.path.join(args.det, "sensitivity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.det, "sensitivity.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\n".join(L))


if __name__ == "__main__":
    main()
