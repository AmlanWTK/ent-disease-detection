"""threshold_sensitivity.py - Do the honest results depend on where the copy-detection cut-off is set?

The keypoint check counts a candidate pair as a copy at >= 15 RANSAC inliers (null maximum 8 among 500 pairs from
different classes). Here the cut-off is varied from very loose to strict, and for each one:

  - how many test photographs of split v1 and of split v1c have a linked photograph in training or validation;
  - the accuracy (photo-level 95% bootstrap interval) of every saved 74-photo prediction file on split v1's test
    photographs that remain unlinked, and of the split v1c prediction files on v1c's.

"all candidates" treats every one of the 3,020 embedding candidates (DINOv2 cosine >= 0.85) as a copy: the most
conservative possible grouping. The eye-check pairs marked A are always included.

Writes results/paper/detector/threshold_sensitivity.md and .json.

Usage:  python scripts/threshold_sensitivity.py [--pred release/predictions] [--pred-v1c DIR ...]
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from sensitivity_clean import UF, norm, scores  # noqa: E402

CUTS = [0, 4, 8, 10, 12, 15, 20, 30]     # 0 = all candidates


def linked_test(split_rows, links):
    uf = UF()
    for a, b in links:
        uf.union(a, b)
    side = {norm(r["path"]): r["split"] for r in split_rows}
    comp = defaultdict(set)
    for p in side:
        comp[uf.find(p)].add(p)
    return {p for p, s in side.items() if s == "test"
            and any(side.get(q) in ("train", "val") for q in comp[uf.find(p)] if q != p)}


def pred_files(dirs, test_paths):
    out = {}
    for d in dirs:
        for fp in sorted(glob.glob(os.path.join(d, "*.csv"))):
            with open(fp, newline="", encoding="utf-8") as f:
                pr = list(csv.DictReader(f))
            if pr and "true" in pr[0] and {norm(r["path"]) for r in pr} == test_paths:
                out[os.path.basename(fp)[:-4]] = pr
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--det", default=os.path.join(ROOT, "results", "paper", "detector"))
    ap.add_argument("--split", default=os.path.join(ROOT, "data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--split-v1c", default=os.path.join(ROOT, "data", "mouth", "mod", "split_v1c", "split.csv"))
    ap.add_argument("--pred", nargs="*", default=[os.path.join(ROOT, "release", "predictions")])
    ap.add_argument("--pred-v1c", nargs="*", default=[os.path.join(ROOT, "release", "predictions_v1c")])
    args = ap.parse_args()

    with open(os.path.join(args.det, "eye_check.csv"), newline="", encoding="utf-8") as f:
        eye = [(norm(r["test_photo"]), norm(r["train_or_val_photo"])) for r in csv.DictReader(f) if r["eye"] == "A"]
    with open(os.path.join(args.det, "residual_copies.csv"), newline="", encoding="utf-8") as f:
        cand = [(norm(r["a"]), norm(r["b"]), int(r["inliers"])) for r in csv.DictReader(f)]
    splits = {}
    for name, path in (("v1", args.split), ("v1c", args.split_v1c)):
        if os.path.exists(path):
            with open(path, newline="") as f:
                splits[name] = list(csv.DictReader(f))
    preds = {}
    for name, dirs in (("v1", args.pred), ("v1c", args.pred_v1c)):
        if name in splits:
            tp = {norm(r["path"]) for r in splits[name] if r["split"] == "test"}
            preds[name] = pred_files(dirs, tp)

    out = {"cuts": {}}
    L = ["# Sensitivity of the honest results to the copy-detection cut-off", "",
         f"Candidates: {len(cand)} embedding pairs; eye-check copies always included ({len(eye)}). "
         "Cut-off = minimum RANSAC inliers for a candidate to count as a copy (paper: 15; null maximum 8). "
         "'all' = every candidate counts.", ""]
    header = "| Cut-off | Links | " + " | ".join(f"Split {s}: linked test photos" for s in splits) + " |"
    L += [header, "|---|---|" + "---|" * len(splits)]
    linked = {}
    for c in CUTS:
        links = eye + [(a, b) for a, b, n in cand if (c == 0 or n >= c)]
        row = {s: linked_test(rows, links) for s, rows in splits.items()}
        linked[c] = row
        lab = "all" if c == 0 else str(c)
        L.append(f"| {lab} | {len(links)} | " + " | ".join(
            f"{len(row[s])} of {sum(1 for r in splits[s] if r['split'] == 'test')}" for s in splits) + " |")
        out["cuts"][lab] = {"links": len(links), **{f"linked_test_{s}": sorted(row[s]) for s in splits}}

    pct = lambda s: f"{100 * s['acc']:.1f} ({100 * s['acc_ci'][0]:.0f}-{100 * s['acc_ci'][1]:.0f}), n={s['n']}"  # noqa
    for s in splits:
        if not preds.get(s):
            L += ["", f"No prediction files for split {s} yet."]
            continue
        L += ["", f"## Accuracy on the unlinked test photographs of split {s} (95% CI)", "",
              "| Predictions | " + " | ".join("all" if c == 0 else f">= {c}" for c in CUTS) + " | No removal |",
              "|---|" + "---|" * (len(CUTS) + 1)]
        out[f"acc_{s}"] = {}
        for name, pr in preds[s].items():
            cells, rec = [], {}
            for c in CUTS:
                keep = [r for r in pr if norm(r["path"]) not in linked[c][s]]
                sc = scores([r["true"] for r in keep], [r["pred"] for r in keep], [norm(r["path"]) for r in keep])
                rec["all" if c == 0 else str(c)] = sc
                cells.append(pct(sc))
            full = scores([r["true"] for r in pr], [r["pred"] for r in pr], [norm(r["path"]) for r in pr])
            rec["none"] = full
            out[f"acc_{s}"][name] = rec
            L.append(f"| {name} | " + " | ".join(cells) + f" | {pct(full)} |")

    with open(os.path.join(args.det, "threshold_sensitivity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.det, "threshold_sensitivity.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
