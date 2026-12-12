"""
kaggle_oral_leak.py - How much does the copy leak inflate accuracy on the Kaggle "Oral Diseases" dataset?
(paper option 1, dataset 1; run after scripts/kaggle_oral_audit.py, whose groups.csv and cross_class_pairs.csv are
in the repository)

Data: the six-class set used in published work (11,653 images; scripts/kaggle_oral_audit.py), labels as released.
Two protocols, 70/15/15 train/validation/test, stratified by class, three seeds each (the seed also draws the split):
  random   images assigned at random, as in published work (copies of a photograph fall on both sides)
  group    whole copy groups assigned (main audit settings), and groups joined by a copy filed under another class
           kept together, so no photograph is on two sides, under any label
Training: DINOv2-base with the recipe of the MOD architecture sweep (AdamW, lr 3e-4, body x0.1, up to 30 epochs, early
stop on validation macro F1, 224 px, gradient checkpointing, no TTA).

Each run reports test accuracy and macro F1, and accuracy on test images with and without a copy in training (random
split) and on test images that have a copy under another label (both splits).

Writes results/paper/kaggle_oral/leak/: leak.md, leak.json, runs/<name>/ (metrics, predictions, split CSV; no images,
no weights). Models in models/paper_kaggle_oral/<name>/. Finished runs are skipped (restartable).

Usage (repo root):
    python scripts/kaggle_oral_leak.py --download     # once, on a new machine: fetch the dataset with kagglehub
    python scripts/kaggle_oral_leak.py --dry-run      # write the 6 split CSVs and print counts
    python scripts/kaggle_oral_leak.py                # the 6 runs (about 4 h on one RTX 3080)
    python scripts/kaggle_oral_leak.py --summary-only
"""

import argparse
import csv
import json
import os
import random
import shlex
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CACHE = os.path.join(REPO, "data", "external", "kaggle_oral_diseases")
ROOT = os.path.join(CACHE, "datasets", "salmansajid05", "oral-diseases", "versions", "3")
AUDIT = os.path.join(REPO, "results", "paper", "kaggle_oral")
WORK = os.path.join(REPO, "data", "external", "kaggle_oral_splits")
RES = os.path.join(AUDIT, "leak")
MODELS = os.path.join(REPO, "models", "paper_kaggle_oral")
RATIOS = (0.70, 0.15, 0.15)


class UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def local_path(rel):
    """The file as stored on this machine: Windows drops trailing spaces in folder names ("Tooth Discoloration ")."""
    if os.path.exists(os.path.join(ROOT, rel)):
        return rel
    alt = "/".join(part.rstrip() for part in rel.split("/"))
    return alt if os.path.exists(os.path.join(ROOT, alt)) else rel


def load():
    with open(os.path.join(AUDIT, "groups.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    uf = UF()
    for r in rows:
        uf.find(r["group"])
    with open(os.path.join(AUDIT, "cross_class_pairs.csv"), newline="", encoding="utf-8") as f:
        cross = list(csv.DictReader(f))
    gid = {r["file"]: r["group"] for r in rows}
    cross_files = set()
    for c in cross:
        a, b = c["file_a"].replace("\\", "/"), c["file_b"].replace("\\", "/")
        cross_files |= {a, b}
        if a in gid and b in gid:
            uf.union(gid[a], gid[b])
    for r in rows:
        r["copy_group"] = r["group"]                     # same-class copy group (audit)
        r["split_group"] = uf.find(r["group"])           # joined across labels
        r["has_cross_copy"] = r["file"] in cross_files
        r["local"] = local_path(r["file"])
    missing = sum(not os.path.exists(os.path.join(ROOT, r["local"])) for r in rows)
    if missing and os.path.isdir(ROOT):
        print(f"[kaggle-leak] WARNING: {missing} image files not found under {ROOT}")
    return rows


def assign_random(rows, seed):
    rng = random.Random(seed)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["class"]].append(i)
    split = [None] * len(rows)
    for c in sorted(by):
        idx = by[c][:]
        rng.shuffle(idx)
        a, b = round(RATIOS[0] * len(idx)), round((RATIOS[0] + RATIOS[1]) * len(idx))
        for k, i in enumerate(idx):
            split[i] = "train" if k < a else "val" if k < b else "test"
    return split


def assign_group(rows, seed):
    """Whole split groups, stratified by each group's majority class; fills each class to 70/15/15 of its images."""
    rng = random.Random(seed)
    members = defaultdict(list)
    for i, r in enumerate(rows):
        members[r["split_group"]].append(i)
    by_class = defaultdict(list)
    for g, idx in members.items():
        by_class[Counter(rows[i]["class"] for i in idx).most_common(1)[0][0]].append(g)
    split = [None] * len(rows)
    for c in sorted(by_class):
        gs = sorted(by_class[c])
        rng.shuffle(gs)
        total = sum(len(members[g]) for g in gs)
        done = 0
        for g in gs:
            frac = done / total
            s = "train" if frac < RATIOS[0] else "val" if frac < RATIOS[0] + RATIOS[1] else "test"
            for i in members[g]:
                split[i] = s
            done += len(members[g])
    return split


def write_split(rows, split, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "class", "group", "split", "source"])
        for r, s in zip(rows, split):
            w.writerow([r["local"], r["class"], r["split_group"], s, r["file"]])


def leak_stats(rows, split):
    train_copy = {r["copy_group"] for r, s in zip(rows, split) if s == "train"}
    train_split = {r["split_group"] for r, s in zip(rows, split) if s == "train"}
    test = [r for r, s in zip(rows, split) if s == "test"]
    return {"n_train": sum(s == "train" for s in split), "n_val": sum(s == "val" for s in split), "n_test": len(test),
            "test_with_copy_in_train": sum(r["copy_group"] in train_copy for r in test),
            "test_with_any_copy_in_train": sum(r["split_group"] in train_split for r in test),
            "test_with_cross_label_copy": sum(r["has_cross_copy"] for r in test)}


def score(model_dir, rows, split):
    with open(os.path.join(model_dir, "test_predictions.csv"), newline="", encoding="utf-8") as f:
        pred = {r["path"].replace("\\", "/"): r["true"] == r["pred"] for r in csv.DictReader(f)}
    train_copy = {r["copy_group"] for r, s in zip(rows, split) if s == "train"}
    sets = defaultdict(list)
    for r, s in zip(rows, split):
        if s != "test":
            continue
        ok = pred.get(r["local"])
        if ok is None:
            continue
        sets["all"].append(ok)
        sets["copy_in_train" if r["copy_group"] in train_copy else "no_copy_in_train"].append(ok)
        if r["has_cross_copy"]:
            sets["cross_label_copy"].append(ok)
    return {f"acc_{k}": (sum(v) / len(v) if v else None) for k, v in sets.items()} | \
           {f"n_{k}": len(v) for k, v in sets.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--protocols", default="random,group")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--download", action="store_true", help="Fetch the dataset with kagglehub and stop")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--gpu-mem-fraction", type=float, default=float(os.environ.get("GPU_MEM_FRACTION") or 0))
    ap.add_argument("--train-args", default="", help="Extra options for train_classifier.py")
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--results", default=RES)
    args = ap.parse_args()

    if args.download:
        os.environ["KAGGLEHUB_CACHE"] = CACHE
        import kagglehub
        print("downloaded to", kagglehub.dataset_download("salmansajid05/oral-diseases"))
        return
    if not os.path.isdir(ROOT) and not args.summary_only:
        sys.exit(f"dataset not found at {ROOT}: run  python scripts/kaggle_oral_leak.py --download  first")

    rows = load()
    print(f"[kaggle-leak] {len(rows)} images, {len({r['copy_group'] for r in rows})} copy groups, "
          f"{len({r['split_group'] for r in rows})} groups after joining copies across labels, "
          f"{sum(r['has_cross_copy'] for r in rows)} images with a copy under another label")
    runs, failed = [], []
    for p in args.protocols.split(","):
        for s in [int(x) for x in args.seeds.split(",")]:
            name = f"{p}_s{s}"
            split = assign_random(rows, s) if p == "random" else assign_group(rows, s)
            csv_path = os.path.join(WORK, name + ".csv")
            write_split(rows, split, csv_path)
            st = leak_stats(rows, split)
            print(f"[kaggle-leak] {name}: train {st['n_train']}, val {st['n_val']}, test {st['n_test']}; test images "
                  f"with a copy in training {st['test_with_copy_in_train']} "
                  f"({100 * st['test_with_copy_in_train'] / st['n_test']:.1f}%), with a copy under another label "
                  f"{st['test_with_cross_label_copy']}")
            if args.dry_run:
                continue
            out = os.path.join(args.models, name)
            done = os.path.exists(os.path.join(out, "test_predictions.csv")) and \
                os.path.exists(os.path.join(out, "metrics.json"))
            if not done and not args.summary_only:
                cmd = [sys.executable, os.path.join(REPO, "src", "mouth", "train_classifier.py"), "--data", ROOT,
                       "--split", csv_path, "--out", out, "--arch", "dinov2_base", "--img", "224",
                       "--epochs", str(args.epochs), "--seed", str(s), "--lr", "3e-4", "--backbone-lr-mult", "0.1",
                       "--grad-checkpoint", "--resume",
                       "--note", f"paper option 1: Kaggle Oral Diseases, {p} split, seed {s}"]
                if args.gpu_mem_fraction:
                    cmd += ["--gpu-mem-fraction", str(args.gpu_mem_fraction)]
                cmd += shlex.split(args.train_args, posix=(os.name != "nt"))
                print(f"\n[kaggle-leak] training {name}", flush=True)
                if subprocess.run(cmd).returncode != 0:
                    failed.append(name)
                    print(f"[kaggle-leak] {name} FAILED: skipped (rerun to retry)")
                    continue
                done = True
            if not done:
                continue
            res = os.path.join(args.results, "runs", name)
            os.makedirs(res, exist_ok=True)
            for fn in ("metrics.json", "test_report.txt", "test_predictions.csv", "history.csv"):
                if os.path.exists(os.path.join(out, fn)):
                    shutil.copy2(os.path.join(out, fn), os.path.join(res, fn))
            shutil.copy2(csv_path, os.path.join(res, "split.csv"))
            with open(os.path.join(out, "metrics.json")) as f:
                m = json.load(f)
            runs.append({"name": name, "protocol": p, "seed": s, **st, **score(out, rows, split),
                         "test_macro_f1": m.get("test_macro_f1"), "best_epoch": m.get("best_epoch"),
                         "train_minutes": m.get("train_minutes")})
    if args.dry_run or not runs:
        return

    def cell(vals):
        v = [x for x in vals if x is not None]
        return "-" if not v else f"{100 * statistics.mean(v):.1f}% ({100 * min(v):.1f}-{100 * max(v):.1f})"

    lines = ["# Kaggle \"Oral Diseases\": random split against copy-group split", "",
             "DINOv2-base, MOD sweep recipe, 6 classes, labels as released, 70/15/15 stratified by class. Cells: mean "
             "over seeds (min-max).", "",
             "| Split | Test images | With a copy in training | Accuracy | Macro F1 | Accuracy, test images with a copy "
             "in training | Accuracy, without | Accuracy, images with a copy under another label | n |",
             "|---|---|---|---|---|---|---|---|---|"]
    acc = {}
    for p in args.protocols.split(","):
        rs = [r for r in runs if r["protocol"] == p]
        if not rs:
            continue
        acc[p] = statistics.mean(r["acc_all"] for r in rs)
        lines.append(f"| {p} | {rs[0]['n_test']} | {statistics.mean(r['test_with_copy_in_train'] / r['n_test'] for r in rs):.1%} | "
                     f"{cell([r['acc_all'] for r in rs])} | "
                     f"{statistics.mean(r['test_macro_f1'] for r in rs if r['test_macro_f1'] is not None):.3f} | "
                     f"{cell([r.get('acc_copy_in_train') for r in rs])} | {cell([r.get('acc_no_copy_in_train') for r in rs])} | "
                     f"{cell([r.get('acc_cross_label_copy') for r in rs])} | {len(rs)} |")
    if "random" in acc and "group" in acc:
        gaps = [r1["acc_all"] - r2["acc_all"] for r1 in runs if r1["protocol"] == "random"
                for r2 in runs if r2["protocol"] == "group" and r2["seed"] == r1["seed"]]
        lines += ["", f"Gap (random minus group, same seed): {', '.join(f'{100 * g:+.1f}' for g in gaps)} points "
                      f"(mean {100 * statistics.mean(gaps):+.1f})."]
    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.results, "leak.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.results, "leak.json"), "w") as f:
        json.dump({"runs": runs}, f, indent=1)
    print("\n".join(lines))
    if failed:
        print(f"\n[kaggle-leak] {len(failed)} run(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
