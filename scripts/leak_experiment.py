"""
leak_experiment.py - Paper experiment: how much of the published 97-99% on MOD is leakage?

Three parts, all on the MOD photos already in data/mouth/mod (no new data needed):

  1. AUDIT. How many images of the shipped Testing folder have a copy (same file, or a flipped / rotated /
     near-identical version) in the Training or Validation folder? Same for any extra folder given with
     --audit-extra (e.g. the augmented MOD release, if you have it).

  2. SAME MODEL, FOUR SPLITS. One network and one training recipe, trained once per split:
       honest      our leakage-free group split v1 (copies of a photo never cross splits)
       shipped     the Kaggle Training / Validation / Testing folders as they are
       aug_group   "augmented MOD": every photo + N flipped / rotated / sheared / zoomed copies (about the
                   5,100 images the published papers used), split by GROUP (a photo and its copies stay together)
       aug_random  the SAME augmented images, split at random (copies of one photo land in train AND test),
                   which is what the published papers did
     aug_group vs aug_random use identical images and settings: the only difference is the split, so the
     gap between them is the inflation caused by the split alone.

     With --released DIR (default data/mouth/mod_released, skipped if missing), two more runs on the dataset
     authors' own augmented release (scripts/released_mod.py traces every released image to its original photo):
       rel_shipped the release's Training / Validation / Testing folders, as the published papers used them
       rel_v1      the same released files, each sent to the split of its original photo in our split v1

  3. 7 AND 6 CLASSES. Published MOD papers report 7 classes; our models merge MC + OC into "cancer".
     Every split is run with both.

For each run it also splits the test accuracy into test images that have a copy in training vs the rest.

Outputs
  data/mouth/leak_experiment/       augmented copies + one split CSV per protocol (images stay local)
  models/paper_leak/<protocol>_<n>cls/   the trained models (NOT picked for the live demo)
  results/paper/leak/               audit.txt, leak_table.md, leak.json + each run's metrics/test report
                                    (small text files: commit them)

Usage (repo root; run_mouth.bat calls it):
  python scripts\\leak_experiment.py
  python scripts\\leak_experiment.py --audit-only
  python scripts\\leak_experiment.py --audit-extra "D:\\MOD augmented"      # also audit another MOD copy
  smoke test:  --arch mobilenet_v3_large --train-args "--epochs 1 --no-pretrained --workers 0"
"""

import argparse
import csv
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_group_split as mgs  # noqa: E402

PROTOCOLS = ["honest", "shipped", "aug_group", "aug_random", "rel_shipped", "rel_v1"]
PROTOCOL_TEXT = {
    "honest": "Group split v1 (ours, leakage-free)",
    "shipped": "Kaggle folders as shipped",
    "aug_group": "Augmented MOD, group split",
    "aug_random": "Augmented MOD, random split (as published)",
    "rel_shipped": "Released augmented MOD, its own folders (as published)",
    "rel_v1": "Released augmented MOD, regrouped by our split v1",
    "rel_v1c": "Released augmented MOD, regrouped by split v1c (copies corrected)",
    "honest_v1c": "Group split v1c (verified copies kept together)",
}
THRESHOLD, CROP = 6, 0.8   # the same near-duplicate settings as split v1 (run_mouth.bat step 3)


# ------------------------------------------------------------------ groups (which images are copies of each other)

def split_of_folder(rel):
    top = rel.replace("\\", "/").split("/")[0].lower()
    if "test" in top:
        return "test"
    if "val" in top:
        return "val"
    if "train" in top:
        return "train"
    return "?"


def copy_groups(root):
    """Hash every image under root (flip/rotation-invariant) and link exact and near-duplicates.
    Returns (items, group_of_path, pairs) with pairs = [(i, j, kind)]."""
    items = mgs.load_images(root, invariant=True, crop=CROP)
    uf = mgs.UnionFind(len(items))
    pairs = []
    by_md5 = defaultdict(list)
    for i, it in enumerate(items):
        by_md5[it["md5"]].append(i)
    for idx in by_md5.values():
        for j in idx[1:]:
            uf.union(idx[0], j)
            pairs.append((idx[0], j, "same file"))
    if len(items) > 1:
        h = np.array([it["hashes"] for it in items], dtype=np.uint64)
        for a, b, d in mgs.near_duplicate_pairs(h, THRESHOLD):
            if items[a]["md5"] != items[b]["md5"]:
                uf.union(a, b)
                pairs.append((a, b, "flipped/rotated/near copy"))
    return items, {it["path"]: uf.find(i) for i, it in enumerate(items)}, pairs


# ------------------------------------------------------------------ 1. audit

def audit(root, title):
    """Leak audit of a folder that has Training / Validation / Testing subfolders."""
    items, group, pairs = copy_groups(root)
    for it in items:
        it["split"] = split_of_folder(it["path"])
    keep = [i for i, it in enumerate(items) if it["split"] != "?"]   # e.g. split_v1/cross_class_pairs.png
    new_index = {old: new for new, old in enumerate(keep)}
    items = [items[i] for i in keep]
    pairs = [(new_index[a], new_index[b], k) for a, b, k in pairs if a in new_index and b in new_index]
    n_split = Counter(it["split"] for it in items)
    members = defaultdict(list)
    for i, it in enumerate(items):
        members[group[it["path"]]].append(i)

    def leaked(split, into):
        out = {}
        for i, it in enumerate(items):
            if it["split"] != split:
                continue
            others = [j for j in members[group[it["path"]]] if j != i and items[j]["split"] in into]
            if others:
                same = any(items[j]["md5"] == it["md5"] for j in others)
                out[i] = ("same file" if same else "flipped/rotated/near copy", others)
        return out

    lt = leaked("test", ("train", "val"))
    lv = leaked("val", ("train",))
    classes = sorted({it["class"] for it in items})
    L = [title, "=" * 78, f"Folder: {root}",
         f"Images: {len(items)}  (" + ", ".join(f"{s} {n_split[s]}" for s in ("train", "val", "test", "?") if n_split[s]) + ")",
         f"Copies detected with a flip/rotation-invariant dHash (distance <= {THRESHOLD}, central {CROP:.0%}) + identical files.",
         ""]
    if not n_split["test"]:
        L.append("No Testing folder found: nothing to audit.")
        return "\n".join(L), {"images": len(items)}, []
    nt = n_split["test"]
    kinds = Counter(k for k, _ in lt.values())
    L += [f"Test images with a copy in Training/Validation: {len(lt)} of {nt} ({100 * len(lt) / nt:.1f}%)",
          f"  identical file: {kinds['same file']}   flipped/rotated/near copy: {kinds['flipped/rotated/near copy']}"]
    if n_split["val"]:
        L.append(f"Validation images with a copy in Training: {len(lv)} of {n_split['val']} "
                 f"({100 * len(lv) / n_split['val']:.1f}%)")
    L += ["", f"{'class':<10}{'test':>6}{'leaked':>8}{'%':>7}"]
    per_class = {}
    for c in classes:
        n = sum(1 for it in items if it["split"] == "test" and it["class"] == c)
        k = sum(1 for i in lt if items[i]["class"] == c)
        per_class[c] = {"test": n, "leaked": k}
        L.append(f"{c:<10}{n:>6}{k:>8}{(100 * k / n if n else 0):>6.0f}%")
    cross = [(a, b) for a, b, _ in pairs if items[a]["class"] != items[b]["class"]]
    L += ["", f"Copies with DIFFERENT labels (label noise): {len(cross)}"]
    L += [f"  [{items[a]['class']}] {items[a]['path']}  ~  [{items[b]['class']}] {items[b]['path']}" for a, b in cross[:20]]
    L += ["", "Leaked test images (first 40):"]
    for i, (kind, others) in list(lt.items())[:40]:
        L.append(f"  {items[i]['path']}  ->  {items[others[0]]['path']}  ({kind})")
    summary = {"images": len(items), "per_split": dict(n_split), "test": nt, "test_leaked": len(lt),
               "test_leaked_identical": kinds["same file"], "test_leaked_near": kinds["flipped/rotated/near copy"],
               "val": n_split["val"], "val_leaked": len(lv), "per_class": per_class, "label_conflicts": len(cross)}
    examples = [(items[i], items[others[0]], kind) for i, (kind, others) in list(lt.items())[:12]]
    return "\n".join(L), summary, examples


def save_examples(root, examples, path, pairs_per_row=3, width_in=7.48):
    """Figure 1: each leaked test image beside its training copy, `pairs_per_row` pairs per row.
    Width 7.48 in = 190 mm (Elsevier full page width); 300 dpi (Elsevier minimum for photographs)."""
    if not examples:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = -(-len(examples) // pairs_per_row)
    cell = width_in / (2 * pairs_per_row)
    fig, axes = plt.subplots(rows, 2 * pairs_per_row, figsize=(width_in, rows * cell * 1.22), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    short = lambda p: "/".join(p.replace("\\", "/").split("/")[-2:])[:-4]  # noqa: E731  e.g. CaS/_404
    for k, (t, s, kind) in enumerate(examples):
        r, c0 = divmod(k, pairs_per_row)
        for j, it in enumerate((t, s)):
            ax = axes[r][2 * c0 + j]
            with Image.open(os.path.join(root, it["path"])) as im:
                ax.imshow(ImageOps.exif_transpose(im).convert("RGB").resize((448, 448)))
            label = ("Test " if j == 0 else "Train ") + short(it["path"])
            if j == 1:
                label += "\n(" + ("same file" if kind == "same file" else "flipped / near copy") + ")"
            ax.set_title(label, fontsize=6, pad=2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.955, bottom=0.005, wspace=0.04, hspace=0.32)
    fig.savefig(path, dpi=300)        # Elsevier: at least 300 dpi for photographs (was 110)
    fig.savefig(os.path.splitext(path)[0] + ".pdf", dpi=300)
    fig.savefig(os.path.splitext(path)[0] + ".tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


# ------------------------------------------------------------------ 2. splits

def augment(im, k):
    """k-th augmented copy, in the style of the MOD release (flips, rotations, shear, zoom)."""
    w, h = im.size
    T, BIC = Image.Transpose, Image.Resampling.BICUBIC
    ops = [lambda x: ImageOps.mirror(x), lambda x: ImageOps.flip(x),
           lambda x: x.transpose(T.ROTATE_90), lambda x: x.transpose(T.ROTATE_180),
           lambda x: x.transpose(T.ROTATE_270),
           lambda x: x.rotate(20, resample=BIC), lambda x: x.rotate(-20, resample=BIC),
           lambda x: x.transform((w, h), Image.Transform.AFFINE, (1, 0.2, -0.1 * h, 0, 1, 0), resample=BIC),
           lambda x: x.crop((int(0.08 * w), int(0.08 * h), int(0.92 * w), int(0.92 * h))).resize((w, h), BIC)]
    if k < len(ops):
        return ops[k](im)
    rng = random.Random(k)   # more copies than fixed ops: random rotation + flip
    x = im.rotate(rng.uniform(-30, 30), resample=BIC)
    return ImageOps.mirror(x) if rng.random() < 0.5 else x


def rel_or_abs(path, root):
    try:
        return os.path.relpath(path, root)
    except ValueError:   # other drive on Windows
        return os.path.abspath(path)


def stratified_random(rows, seed, ratios=(0.70, 0.15, 0.15)):
    by = defaultdict(list)
    for r in rows:
        by[r["class"]].append(r)
    rng = random.Random(seed)
    for c in sorted(by):
        rs = by[c]
        rng.shuffle(rs)
        n_tr, n_va = round(ratios[0] * len(rs)), round(ratios[1] * len(rs))
        for i, r in enumerate(rs):
            r["split"] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "group", "split", "source"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})


def prepare_splits(root, split_v1, work, copies, seed, group):
    """Writes <work>/<protocol>.csv for every protocol; returns {protocol: csv path}."""
    os.makedirs(work, exist_ok=True)
    with open(split_v1, newline="", encoding="utf-8") as f:
        v1 = list(csv.DictReader(f))
    for r in v1:
        r["path"] = r["path"].replace("\\", os.sep).replace("/", os.sep)
    out = {}

    # honest: split v1 as it is
    out["honest"] = os.path.join(work, "honest.csv")
    write_csv(out["honest"], [dict(r, source=r["path"]) for r in v1])

    # shipped: the Kaggle folders as they are (every file, no grouping)
    shipped = []
    for p in sorted(group):
        s = split_of_folder(p)
        if s in ("train", "val", "test"):
            shipped.append({"path": p, "class": os.path.basename(os.path.dirname(os.path.join(root, p))),
                            "group": p, "split": s, "source": p})
    out["shipped"] = os.path.join(work, "shipped.csv")
    write_csv(out["shipped"], shipped)

    # augmented MOD: every v1 photo + `copies` augmented versions
    aug_dir = os.path.join(work, f"aug_x{copies}")
    pool, made = [], 0
    for r in v1:
        pool.append({"path": r["path"], "class": r["class"], "source": r["path"], "v1_split": r["split"],
                     "v1_group": r["group"]})
        stem = r["path"].replace(os.sep, "_").rsplit(".", 1)[0]
        for k in range(copies):
            dst = os.path.join(aug_dir, r["class"], f"{stem}__a{k}.jpg")
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with Image.open(os.path.join(root, r["path"])) as im:
                    augment(ImageOps.exif_transpose(im).convert("RGB"), k).save(dst, quality=95)
                made += 1
            pool.append({"path": rel_or_abs(dst, root), "class": r["class"], "source": r["path"],
                         "v1_split": r["split"], "v1_group": r["group"]})
    print(f"  augmented MOD: {len(v1)} photos x {copies + 1} = {len(pool)} images ({made} new copies written)")

    ag = [dict(r, group=f"v1g{r['v1_group']}", split=r["v1_split"]) for r in pool]
    out["aug_group"] = os.path.join(work, "aug_group.csv")
    write_csv(out["aug_group"], ag)

    ar = [dict(r, group=r["path"]) for r in pool]   # every image its own group = random split
    stratified_random(ar, seed)
    out["aug_random"] = os.path.join(work, "aug_random.csv")
    write_csv(out["aug_random"], ar)
    return out


# ------------------------------------------------------------------ 3. runs + table

def key(root, p):
    return os.path.normcase(os.path.normpath(os.path.join(root, p.replace("\\", os.sep).replace("/", os.sep))))


def leak_breakdown(root, split_csv, model_dir, group):
    """Accuracy on test images that have a copy in TRAINING vs the rest."""
    pred_csv = os.path.join(model_dir, "test_predictions.csv")
    if not os.path.exists(pred_csv):
        return None
    with open(split_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gk = lambda r: group.get(r["source"].replace("\\", os.sep).replace("/", os.sep), r.get("group") or r["source"])  # noqa: E731
    train_groups = {gk(r) for r in rows if r["split"] == "train"}
    leaked = {key(root, r["path"]): gk(r) in train_groups for r in rows if r["split"] == "test"}
    hit = {True: [0, 0], False: [0, 0]}
    with open(pred_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lk = leaked.get(key(root, r["path"]))
            if lk is None:
                continue
            hit[lk][0] += r["true"] == r["pred"]
            hit[lk][1] += 1
    acc = lambda h: round(h[0] / h[1], 4) if h[1] else None  # noqa: E731
    return {"test_with_copy_in_train": hit[True][1], "acc_with_copy": acc(hit[True]),
            "test_without_copy": hit[False][1], "acc_without_copy": acc(hit[False])}


def photo_group_ci(root, split_csv, model_dir, group, boot=2000, seed=0):
    """95% intervals of test accuracy / macro F1, resampling whole PHOTOS: each test image is assigned the
    near-duplicate group of its original photo, and the bootstrap draws groups with replacement. In augmented MOD
    one photo appears as up to 10 test images, and an image bootstrap would treat them as independent (too narrow).
    Also writes <model_dir>/test_groups.csv (path, group) for scripts/paper_stats.py."""
    pred_csv = os.path.join(model_dir, "test_predictions.csv")
    if not os.path.exists(pred_csv):
        return {}
    with open(split_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gk = lambda r: group.get(r["source"].replace("\\", os.sep).replace("/", os.sep), r.get("group") or r["source"])  # noqa: E731
    gof = {key(root, r["path"]): str(gk(r)) for r in rows if r["split"] == "test"}
    with open(pred_csv, newline="", encoding="utf-8") as f:
        preds = list(csv.DictReader(f))
    classes = sorted({r["true"] for r in preds} | {r["pred"] for r in preds})
    c2i = {c: i for i, c in enumerate(classes)}
    y = np.array([c2i[r["true"]] for r in preds])
    pr = np.array([c2i[r["pred"]] for r in preds])
    gnames = [gof.get(key(root, r["path"]), r["path"]) for r in preds]
    with open(os.path.join(model_dir, "test_groups.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "group"])
        w.writerows(zip([r["path"] for r in preds], gnames))
    ids = {}
    g = np.array([ids.setdefault(n, len(ids)) for n in gnames])
    members = [np.flatnonzero(g == i) for i in range(len(ids))]
    n = len(classes)

    def f1(yy, pp):
        cm = np.bincount(yy * n + pp, minlength=n * n).reshape(n, n)
        tp = np.diag(cm).astype(float)
        prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
        return float((2 * prec * rec / np.maximum(prec + rec, 1e-9)).mean())

    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(boot):
        i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        accs.append(float(np.mean(y[i] == pr[i])))
        f1s.append(f1(y[i], pr[i]))
    q = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]  # noqa: E731
    return {"test_photo_groups": len(ids), "test_accuracy_ci95": q(accs), "test_macro_f1_ci95": q(f1s),
            "ci_method": "bootstrap over photo groups"}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def ci(c):
    if not c:
        return ""
    d = 1 if c[1] > 0.995 else 0          # 99.6-100.0 instead of "100-100"
    return f" ({100 * c[0]:.{d}f}-{100 * c[1]:.{d}f})"


def f1_cell(f1, c):
    if f1 is None:
        return "-"
    return f"{f1:.3f}" + ("" if not c else f" ({c[0]:.2f}-{c[1]:.2f})")


def main():
    ap = argparse.ArgumentParser(description="MOD leakage audit + same model on four splits (paper experiment)")
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"))
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--work", default=os.path.join("data", "mouth", "leak_experiment"))
    ap.add_argument("--models", default=os.path.join("models", "paper_leak"))
    ap.add_argument("--results", default=os.path.join("results", "paper", "leak"))
    ap.add_argument("--copies", type=int, default=9, help="Augmented copies per photo (9 -> ~5,000 images, like MOD)")
    ap.add_argument("--protocols", default=",".join(PROTOCOLS))
    ap.add_argument("--classes", default="7,6", help="7 = original classes, 6 = MC+OC merged into cancer")
    ap.add_argument("--arch", default="dinov2_base")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--train-args", default="", help="Extra options for train_classifier.py")
    ap.add_argument("--audit-extra", action="append", default=[], help="Also audit this MOD copy (can repeat)")
    ap.add_argument("--released", default=os.path.join("data", "mouth", "mod_released"),
                    help="Folder with the augmented MOD release (Training / Validation / Testing). Skipped if missing")
    ap.add_argument("--embed", default="dinov2_small", choices=["dinov2_small", "random_cnn", "none"],
                    help="Image embedding used to trace released images to their original photo (random_cnn: tests only)")
    ap.add_argument("--no-names", action="store_true",
                    help="Do not group released images by their Keras file name (a_101_0_1635.jpg -> a_101)")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = os.path.abspath(args.data)
    if not os.path.isdir(root):
        sys.exit(f"Dataset folder not found: {root}")
    if not os.path.exists(args.split):
        sys.exit(f"{args.split} not found: make the leakage-free split first (run_mouth.bat step 3)")
    os.makedirs(args.results, exist_ok=True)

    # ---- 1. audit
    print("\n[1] Leak audit of the shipped MOD folders...")
    text, audit_sum, examples = audit(root, "LEAK AUDIT: MOD as shipped (Training / Validation / Testing folders)")
    save_examples(root, examples, os.path.join(args.results, "audit_examples.png"))
    texts, audits = [text], {"shipped": audit_sum}
    for extra in args.audit_extra:
        if not os.path.isdir(extra):
            sys.exit(f"--audit-extra folder not found: {extra}")
        t, s, ex = audit(os.path.abspath(extra), f"LEAK AUDIT: {extra}")
        save_examples(os.path.abspath(extra), ex,
                      os.path.join(args.results, f"audit_examples_{os.path.basename(os.path.normpath(extra))}.png"))
        texts.append(t)
        audits[extra] = s
    rel_csvs = {}
    if args.released and os.path.isdir(args.released):
        print(f"\n[1b] Tracing the augmented MOD release in {args.released} back to the original photos "
              "(own process, so the GPU is free for training)...")
        os.makedirs(args.work, exist_ok=True)
        cmd = [sys.executable, os.path.join(HERE, "released_mod.py"), "--data", root, "--split", args.split,
               "--released", args.released, "--work", args.work, "--embed", args.embed, "--seed", str(args.seed)]
        subprocess.run(cmd + (["--no-names"] if args.no_names else []), check=True)
        with open(os.path.join(args.work, "released_audit.txt"), encoding="utf-8") as f:
            texts.append(f.read().rstrip())
        with open(os.path.join(args.work, "released_audit.json")) as f:
            audits["released"] = json.load(f)
        rel_csvs = {p: os.path.join(args.work, f"{p}.csv") for p in ("rel_shipped", "rel_v1")}
        shutil.copy2(os.path.join(args.work, "released_match.csv"), os.path.join(args.results, "released_match.csv"))
    else:
        print(f"\n[1b] No augmented MOD release in {args.released}: skipping the rel_* runs (see README)")
    with open(os.path.join(args.results, "audit.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(texts) + "\n")
    print("\n\n".join(texts))
    if args.audit_only:
        with open(os.path.join(args.results, "leak.json"), "w") as f:
            json.dump({"audit": audits}, f, indent=2)
        return

    # ---- 2. splits
    print("\n[2] Writing the four splits...")
    _, group, _ = copy_groups(root)
    csvs = prepare_splits(root, args.split, args.work, args.copies, args.seed, group)
    csvs.update(rel_csvs)

    # ---- 3. runs
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    bad = set(protocols) - set(PROTOCOLS)
    if bad:
        sys.exit(f"unknown --protocols {sorted(bad)}; choose from {PROTOCOLS}")
    n_classes = [int(c) for c in args.classes.split(",") if c.strip()]
    runs = []
    for nc in n_classes:
        for p in protocols:
            if p not in csvs:          # rel_* without the release
                continue
            name = f"{p}_{nc}cls"
            out = os.path.join(args.models, name)
            runs.append((p, nc, name, out))
            if os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "test_predictions.csv")):
                print(f"\n[3] {name}: already trained, skipping")
                continue
            print(f"\n[3] Training {name}: {PROTOCOL_TEXT[p]}, {nc} classes...")
            cmd = [sys.executable, os.path.join(REPO, "src", "mouth", "train_classifier.py"), "--data", root,
                   "--split", csvs[p], "--out", out, "--arch", args.arch, "--epochs", str(args.epochs),
                   "--note", f"paper leak experiment: {PROTOCOL_TEXT[p]}, {nc} classes"]
            if args.arch.startswith("dinov2"):
                cmd += ["--lr", "3e-4", "--backbone-lr-mult", "0.1"]
            if nc == 6:
                cmd += ["--merge", "MC,OC=cancer"]
            cmd += shlex.split(args.train_args, posix=(os.name != "nt"))
            subprocess.run(cmd, check=True)

    # ---- table
    results = []
    for p, nc, name, out in runs:
        mp = os.path.join(out, "metrics.json")
        if not os.path.exists(mp):
            continue
        with open(mp) as f:
            m = json.load(f)
        lb = leak_breakdown(root, csvs[p], out, group) or {}
        lb.update(photo_group_ci(root, csvs[p], out, group))   # replaces the image-bootstrap intervals
        res = {"protocol": p, "classes": nc, "name": name, "n_train": m["n_train"], "n_val": m["n_val"],
               "n_test": m["n_test"], "test_accuracy": m.get("test_accuracy"), "test_macro_f1": m.get("test_macro_f1"),
               "test_accuracy_ci95": m.get("test_accuracy_ci95"), "test_macro_f1_ci95": m.get("test_macro_f1_ci95"),
               "best_epoch": m.get("best_epoch"), "train_minutes": m.get("train_minutes"),
               "test_photo_groups": m["n_test"], **lb}
        results.append(res)
        dst = os.path.join(args.results, "runs", name)
        os.makedirs(dst, exist_ok=True)
        for fn in ("metrics.json", "test_report.txt", "test_predictions.csv", "test_groups.csv", "history.csv"):
            if os.path.exists(os.path.join(out, fn)):
                shutil.copy2(os.path.join(out, fn), os.path.join(dst, fn))

    arch = args.arch
    L = ["# Leak experiment: same model, four ways of splitting MOD", "",
         f"Model: {arch}, one network, same recipe for every row ({args.epochs} epochs max, early stop on val macro F1).",
         f"Augmented MOD = every photo + {args.copies} flipped / rotated / sheared / zoomed copies.",
         "95% intervals: bootstrap over test PHOTOS (an original photo and its augmented / near-identical copies are "
         "drawn together), so the 740-752 augmented test images count as the ~74-501 photos they come from.",
         "\"Copy in training\" = the test image, or a flipped/rotated/near-identical version of it, is in the training set.",
         "", "## Audit of the shipped folders", ""]
    a = audits["shipped"]
    if a.get("test"):
        L.append(f"{a['test_leaked']} of {a['test']} shipped test images ({100 * a['test_leaked'] / a['test']:.0f}%) have a copy "
                 f"in Training/Validation ({a['test_leaked_identical']} identical files, {a['test_leaked_near']} "
                 f"flipped/rotated/near copies). Details: `audit.txt`.")
    for extra, s in audits.items():
        if extra == "released" and s.get("test"):
            mm = s["match_methods"]
            L.append(f"\nAugmented MOD release ({s['images']} images): {s['test_leaked']} of {s['test']} test images "
                     f"({100 * s['test_leaked'] / s['test']:.0f}%) belong to an original photo that also has images in "
                     f"Training/Validation; the {s['test']} test images come from {s['test_photos']} photos. Grouping: "
                     f"{mm.get('same file', 0) + mm.get('hash', 0)} images matched to our originals by hash, "
                     f"{mm.get('embedding', 0)} by image similarity, {mm.get('unmatched', 0)} unmatched"
                     + (f"; file-name groups agree with the hash in {s['name_check'][0]} of {s['name_check'][1]} checks."
                        if s.get("names") else "."))
        elif extra != "shipped" and s.get("test"):
            L.append(f"`{extra}`: {s['test_leaked']} of {s['test']} test images ({100 * s['test_leaked'] / s['test']:.0f}%) leaked.")
    L += ["", "## Results", "",
          "| Split | Classes | Train / val / test | Test photos | Test accuracy (95% CI) | Test macro F1 (95% CI) | "
          "Test images with a copy in training | Accuracy on those | Accuracy on the rest |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        n_cp = r.get("test_with_copy_in_train")
        copies_cell = "-" if n_cp is None else f"{n_cp} of {r['n_test']}"
        L.append(f"| {PROTOCOL_TEXT[r['protocol']]} | {r['classes']} | {r['n_train']} / {r['n_val']} / {r['n_test']} | {r['test_photo_groups']} | "
                 f"{pct(r['test_accuracy'])}{ci(r['test_accuracy_ci95'])} | "
                 f"{f1_cell(r['test_macro_f1'], r['test_macro_f1_ci95'])} | "
                 f"{copies_cell} | "
                 f"{pct(r.get('acc_with_copy'))} | {pct(r.get('acc_without_copy'))} |")
    L += ["", "## Inflation caused by the split", ""]
    get = {(r["protocol"], r["classes"]): r for r in results}
    for nc in n_classes:
        for leaky, clean, what in (("rel_shipped", "rel_v1", "released augmented MOD, its folders vs regrouped by photo"),
                                   ("aug_random", "aug_group", "same augmented images, random vs group split"),
                                   ("shipped", "honest", "shipped folders vs our group split")):
            if (leaky, nc) in get and (clean, nc) in get:
                lk, cl = get[(leaky, nc)], get[(clean, nc)]
                if lk["test_accuracy"] is not None and cl["test_accuracy"] is not None:
                    L.append(f"- {nc} classes, {what}: accuracy {pct(lk['test_accuracy'])} vs {pct(cl['test_accuracy'])} "
                             f"(**{100 * (lk['test_accuracy'] - cl['test_accuracy']):+.1f} points**), macro F1 "
                             f"{lk['test_macro_f1']} vs {cl['test_macro_f1']}")
    table = "\n".join(L) + "\n"
    with open(os.path.join(args.results, "leak_table.md"), "w", encoding="utf-8") as f:
        f.write(table)
    with open(os.path.join(args.results, "leak.json"), "w") as f:
        json.dump({"audit": audits, "runs": results, "arch": arch, "copies": args.copies, "epochs": args.epochs}, f, indent=2)
    print("\n" + table)
    print(f"Saved to {args.results} (commit it: git add results\\paper)")


if __name__ == "__main__":
    main()
