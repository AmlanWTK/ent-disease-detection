"""
prepare_bleeding_data.py - Build a YOLO dataset for the bleeding detector.

Sources:
  * WCEBleedGen (capsule endoscopy, 1,309 bleeding + 1,309 non-bleeding frames,
    boxes; CC BY 4.0; https://zenodo.org/records/10156571). Downloaded with --download.
  * Optional extra YOLO datasets (e.g. a Roboflow export with a "BleedingGum"
    class, or our own labelled endoscope frames): --add-yolo DIR --bleed-classes A,B
    Boxes of the listed classes become "bleeding"; images without them are kept
    as negatives (no-bleeding examples), which helps against false alarms.

All images are pooled, near-duplicate frames (same video) are grouped, and
groups are split train/val/test so that no near-copy crosses splits
(same method as make_group_split.py).

Usage (Windows, repo root):
    python scripts\\prepare_bleeding_data.py --download
    python scripts\\prepare_bleeding_data.py --add-yolo data\\bleeding\\roboflow_gum --bleed-classes BleedingGum

    # add a new source but keep every image of an existing dataset in its old split (so the old
    # test frames stay the same and a model trained on the old train split is not tested on it):
    python scripts\\prepare_bleeding_data.py --add-yolo data\\external\\roboflow_bleedinggum ^
        --keep-split data\\bleeding\\yolo --out data\\bleeding\\yolo_v2

Output (default data\\bleeding\\yolo):
    images\\{train,val,test}\\*.png   labels\\{train,val,test}\\*.txt
    data.yaml           (for YOLO training)
    split.csv           source file -> new name, split, group
    summary.txt
"""

import argparse
import csv
import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_group_split import UnionFind, assign_splits, center_dhash, near_duplicate_pairs  # noqa: E402

WCE_URL = "https://zenodo.org/api/records/10156571/files/WCEBleedGen%20(updated).zip/content"
WCE_MD5 = "da2f7c1add1095679b6c45cba7f106bb"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_wce(raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    zpath = os.path.join(raw_dir, "WCEBleedGen.zip")
    if not (os.path.exists(zpath) and md5_of(zpath) == WCE_MD5):
        print(f"Downloading WCEBleedGen (166 MB) from Zenodo to {zpath} ...")
        tmp = zpath + ".part"

        def hook(n, bs, total):
            if total > 0 and n % 200 == 0:
                print(f"  {min(n * bs, total) / 1e6:.0f} / {total / 1e6:.0f} MB", end="\r")
        urllib.request.urlretrieve(WCE_URL, tmp, hook)
        print()
        if md5_of(tmp) != WCE_MD5:
            os.remove(tmp)
            sys.exit("Download corrupted (MD5 mismatch). Run again.")
        os.replace(tmp, zpath)
    else:
        print(f"WCEBleedGen zip already downloaded: {zpath}")
    out = os.path.join(raw_dir, "WCEBleedGen")
    if not os.path.isdir(out):
        print("Extracting ...")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)
    return out


def find_dir(root, *names):
    """First folder under root whose path ends with the given folder names (case-insensitive)."""
    want = [n.lower() for n in names]
    for dirpath, _, _ in os.walk(root):
        parts = [p.lower() for p in os.path.normpath(dirpath).split(os.sep)]
        if parts[-len(want):] == want:
            return dirpath
    return None


def collect_wce(wce_root):
    b_img = find_dir(wce_root, "bleeding", "images")
    b_lab = find_dir(wce_root, "bleeding", "bounding boxes", "yolo_txt")
    n_img = find_dir(wce_root, "non-bleeding", "images")
    if not (b_img and b_lab and n_img):
        sys.exit(f"Unexpected WCEBleedGen layout under {wce_root}")
    items = []
    for f in sorted(os.listdir(b_img)):
        if os.path.splitext(f)[1].lower() not in IMAGE_EXTS:
            continue
        lab = os.path.join(b_lab, os.path.splitext(f)[0] + ".txt")
        lines = []
        if os.path.exists(lab):
            lines = [ln.split() for ln in open(lab) if ln.strip()]
            lines = [["0"] + ln[1:5] for ln in lines if len(ln) >= 5]
        items.append({"src": os.path.join(b_img, f), "source": "wce", "lines": lines})
    for f in sorted(os.listdir(n_img)):
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
            items.append({"src": os.path.join(n_img, f), "source": "wce", "lines": []})
    return items


def read_names(yolo_root):
    """Class names from a YOLO / Roboflow data.yaml (simple parser, no PyYAML needed)."""
    for name in ("data.yaml", "data.yml"):
        p = os.path.join(yolo_root, name)
        if not os.path.exists(p):
            continue
        try:
            import yaml
            names = yaml.safe_load(open(p, encoding="utf-8")).get("names")
            if isinstance(names, dict):
                return [names[k] for k in sorted(names)]
            if names:
                return list(names)
        except ImportError:
            names = _parse_names(open(p, encoding="utf-8").read())
            if names:
                return names
    sys.exit(f"No data.yaml with class names in {yolo_root}")


def _parse_names(text):
    """Minimal parser for `names: ['a', 'b']` or a block of `  0: a` / `  - a` lines."""
    import ast
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if not ln.strip().startswith("names:"):
            continue
        rest = ln.split(":", 1)[1].strip()
        if rest.startswith("["):
            return [str(x) for x in ast.literal_eval(rest)]
        out = []
        for nxt in lines[i + 1:]:
            s = nxt.strip()
            if not nxt.startswith((" ", "\t")) or not s:
                break
            out.append(s[1:].strip() if s.startswith("-") else s.split(":", 1)[1].strip())
        return [o.strip("'\"") for o in out]
    return None


def label_box(p):
    """One YOLO label line (already split) -> 'cx cy w h' strings, or None.
    Box lines have 4 numbers; polygon lines (segmentation exports, e.g. Roboflow projects labelled with
    polygons) have an even number >= 6 and become the box around the polygon."""
    try:
        v = [float(x) for x in p[1:]]
    except ValueError:
        return None
    if len(v) == 4:
        return [f"{x:.6f}" for x in v]
    if len(v) >= 6 and len(v) % 2 == 0:
        xs, ys = v[0::2], v[1::2]
        x0, x1, y0, y1 = max(min(xs), 0), min(max(xs), 1), max(min(ys), 0), min(max(ys), 1)
        if x1 > x0 and y1 > y0:
            return [f"{(x0 + x1) / 2:.6f}", f"{(y0 + y1) / 2:.6f}", f"{x1 - x0:.6f}", f"{y1 - y0:.6f}"]
    return None


def collect_yolo(root, bleed_classes, tag):
    names = read_names(root)
    keep = {i for i, n in enumerate(names) if n.lower() in {b.lower() for b in bleed_classes}}
    if not keep:
        sys.exit(f"{root}: none of {bleed_classes} in its classes {names}")
    print(f"  {tag}: classes {names} -> bleeding = {[names[i] for i in sorted(keep)]}")
    items, per_class, shapes, bad = [], Counter(), Counter(), 0
    for dirpath, _, files in os.walk(root):
        if os.path.basename(dirpath).lower() != "images":
            continue
        lab_dir = os.path.join(os.path.dirname(dirpath), "labels")
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() not in IMAGE_EXTS:
                continue
            lab = os.path.join(lab_dir, os.path.splitext(f)[0] + ".txt")
            lines = []
            if os.path.exists(lab):
                for ln in open(lab):
                    p = ln.split()
                    if not p:
                        continue
                    try:
                        c = int(float(p[0]))
                    except ValueError:
                        bad += 1
                        continue
                    per_class[names[c] if 0 <= c < len(names) else f"id {c}"] += 1
                    shapes["box" if len(p) == 5 else "polygon" if len(p) >= 7 else "other"] += 1
                    if c in keep:
                        b = label_box(p)
                        if b:
                            lines.append(["0"] + b)
                        else:
                            bad += 1
            items.append({"src": os.path.join(dirpath, f), "source": tag, "lines": lines})
    n_bleed = sum(1 for it in items if it["lines"])
    print(f"  {tag}: {len(items)} images, {n_bleed} with bleeding; label lines: {dict(shapes)}"
          + (f", unreadable {bad}" if bad else ""))
    print(f"  {tag}: annotations per class: {dict(per_class.most_common())}")
    if items and n_bleed == 0:
        sys.exit(f"{root}: no image has a {[names[i] for i in sorted(keep)]} label (see the counts above). "
                 f"Check --bleed-classes, or that the export has labels/ folders next to images/.")
    return items


def main():
    ap = argparse.ArgumentParser(description="Build the YOLO bleeding dataset")
    ap.add_argument("--download", action="store_true", help="Download WCEBleedGen from Zenodo")
    ap.add_argument("--wce", default=None, help="Already-extracted WCEBleedGen folder")
    ap.add_argument("--raw", default=os.path.join("data", "bleeding", "raw"))
    ap.add_argument("--add-yolo", action="append", default=[], metavar="DIR",
                    help="Extra YOLO dataset folder (can repeat)")
    ap.add_argument("--bleed-classes", default="bleeding,BleedingGum,blood",
                    help="Comma-separated class names in --add-yolo sets that mean bleeding")
    ap.add_argument("--out", default=os.path.join("data", "bleeding", "yolo"))
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--threshold", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-split", metavar="OLD_DIR",
                    help="Existing dataset folder (with split.csv): its images keep their old split; only new "
                         "images are split. Use when adding data, so old test frames stay test frames.")
    args = ap.parse_args()
    if args.keep_split and os.path.abspath(args.keep_split) == os.path.abspath(args.out):
        sys.exit("--keep-split must be a different folder than --out")

    wce_root = args.wce
    if args.download:
        wce_root = download_wce(args.raw)
    elif wce_root is None and os.path.isdir(os.path.join(args.raw, "WCEBleedGen")):
        wce_root = os.path.join(args.raw, "WCEBleedGen")

    items = []
    if wce_root:
        items += collect_wce(wce_root)
    for d in args.add_yolo:
        items += collect_yolo(d, args.bleed_classes.split(","), os.path.basename(os.path.normpath(d)))
    if not items:
        sys.exit("No data. Use --download (WCEBleedGen) and/or --add-yolo DIR.")

    print(f"Hashing {len(items)} images ...")
    seen, kept = {}, []
    for it in items:
        m = md5_of(it["src"])
        if m in seen:
            continue
        seen[m] = True
        it["md5"] = m
        with Image.open(it["src"]) as im:
            it["hash"] = center_dhash(ImageOps.exif_transpose(im).convert("RGB"))
        it["class"] = "bleeding" if it["lines"] else "none"
        kept.append(it)
    hashes = np.array([[it["hash"]] for it in kept], dtype=np.uint64)
    pairs = near_duplicate_pairs(hashes, args.threshold)
    uf = UnionFind(len(kept))
    for a, b, _ in pairs:
        uf.union(a, b)
    comp = defaultdict(list)
    for i, it in enumerate(kept):
        comp[uf.find(i)].append(it)
    groups = list(comp.values())
    tot = args.train + args.val + args.test
    ratios = {k: v / tot for k, v in (("train", args.train), ("val", args.val), ("test", args.test)) if v > 0}
    old_split = {}
    if args.keep_split:
        with open(os.path.join(args.keep_split, "split.csv"), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = os.path.join(args.keep_split, "images", r["split"], r["new_name"])
                if os.path.exists(p):
                    old_split[md5_of(p)] = r["split"]
        print(f"--keep-split: {len(old_split)} images of {args.keep_split} keep their split")
    gsplit, new_groups, bridged = {}, [], 0
    for gi, g in enumerate(groups):
        olds = [old_split[it["md5"]] for it in g if it["md5"] in old_split]
        if olds:   # group touches the old dataset: new members follow the old split
            gsplit[gi] = Counter(olds).most_common(1)[0][0]
            bridged += len(set(olds)) > 1
        else:
            new_groups.append(gi)
    if new_groups:
        sub = assign_splits([groups[gi] for gi in new_groups], ratios, args.seed)
        for k, gi in enumerate(new_groups):
            gsplit[gi] = sub[k]
    n_old = sum(it["md5"] in old_split for it in kept)
    if args.keep_split and n_old == 0:
        sys.exit(f"--keep-split: none of the images match {args.keep_split}; is it the dataset this data came from?")

    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    counters = Counter()
    rows = []
    for gi, g in enumerate(groups):
        for it in g:
            s = old_split.get(it["md5"], gsplit[gi])   # old images never move
            counters[(it["source"], it["class"])] += 1
            new = f"{it['source']}_{it['class']}_{counters[(it['source'], it['class'])]:05d}"
            ext = os.path.splitext(it["src"])[1].lower()
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(args.out, sub, s), exist_ok=True)
            shutil.copy2(it["src"], os.path.join(args.out, "images", s, new + ext))
            with open(os.path.join(args.out, "labels", s, new + ".txt"), "w") as f:
                f.writelines(" ".join(ln) + "\n" for ln in it["lines"])
            rows.append([it["src"], new + ext, it["source"], it["class"], gi, s])

    out_abs = os.path.abspath(args.out).replace("\\", "/")
    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write(f"path: {out_abs}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"names:\n  0: bleeding\n")
    with open(os.path.join(args.out, "split.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_path", "new_name", "source", "class", "group", "split"])
        w.writerows(rows)

    sizes = sorted((len(g) for g in groups), reverse=True)
    L = ["BLEEDING DATASET (YOLO)", "=" * 60,
         f"images kept      : {len(kept)}  (exact duplicates removed: {len(items) - len(kept)})",
         f"near-dup groups  : {len(groups)}  (largest {sizes[0]}, singletons {sizes.count(1)})"]
    if args.keep_split:
        L += [f"kept old split   : {n_old} images from {args.keep_split} (unchanged); {len(kept) - n_old} new images split",
              f"groups spanning two old splits: {bridged} (should be 0)"]
    L += ["",
         f"{'source/class':<28}{'train':>8}{'val':>8}{'test':>8}"]
    for key in sorted({(r[2], r[3]) for r in rows}):
        cnt = [sum(1 for r in rows if (r[2], r[3]) == key and r[5] == s) for s in ("train", "val", "test")]
        L.append(f"{key[0] + ' / ' + key[1]:<28}" + "".join(f"{v:>8}" for v in cnt))
    nbox = sum(len(it["lines"]) for it in kept)
    L += ["", f"bleeding boxes   : {nbox}", f"data.yaml        : {os.path.join(args.out, 'data.yaml')}"]
    if sizes[0] > 0.2 * len(kept):
        L.append(f"WARNING: one group holds {sizes[0]} images; try a lower --threshold")
    rep = "\n".join(L)
    print(rep)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(rep + "\n")


if __name__ == "__main__":
    main()
