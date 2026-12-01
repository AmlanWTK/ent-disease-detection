"""
import_external.py - Add external photos (Mendeley, Roboflow, Kaggle ...) to the MOD training data
without breaking comparability with earlier models.

1. You download a dataset into data/external/<something>/ and add one line per folder to
   data/external/sources.csv saying which of our classes it is:

       folder,class,format
       rangsit_olp/images/OLP,OLP,folder
       mendeley_oral/original_data/malignant,cancer,folder
       roboflow_ulcer,CaS,folder
       pangil,OT,yolo:Oral Candidiasis

   format "folder": every image under that folder (any depth) gets that class.
   format "yolo:<name>": a Roboflow/YOLO export (data.yaml + images/ + labels/). Every image with a
   box of class <name> is cropped around those boxes (close-up, like our endoscope) and gets that class.
   Classes allowed: the MOD classes (CaS, CoS, Gum, OLP, OT, MC, OC) or "cancer" (= MC + OC).

2. This script removes external photos that are copies of ANY MOD photo (exact or near-duplicate,
   also flipped / rotated), and keeps one photo per group of near-duplicates between external sets.
   Groups whose copies carry different classes are dropped.

3. It writes split_v2/split.csv = split_v1 unchanged + the external photos with split "extra".
   train_classifier.py adds "extra" photos to the TRAINING side only (every fold). The val/CV and
   test photos are exactly those of split v1, so v6 is directly comparable with v1-v5.

Usage (repo root):
    python scripts\\import_external.py
Outputs: data\\mouth\\mod\\split_v2\\split.csv and import_summary.txt
"""

import argparse
import csv
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_group_split import IMAGE_EXTS, UnionFind, dihedral_dhashes, md5_of, popcount64  # noqa: E402

MOD_CLASSES = {"CaS", "CoS", "Gum", "OLP", "OT", "MC", "OC", "cancer"}


def list_images(folder):
    out = []
    for dp, _, fns in os.walk(folder):
        out += [os.path.join(dp, f) for f in sorted(fns) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    return sorted(out)


def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def yolo_names(folder):
    """Class names from data.yaml (Roboflow export), without needing PyYAML."""
    for root, _, fns in os.walk(folder):
        if "data.yaml" in fns:
            txt = open(os.path.join(root, "data.yaml"), encoding="utf-8").read()
            try:
                import yaml
                names = yaml.safe_load(txt)["names"]
                return list(names.values()) if isinstance(names, dict) else list(names)
            except ImportError:
                line = next(ln for ln in txt.splitlines() if ln.strip().startswith("names:"))
                return [n.strip().strip("'\"") for n in line.split("[", 1)[1].rsplit("]", 1)[0].split(",")]
    sys.exit(f"no data.yaml found under {folder} (needed for format yolo:<name>)")


def yolo_crops(folder, wanted, crop_dir, margin=0.3, min_px=64):
    """Crop every image around its boxes of class `wanted`. Returns list of crop paths."""
    names = yolo_names(folder)
    if wanted not in names:
        sys.exit(f"class {wanted!r} not in {folder} data.yaml names {names}")
    cid = names.index(wanted)
    os.makedirs(crop_dir, exist_ok=True)
    out = []
    for img_path in list_images(folder):
        lab = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
        lab = os.path.splitext(lab)[0] + ".txt"
        if not os.path.exists(lab):
            continue
        boxes = []
        for ln in open(lab):
            p = ln.split()
            if len(p) >= 5 and int(float(p[0])) == cid:
                xs, ys = [float(v) for v in p[1::2]], [float(v) for v in p[2::2]]
                if len(p) == 5:   # x_center y_center w h
                    cx, cy, w, h = map(float, p[1:5])
                    xs, ys = [cx - w / 2, cx + w / 2], [cy - h / 2, cy + h / 2]
                boxes.append((min(xs), min(ys), max(xs), max(ys)))   # polygons (segmentation export) too
        if not boxes:
            continue
        im = open_rgb(img_path)
        W, H = im.size
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        mx, my = (x1 - x0) * margin, (y1 - y0) * margin
        box = (max(0, (x0 - mx) * W), max(0, (y0 - my) * H), min(W, (x1 + mx) * W), min(H, (y1 + my) * H))
        if box[2] - box[0] < min_px or box[3] - box[1] < min_px:
            continue
        name = os.path.relpath(img_path, folder).replace(os.sep, "__")
        dst = os.path.join(crop_dir, os.path.splitext(name)[0] + ".jpg")
        im.crop(tuple(int(v) for v in box)).save(dst, quality=95)
        out.append(dst)
    return out


def hashes_of(paths, crop):
    hs, md5s, ok = [], [], []
    for p in paths:
        try:
            hs.append(dihedral_dhashes(open_rgb(p), crop))
            md5s.append(md5_of(p))
            ok.append(p)
        except Exception as e:  # noqa: BLE001
            print(f"  skip unreadable {p}: {e}")
    return ok, np.array(hs, dtype=np.uint64).reshape(-1, 8), md5s


def main():
    ap = argparse.ArgumentParser(description="Add external photos to MOD as train-only 'extra' rows")
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"), help="MOD folder (split paths are relative to it)")
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--external", default=os.path.join("data", "external"))
    ap.add_argument("--sources", default=None, help="default: <external>/sources.csv")
    ap.add_argument("--out", default=os.path.join("data", "mouth", "mod", "split_v2"))
    ap.add_argument("--threshold", type=int, default=6, help="Max hash distance for near-duplicates (as split v1)")
    ap.add_argument("--crop", type=float, default=0.8, help="Central fraction hashed (as split v1)")
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="Keep at most N extra photos per class, a random sample (0 = all)")
    ap.add_argument("--seed", type=int, default=42, help="Random sample for --max-per-class")
    args = ap.parse_args()

    src_csv = args.sources or os.path.join(args.external, "sources.csv")
    if not os.path.exists(src_csv):
        sys.exit(f"{src_csv} not found. Create it (see the top of this script) after downloading data into {args.external}")
    with open(src_csv, newline="", encoding="utf-8-sig") as f:
        sources = [r for r in csv.DictReader(f) if r.get("folder") and not r["folder"].lstrip().startswith("#")]
    if not sources:
        sys.exit(f"{src_csv} has no rows")

    # ---- gather external images
    ext = []   # (path, class, source)
    for s in sources:
        folder, cls, fmt = s["folder"].strip(), s["class"].strip(), (s.get("format") or "folder").strip()
        if cls not in MOD_CLASSES:
            sys.exit(f"{src_csv}: class {cls!r} is not one of {sorted(MOD_CLASSES)}. A new class (e.g. healthy) "
                     f"needs its own test photos first, otherwise the test score is meaningless.")
        full = os.path.join(args.external, folder)
        if not os.path.isdir(full):
            sys.exit(f"{src_csv}: folder {full} not found")
        if fmt == "folder":
            paths = list_images(full)
        elif fmt.startswith("yolo:"):
            crop_dir = os.path.join(args.external, "_crops", folder.replace("/", "__").replace("\\", "__") + "__" + cls)
            paths = yolo_crops(full, fmt[5:].strip(), crop_dir)
        else:
            sys.exit(f"{src_csv}: unknown format {fmt!r} (use folder or yolo:<class name>)")
        print(f"{folder:<45} -> {cls:<7} {len(paths):5d} images")
        ext += [(p, cls, folder) for p in paths]
    if not ext:
        sys.exit("no external images found")

    # ---- hash MOD (all splits) and external
    with open(args.split, newline="", encoding="utf-8") as f:
        mod_rows = list(csv.DictReader(f))
    mod_paths = [os.path.join(args.data, r["path"].replace("\\", os.sep).replace("/", os.sep)) for r in mod_rows]
    print(f"hashing {len(mod_paths)} MOD + {len(ext)} external images ...")
    mod_ok, mod_h, mod_md5 = hashes_of(mod_paths, args.crop)
    by_path = {p: (c, s) for p, c, s in ext}
    ext_ok, ext_h, ext_md5 = hashes_of([p for p, _, _ in ext], args.crop)

    # ---- 1) drop copies of MOD photos
    mod_md5_set = set(mod_md5)
    keep, dropped_mod = [], []
    for i, p in enumerate(ext_ok):
        d = popcount64(ext_h[i, 0] ^ mod_h).min() if len(mod_h) else 99
        if ext_md5[i] in mod_md5_set or d <= args.threshold:
            j = int(popcount64(ext_h[i, 0] ^ mod_h).min(axis=1).argmin())
            dropped_mod.append((p, mod_ok[j], int(d)))
        else:
            keep.append(i)

    # ---- 2) near-duplicates among external: keep one per group, drop groups with conflicting classes
    uf = UnionFind(len(keep))
    kh = ext_h[keep]
    for a in range(len(keep) - 1):
        d = popcount64(kh[a, 0] ^ kh[a + 1:]).min(axis=1)
        for off in np.nonzero(d <= args.threshold)[0]:
            uf.union(a, a + 1 + int(off))
    groups = defaultdict(list)
    for a in range(len(keep)):
        groups[uf.find(a)].append(ext_ok[keep[a]])
    final, dup_within, conflicts = [], 0, []
    for members in groups.values():
        classes = {by_path[p][0] for p in members}
        if len(classes) > 1:
            conflicts.append((members, sorted(classes)))
            continue
        final.append(members[0])
        dup_within += len(members) - 1

    if args.max_per_class:   # random sample per class (file order would take one block of similar files)
        order = list(final)
        random.Random(args.seed).shuffle(order)
        keep, cnt = set(), Counter()
        for p in order:
            c = by_path[p][0]
            if cnt[c] < args.max_per_class:
                keep.add(p)
                cnt[c] += 1
        final = [p for p in final if p in keep]

    # ---- write split_v2 = split_v1 unchanged + extra rows (paths relative to the MOD folder)
    os.makedirs(args.out, exist_ok=True)
    fields = list(mod_rows[0].keys()) + (["source"] if "source" not in mod_rows[0] else [])
    with open(os.path.join(args.out, "split.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in mod_rows:
            w.writerow({**r, "source": r.get("source") or "MOD"})
        for k, p in enumerate(final):
            cls, src = by_path[p]
            rel = os.path.relpath(p, args.data).replace(os.sep, "/")
            w.writerow({"path": rel, "class": cls, "group": f"ext{k}", "split": "extra", "source": src})

    per = Counter((by_path[p][1], by_path[p][0]) for p in final)
    lines = ["EXTERNAL DATA IMPORT", "=" * 50,
             f"sources file: {src_csv}", f"MOD split (unchanged): {args.split}", "",
             f"external images found          {len(ext)}",
             f"unreadable                     {len(ext) - len(ext_ok)}",
             f"copies of MOD photos (dropped) {len(dropped_mod)}",
             f"near-duplicates among external {dup_within} (one kept per group)",
             f"groups with conflicting labels {len(conflicts)} (dropped: {sum(len(m) for m, _ in conflicts)} images)",
             f"ADDED as train-only 'extra'    {len(final)}"
             + (f"  (random sample of at most {args.max_per_class} per class, seed {args.seed})" if args.max_per_class else ""), "",
             "added per source and class:"]
    lines += [f"  {s:<45} {c:<7} {n:5d}" for (s, c), n in sorted(per.items())]
    lines += ["", "added per class: " + str(dict(sorted(Counter(by_path[p][0] for p in final).items())))]
    if dropped_mod:
        lines += ["", "copies of MOD photos (external -> MOD, hash distance), first 40. If a source is mostly",
                  "copies, it is probably a re-upload of MOD:"]
        lines += [f"  {os.path.relpath(a, args.external)} -> {os.path.relpath(b, args.data)}  ({d})" for a, b, d in dropped_mod[:40]]
        lines += ["", "copies of MOD per source: " + str(dict(Counter(by_path[a][1] for a, _, _ in dropped_mod)))]
    if conflicts:
        lines += ["", "conflicting labels (first 20):"]
        lines += [f"  {sorted(c)}: {', '.join(os.path.relpath(p, args.external) for p in m[:3])}" for m, c in conflicts[:20]]
    lines += ["", f"wrote {os.path.join(args.out, 'split.csv')}",
              f"train with: --split {os.path.join(args.out, 'split.csv')}  (extra photos are used for training only)"]
    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out, "import_summary.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
