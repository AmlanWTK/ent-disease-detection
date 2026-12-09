"""
make_release.py - Build the paper's data release in release/ (file names, hashes, predictions; NO images).

What the paper promises ("the group split, image hashes, predictions and code are released"):

  release/
    README.md                      what each file is, licences, how to use the split
    REPRODUCE.md                   every number in the paper -> the script that makes it and the file it lands in
    mod_split_v1.csv               the 501 original MOD photographs (Kaggle download): path, class, photo group, split
    mod_hashes.csv                 their flip/rotation-invariant dHash (8 orientations, central 80%) and MD5
    released_mod_to_photo.csv      every image of the authors' augmented release -> its original photograph, how it
                                   was matched, and its side in the regrouped split (from released_mod.py)
    predictions/<model>.csv        per-image test predictions of the models in the paper (path, true, pred, p_*)
    MANIFEST.json                  file list with SHA-256, sizes and the git commit the release was built from

Checks before writing (the build stops if one fails): no image or model files, no absolute home paths, no e-mail
addresses, and every CSV path is relative.

Needs the MOD photos (for the hashes) and the trained models' predictions, so run it on the training PC:
    python scripts/make_release.py
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# models whose test predictions are reported in the paper: (source folder pattern, release name)
PRED_SOURCES = [
    ("models/mouth_mod_v*/test_predictions.csv", None),                       # honest benchmark v1-v9
    ("models/paper_leak/*/test_predictions.csv", "paper_leak_{}"),            # leak experiment protocols
    ("results/paper/sweep/runs/*/test_predictions.csv", "sweep_{}"),          # architecture x seed sweep
    ("results/paper/cv_benchmark/runs/*/test_predictions.csv", "cv_{}"),      # repeated group CV
]
FORBIDDEN_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".pt", ".pth", ".onnx", ".zip"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
HOME_PATH = re.compile(r"([A-Za-z]:\\Users\\|/Users/|/home/)[^\s,\"]+")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel_path(p):
    return p.replace("\\", "/")


def copy_csv(src, dst, drop_cols=()):
    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0
    cols = [c for c in rows[0] if c not in drop_cols]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            for c in ("path", "released", "original"):
                if r.get(c):
                    r[c] = rel_path(r[c])
                    if os.path.isabs(r[c]) or re.match(r"^[A-Za-z]:/", r[c]):
                        r[c] = os.path.basename(r[c])
            w.writerow(r)
    return len(rows)


def check(release):
    problems = []
    for dirpath, _, files in os.walk(release):
        for fn in files:
            p = os.path.join(dirpath, fn)
            if os.path.splitext(fn)[1].lower() in FORBIDDEN_EXT:
                problems.append(f"forbidden file type: {p}")
                continue
            with open(p, encoding="utf-8", errors="ignore") as f:
                text = f.read()
            if HOME_PATH.search(text):
                problems.append(f"absolute home path in {p}: {HOME_PATH.search(text).group(0)[:60]}")
            for m in EMAIL.finditer(text):
                if not m.group(0).endswith(("example.com", "anthropic.com")):
                    problems.append(f"e-mail address in {p}: {m.group(0)}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"))
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--out", default="release")
    ap.add_argument("--no-hashes", action="store_true", help="skip hashing (no MOD photos on this machine)")
    args = ap.parse_args()

    out = args.out
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "predictions"))

    n_split = copy_csv(args.split, os.path.join(tmp, "mod_split_v1.csv"))
    print(f"[release] split: {n_split} photographs")

    if not args.no_hashes:
        import make_group_split as mgs
        from PIL import Image, ImageOps
        with open(args.split, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with open(os.path.join(tmp, "mod_hashes.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "md5"] + [f"dhash_{i}" for i in range(8)])
            for r in rows:
                p = os.path.join(args.data, r["path"].replace("\\", os.sep).replace("/", os.sep))
                with Image.open(p) as im:
                    hs = mgs.dihedral_dhashes(ImageOps.exif_transpose(im).convert("RGB"), 0.8)
                w.writerow([rel_path(r["path"]), mgs.md5_of(p)] + [f"{int(h):016x}" for h in hs])
        print(f"[release] hashes: {len(rows)} photographs")

    rm = os.path.join("results", "paper", "leak", "released_match.csv")
    if os.path.exists(rm):
        print(f"[release] released-MOD matches: {copy_csv(rm, os.path.join(tmp, 'released_mod_to_photo.csv'))} images")

    n_pred = 0
    for pattern, name in PRED_SOURCES:
        for src in sorted(glob.glob(pattern)):
            model = os.path.basename(os.path.dirname(src))
            dst = os.path.join(tmp, "predictions", (name.format(model) if name else model) + ".csv")
            copy_csv(src, dst)
            n_pred += 1
    print(f"[release] predictions: {n_pred} models")

    for doc in ("README.md", "REPRODUCE.md"):
        src = os.path.join(REPO, "docs", "release", doc)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(tmp, doc))

    problems = check(tmp)
    if problems:
        print("[release] NOT written, fix these first:")
        for p in problems[:30]:
            print("   ", p)
        sys.exit(1)

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    manifest = {"commit": commit, "files": {}}
    for dirpath, _, files in os.walk(tmp):
        for fn in sorted(files):
            p = os.path.join(dirpath, fn)
            manifest["files"][rel_path(os.path.relpath(p, tmp))] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    with open(os.path.join(tmp, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    print(f"[release] written to {out}/ ({len(manifest['files'])} files); checks passed")


if __name__ == "__main__":
    main()
